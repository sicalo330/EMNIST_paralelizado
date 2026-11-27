import os
import random
import socket
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from common import TRAIN_SIZE, MNISTNet, mnist_dataset, recv_msg, send_msg

WORKERS = [
    (os.environ.get("WORKER_1_HOST", "mnist-worker-1"), 5001),
    (os.environ.get("WORKER_2_HOST", "mnist-worker-2"), 5002),
]

# Training configuration. The master is the single source of truth: it sends
# these hyperparameters to every worker along with the global weights.
ROUNDS = int(os.environ.get("ROUNDS", 10))
HYPERPARAMS = {
    "learning_rate": float(os.environ.get("LEARNING_RATE", 0.001)),
    "batch_size": int(os.environ.get("BATCH_SIZE", 64)),
    "local_epochs": int(os.environ.get("LOCAL_EPOCHS", 1)),
}
NUM_PREDICTION_SAMPLES = 5
NUM_CLASSES = 10

# MLflow is configured only through environment variables, e.g.
# MLFLOW_TRACKING_URI=http://<mlflow-private-ip>:5000
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI")
MLFLOW_EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "mnist-distribuido")


def setup_tracking():
    """Return the configured mlflow module, or None when tracking is disabled."""
    if not MLFLOW_TRACKING_URI:
        print("MLFLOW_TRACKING_URI no está definida: se entrena sin registrar en MLflow.")
        return None

    import mlflow

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    print(
        f"MLflow: registrando en {MLFLOW_TRACKING_URI} "
        f"(experimento '{MLFLOW_EXPERIMENT_NAME}')"
    )
    return mlflow


def train_on_worker(worker_addr, global_weights):
    host, port = worker_addr
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.connect((host, port))
        send_msg(sock, {"weights": global_weights, "config": HYPERPARAMS})
        response = recv_msg(sock)
    return response


def average_weights(weights_list):
    avg_state = {}
    for key in weights_list[0].keys():
        stacked = torch.stack([w[key].float() for w in weights_list])
        avg_state[key] = stacked.mean(dim=0)
    return avg_state


def weighted_mean(results, key):
    total = sum(res["num_samples"] for res in results)
    return sum(res[key] * res["num_samples"] for res in results) / total


def evaluate(model, dataset):
    """Loss, accuracy and per-image predictions of the model on a dataset."""
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images)
            total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
            all_preds.append(logits.argmax(dim=1))
            all_labels.append(labels)

    preds = torch.cat(all_preds)
    labels = torch.cat(all_labels)
    return {
        "loss": total_loss / len(labels),
        "accuracy": (preds == labels).float().mean().item(),
        "preds": preds,
        "labels": labels,
    }


def confusion_matrix(preds, labels):
    """Rows are true classes, columns are predicted classes."""
    flat = labels * NUM_CLASSES + preds
    return torch.bincount(flat, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)


def plot_confusion_matrix(matrix):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xlabel("Predicted digit")
    ax.set_ylabel("True digit")
    ax.set_title("Confusion matrix (test set)")
    threshold = matrix.max() / 2
    for true in range(NUM_CLASSES):
        for pred in range(NUM_CLASSES):
            value = int(matrix[true, pred])
            ax.text(
                pred, true, value, ha="center", va="center", fontsize=8,
                color="white" if value > threshold else "black",
            )
    fig.tight_layout()
    return fig


def predict(model, dataset, indices):
    """Return one prediction record per image index."""
    model.eval()
    records = []
    with torch.no_grad():
        for idx in indices:
            image, true_label = dataset[idx]
            predicted = model(image.unsqueeze(0)).argmax(dim=1).item()
            records.append({"index": idx, "true": int(true_label), "predicted": predicted})
    return records


def first_index_per_class(dataset):
    return [int((dataset.targets == digit).nonzero()[0]) for digit in range(NUM_CLASSES)]


def raw_image(dataset, idx, scale=4):
    """Original 28x28 uint8 image (before normalization), upscaled for visibility."""
    image = dataset.data[idx].numpy()
    return np.kron(image, np.ones((scale, scale), dtype=np.uint8))


def log_images(mlflow, test_dataset, class_records, sample_records):
    # One representative image per class, plus a single strip with all ten.
    for rec in class_records:
        mlflow.log_image(
            raw_image(test_dataset, rec["index"]),
            artifact_file=(
                f"images/class_examples/class_{rec['true']}_pred_{rec['predicted']}.png"
            ),
        )
    strip = np.concatenate(
        [raw_image(test_dataset, rec["index"]) for rec in class_records], axis=1
    )
    mlflow.log_image(strip, artifact_file="images/class_examples_0_to_9.png")

    # The random images used for the sample predictions.
    for rec in sample_records:
        mlflow.log_image(
            raw_image(test_dataset, rec["index"]),
            artifact_file=(
                f"images/predictions/img_{rec['index']}"
                f"_true_{rec['true']}_pred_{rec['predicted']}.png"
            ),
        )

    mlflow.log_dict(
        {"class_examples": class_records, "random_samples": sample_records},
        "predictions.json",
    )


def log_confusion_matrix(mlflow, matrix):
    import matplotlib.pyplot as plt

    fig = plot_confusion_matrix(matrix.numpy())
    mlflow.log_figure(fig, "evaluation/confusion_matrix.png")
    plt.close(fig)
    mlflow.log_dict(
        {"rows": "true digit", "columns": "predicted digit", "matrix": matrix.tolist()},
        "evaluation/confusion_matrix.json",
    )


def log_model_weights(mlflow, model):
    with tempfile.TemporaryDirectory() as tmp_dir:
        path = os.path.join(tmp_dir, "global_model_state_dict.pt")
        torch.save(model.state_dict(), path)
        mlflow.log_artifact(path, artifact_path="model")
    mlflow.log_text(str(model), "model/architecture.txt")


def log_run_config(mlflow, model, val_size):
    mlflow.set_tags({
        "architecture": "master-worker",
        "parallelism": "data-parallel",
        "aggregation": "weight_averaging",
    })
    mlflow.log_params({
        # Distributed architecture
        "num_workers": len(WORKERS),
        "workers": ",".join(f"{host}:{port}" for host, port in WORKERS),
        "rounds": ROUNDS,
        # Hyperparameters (sent by the master to every worker)
        **HYPERPARAMS,
        "optimizer": "Adam",
        "loss_function": "CrossEntropyLoss",
        # Data
        "train_samples": TRAIN_SIZE,
        "val_samples": val_size,
        # Model
        "model": "MLP 784-128-64-10 (ReLU)",
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "torch_version": torch.__version__,
    })


def main():
    mlflow = setup_tracking()
    global_model = MNISTNet()

    train_full = mnist_dataset(train=True)
    val_dataset = Subset(train_full, range(TRAIN_SIZE, len(train_full)))

    with mlflow.start_run() if mlflow else nullcontext():
        if mlflow:
            log_run_config(mlflow, global_model, len(val_dataset))

        for r in range(1, ROUNDS + 1):
            print(f"=== Ronda de entrenamiento paralelo {r}/{ROUNDS} ===")
            global_weights = global_model.state_dict()
            round_started = time.perf_counter()

            # Distribuir el trabajo en paralelo a los workers
            with ThreadPoolExecutor(max_workers=len(WORKERS)) as executor:
                futures = [
                    executor.submit(train_on_worker, addr, global_weights)
                    for addr in WORKERS
                ]
                results = [f.result() for f in futures]

            round_time_s = time.perf_counter() - round_started
            metrics = {"round_time_s": round_time_s}
            for idx, res in enumerate(results):
                print(
                    f"  Worker {idx} (puerto {WORKERS[idx][1]}) -> "
                    f"Loss: {res['loss']:.4f} | Acc: {100 * res['accuracy']:.2f}%"
                )
                metrics[f"worker_{idx}_loss"] = res["loss"]
                metrics[f"worker_{idx}_accuracy"] = res["accuracy"]
                metrics[f"worker_{idx}_train_time_s"] = res["train_time_s"]

            # Promediar pesos y actualizar modelo global
            new_weights = average_weights([res["weights"] for res in results])
            global_model.load_state_dict(new_weights)

            # Training metrics: sample-weighted mean of what the workers measured.
            # Validation metrics: the new global model on images no worker trains on.
            val = evaluate(global_model, val_dataset)
            metrics.update({
                "train_loss": weighted_mean(results, "loss"),
                "train_accuracy": weighted_mean(results, "accuracy"),
                "val_loss": val["loss"],
                "val_accuracy": val["accuracy"],
            })
            print(
                f"  Train loss: {metrics['train_loss']:.4f} | "
                f"Train acc: {100 * metrics['train_accuracy']:.2f}% | "
                f"Val loss: {metrics['val_loss']:.4f} | "
                f"Val acc: {100 * metrics['val_accuracy']:.2f}% | "
                f"Ronda: {round_time_s:.2f}s"
            )

            if mlflow:
                mlflow.log_metrics(metrics, step=r)
                if r == 1:
                    mlflow.log_params({
                        f"worker_{idx}_train_samples": res["num_samples"]
                        for idx, res in enumerate(results)
                    })

        test_dataset = mnist_dataset(train=False)
        test = evaluate(global_model, test_dataset)
        matrix = confusion_matrix(test["preds"], test["labels"])

        print("\n=== Resultado final ===")
        print(f"  Train loss: {metrics['train_loss']:.4f} | Train acc: {100 * metrics['train_accuracy']:.2f}%")
        print(f"  Val loss:   {metrics['val_loss']:.4f} | Val acc:   {100 * metrics['val_accuracy']:.2f}%")
        print(f"  Test loss:  {test['loss']:.4f} | Test acc:  {100 * test['accuracy']:.2f}%")

        sample_indices = random.sample(range(len(test_dataset)), NUM_PREDICTION_SAMPLES)
        sample_records = predict(global_model, test_dataset, sample_indices)
        print("\n--- Predicciones de prueba (0 al 9) ---")
        for rec in sample_records:
            print(
                f"Imagen #{rec['index']}: Número real = {rec['true']} | "
                f"La red dice que es el número = {rec['predicted']}"
            )

        if mlflow:
            class_records = predict(global_model, test_dataset, first_index_per_class(test_dataset))
            mlflow.log_param("test_samples", len(test_dataset))
            mlflow.log_metrics({"test_loss": test["loss"], "test_accuracy": test["accuracy"]})
            log_confusion_matrix(mlflow, matrix)
            log_images(mlflow, test_dataset, class_records, sample_records)
            log_model_weights(mlflow, global_model)
            print(
                "\nRun registrado en MLflow "
                "(parámetros, métricas, matriz de confusión, imágenes y modelo)."
            )


if __name__ == "__main__":
    main()
