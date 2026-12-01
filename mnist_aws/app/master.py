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

from common import (
    EMNIST_SPLIT,
    NUM_CLASSES,
    TRAIN_SIZE,
    EMNISTNet,
    emnist_dataset,
    recv_msg,
    send_msg,
)

DEFAULT_WORKER_PORT = 5001


def parse_workers():
    """List of (host, port) for every worker.

    WORKER_HOSTS holds any number of comma-separated workers, as "host" (uses
    WORKER_PORT, 5001 by default) or "host:port" (needed when several workers
    share one machine). Without it, the legacy two-worker variables
    WORKER_1_HOST/WORKER_2_HOST (ports 5001/5002) are used.
    """
    hosts = os.environ.get("WORKER_HOSTS", "").strip()
    if not hosts:
        return [
            (os.environ.get("WORKER_1_HOST", "mnist-worker-1"), 5001),
            (os.environ.get("WORKER_2_HOST", "mnist-worker-2"), 5002),
        ]

    default_port = int(os.environ.get("WORKER_PORT", DEFAULT_WORKER_PORT))
    workers = []
    for entry in hosts.split(","):
        entry = entry.strip()
        if not entry:
            continue
        host, sep, port = entry.partition(":")
        workers.append((host, int(port) if sep else default_port))

    if not workers:
        raise ValueError("WORKER_HOSTS no contiene ningún worker.")
    if len(set(workers)) != len(workers):
        raise ValueError(f"WORKER_HOSTS tiene workers repetidos: {hosts}")
    return workers


WORKERS = parse_workers()

# Training configuration. The master is the single source of truth: it sends
# these hyperparameters to every worker along with the global weights.
ROUNDS = int(os.environ.get("ROUNDS", 10))
HYPERPARAMS = {
    "learning_rate": float(os.environ.get("LEARNING_RATE", 0.001)),
    "batch_size": int(os.environ.get("BATCH_SIZE", 64)),
    "local_epochs": int(os.environ.get("LOCAL_EPOCHS", 1)),
}
NUM_PREDICTION_SAMPLES = 5
CLASS_GRID_COLUMNS = 10

# MLflow is configured only through environment variables, e.g.
# MLFLOW_TRACKING_URI=http://<mlflow-private-ip>:5000
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI")
MLFLOW_EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "emnist-distribuido")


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


def train_on_worker(worker_addr, global_weights, shard_index):
    host, port = worker_addr
    # The master assigns each worker its shard, so workers need no ID of their own.
    config = {**HYPERPARAMS, "shard_index": shard_index, "num_shards": len(WORKERS)}
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.connect((host, port))
        send_msg(sock, {"weights": global_weights, "config": config})
        response = recv_msg(sock)
    if response is None:
        raise RuntimeError(
            f"El worker {host}:{port} cerró la conexión sin responder. "
            "Revisa el error en su terminal (¿corre una versión distinta del código?)."
        )
    return response


def average_weights(weights_list, sample_counts):
    """FedAvg: average of the workers' weights, weighted by their number of images.

    With equally sized shards this is the plain mean; with uneven shards each
    worker counts in proportion to the data it trained on.
    """
    total = sum(sample_counts)
    avg_state = {}
    for key in weights_list[0].keys():
        avg_state[key] = sum(
            w[key].float() * (count / total) for w, count in zip(weights_list, sample_counts)
        )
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


def plot_confusion_matrix(matrix, class_names):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    # Log color scale: with 47 classes the diagonal (~400 per class) would
    # otherwise hide the off-diagonal confusions. Zero cells stay blank.
    masked = np.ma.masked_equal(matrix, 0)
    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(masked, cmap="Blues", norm=LogNorm(vmin=1, vmax=matrix.max()))
    fig.colorbar(image, ax=ax, label="Images (log scale)")
    ax.set_xticks(range(len(class_names)), labels=class_names, fontsize=8)
    ax.set_yticks(range(len(class_names)), labels=class_names, fontsize=8)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Confusion matrix - EMNIST {EMNIST_SPLIT} (test set)")
    ax.grid(False)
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
            records.append({
                "index": idx,
                "true": int(true_label),
                "true_char": dataset.classes[int(true_label)],
                "predicted": predicted,
                "predicted_char": dataset.classes[predicted],
            })
    return records


def first_index_per_class(dataset):
    return [int((dataset.targets == label).nonzero()[0]) for label in range(NUM_CLASSES)]


def raw_image(dataset, idx, scale=4):
    """Original 28x28 uint8 image (before normalization), upright and upscaled."""
    image = dataset.data[idx].numpy().T  # EMNIST stores images transposed
    return np.kron(image, np.ones((scale, scale), dtype=np.uint8))


def image_grid(images, columns, padding=4):
    """Arrange equally sized images in a grid with a black border between them."""
    height, width = images[0].shape
    rows = -(-len(images) // columns)
    grid = np.zeros(
        (rows * (height + padding) + padding, columns * (width + padding) + padding),
        dtype=np.uint8,
    )
    for i, image in enumerate(images):
        top = padding + (i // columns) * (height + padding)
        left = padding + (i % columns) * (width + padding)
        grid[top:top + height, left:left + width] = image
    return grid


def record_name(rec):
    # The label index keeps names unique on case-insensitive file systems (a vs A).
    return (
        f"class_{rec['true']:02d}_{rec['true_char']}"
        f"_pred_{rec['predicted']:02d}_{rec['predicted_char']}"
    )


def log_images(mlflow, test_dataset, class_records, sample_records):
    # One representative image per class, plus a grid with all of them in label order.
    for rec in class_records:
        mlflow.log_image(
            raw_image(test_dataset, rec["index"]),
            artifact_file=f"images/class_examples/{record_name(rec)}.png",
        )
    grid = image_grid(
        [raw_image(test_dataset, rec["index"]) for rec in class_records], CLASS_GRID_COLUMNS
    )
    mlflow.log_image(grid, artifact_file="images/class_examples_grid.png")

    # The random images used for the sample predictions.
    for rec in sample_records:
        mlflow.log_image(
            raw_image(test_dataset, rec["index"]),
            artifact_file=f"images/predictions/img_{rec['index']}_{record_name(rec)}.png",
        )

    mlflow.log_dict(
        {
            "class_order": "".join(test_dataset.classes),
            "class_examples": class_records,
            "random_samples": sample_records,
        },
        "predictions.json",
    )


def log_confusion_matrix(mlflow, matrix, class_names):
    import matplotlib.pyplot as plt

    fig = plot_confusion_matrix(matrix.numpy(), class_names)
    mlflow.log_figure(fig, "evaluation/confusion_matrix.png")
    plt.close(fig)
    mlflow.log_dict(
        {
            "rows": "true class",
            "columns": "predicted class",
            "classes": class_names,
            "matrix": matrix.tolist(),
        },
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
        "aggregation": "fedavg_sample_weighted",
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
        "dataset": f"EMNIST {EMNIST_SPLIT}",
        "num_classes": NUM_CLASSES,
        "model": f"MLP 784-128-64-{NUM_CLASSES} (ReLU)",
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "torch_version": torch.__version__,
    })


def main():
    mlflow = setup_tracking()
    global_model = EMNISTNet()

    train_full = emnist_dataset(train=True)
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
                    executor.submit(train_on_worker, addr, global_weights, shard_index)
                    for shard_index, addr in enumerate(WORKERS)
                ]
                results = [f.result() for f in futures]

            round_time_s = time.perf_counter() - round_started
            metrics = {"round_time_s": round_time_s}
            for idx, res in enumerate(results):
                print(
                    f"  Worker {idx + 1}/{len(WORKERS)} ({WORKERS[idx][0]}:{WORKERS[idx][1]}) -> "
                    f"Loss: {res['loss']:.4f} | Acc: {100 * res['accuracy']:.2f}%"
                )
                metrics[f"worker_{idx}_loss"] = res["loss"]
                metrics[f"worker_{idx}_accuracy"] = res["accuracy"]
                metrics[f"worker_{idx}_train_time_s"] = res["train_time_s"]

            # Promediar pesos y actualizar modelo global
            new_weights = average_weights(
                [res["weights"] for res in results],
                [res["num_samples"] for res in results],
            )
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

        test_dataset = emnist_dataset(train=False)
        test = evaluate(global_model, test_dataset)
        matrix = confusion_matrix(test["preds"], test["labels"])

        print("\n=== Resultado final ===")
        print(f"  Train loss: {metrics['train_loss']:.4f} | Train acc: {100 * metrics['train_accuracy']:.2f}%")
        print(f"  Val loss:   {metrics['val_loss']:.4f} | Val acc:   {100 * metrics['val_accuracy']:.2f}%")
        print(f"  Test loss:  {test['loss']:.4f} | Test acc:  {100 * test['accuracy']:.2f}%")

        sample_indices = random.sample(range(len(test_dataset)), NUM_PREDICTION_SAMPLES)
        sample_records = predict(global_model, test_dataset, sample_indices)
        print("\n--- Predicciones de prueba ---")
        for rec in sample_records:
            print(
                f"Imagen #{rec['index']}: Clase real = '{rec['true_char']}' | "
                f"La red dice que es = '{rec['predicted_char']}'"
            )

        if mlflow:
            class_records = predict(global_model, test_dataset, first_index_per_class(test_dataset))
            mlflow.log_param("test_samples", len(test_dataset))
            mlflow.log_metrics({"test_loss": test["loss"], "test_accuracy": test["accuracy"]})
            log_confusion_matrix(mlflow, matrix, test_dataset.classes)
            log_images(mlflow, test_dataset, class_records, sample_records)
            log_model_weights(mlflow, global_model)
            print(
                "\nRun registrado en MLflow "
                "(parámetros, métricas, matriz de confusión, imágenes y modelo)."
            )


if __name__ == "__main__":
    main()
