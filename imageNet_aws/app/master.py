import math
import os
import random
import re
import socket
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

from common import (
    AUGMENTATIONS,
    CONV_CHANNELS,
    DEFAULT_HIDDEN_UNITS,
    DROPOUT,
    DATASET_URI,
    FEATURE_BLOCKS,
    IMAGE_SIZE,
    ChunkDataset,
    ImageNetCNN,
    Store,
    class_display_names,
    cpu_state_dict,
    device_name,
    fetch_chunks,
    get_device,
    load_manifest,
    load_rgb,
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
    "learning_rate": float(os.environ.get("LEARNING_RATE", 0.0007)),
    "batch_size": int(os.environ.get("BATCH_SIZE", 64)),
    "local_epochs": int(os.environ.get("LOCAL_EPOCHS", 1)),
    # Architecture choice sent to the workers, so every node builds the same model.
    "hidden_units": int(os.environ.get("HIDDEN_UNITS", DEFAULT_HIDDEN_UNITS)),
    # Regularization against memorization (train/val gap): weight decay of
    # AdamW and the strength of the training augmentation.
    "weight_decay": float(os.environ.get("WEIGHT_DECAY", 0.05)),
    "augment": os.environ.get("AUGMENT", "strong"),
}
# "cosine": the learning rate starts at LEARNING_RATE and decays to ~0 in the
# last round (big steps first, fine-tuning at the end). "constant": no decay.
if HYPERPARAMS["augment"] not in AUGMENTATIONS:
    raise ValueError(f"AUGMENT debe ser uno de {AUGMENTATIONS}, no '{HYPERPARAMS['augment']}'")
LR_SCHEDULE = os.environ.get("LR_SCHEDULE", "cosine")
if LR_SCHEDULE not in ("cosine", "constant"):
    raise ValueError(f"LR_SCHEDULE debe ser 'cosine' o 'constant', no '{LR_SCHEDULE}'")


def round_learning_rate(round_number):
    """Learning rate for a round (1-based), following LR_SCHEDULE."""
    base = HYPERPARAMS["learning_rate"]
    if LR_SCHEDULE == "constant" or ROUNDS == 1:
        return base
    return base * 0.5 * (1 + math.cos(math.pi * (round_number - 1) / ROUNDS))

NUM_PREDICTION_SAMPLES = 5
NUM_CLASS_EXAMPLES = 20
CLASS_GRID_COLUMNS = 10
NUM_FEATURE_MAP_IMAGES = 3
CHANNELS_PER_BLOCK = 8
LOADER_PROCESSES = int(os.environ.get("LOADER_PROCESSES", 2))

# MLflow is configured only through environment variables, e.g.
# MLFLOW_TRACKING_URI=http://<mlflow-private-ip>:5000
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI")
MLFLOW_EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "imagenet-distribuido")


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


def train_on_worker(worker_addr, global_weights, shard_index, round_number):
    host, port = worker_addr
    # The master assigns each worker its shard, so workers need no ID of their own.
    config = {
        **HYPERPARAMS,
        "learning_rate": round_learning_rate(round_number),
        "round": round_number,
        # The workers train on the dataset the master chose.
        "dataset_uri": DATASET_URI,
        "shard_index": shard_index,
        "num_shards": len(WORKERS),
    }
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


def evaluate(model, dataset, device):
    """Loss, accuracy and per-image predictions of the model on a dataset."""
    loader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=LOADER_PROCESSES)
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
            all_preds.append(logits.argmax(dim=1))
            all_labels.append(labels)

    preds = torch.cat(all_preds).cpu()
    labels = torch.cat(all_labels).cpu()
    return {
        "loss": total_loss / len(labels),
        "accuracy": (preds == labels).float().mean().item(),
        "preds": preds,
        "labels": labels,
    }


def confusion_matrix(preds, labels, num_classes):
    """Rows are true classes, columns are predicted classes."""
    flat = labels * num_classes + preds
    return torch.bincount(flat, minlength=num_classes**2).reshape(num_classes, num_classes)


def plot_confusion_matrix(matrix, class_names, dataset_name):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    # Log color scale: the diagonal would otherwise hide the off-diagonal
    # confusions. Zero cells stay blank.
    masked = np.ma.masked_equal(matrix, 0)
    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(masked, cmap="Blues", norm=LogNorm(vmin=1, vmax=max(1, matrix.max())))
    fig.colorbar(image, ax=ax, label="Images (log scale)")
    # Class names are only readable up to ~50 classes; beyond that the
    # matrix is shown without per-class ticks (see the JSON for the values).
    if len(class_names) <= 50:
        ax.set_xticks(range(len(class_names)), labels=class_names, fontsize=7, rotation=90)
        ax.set_yticks(range(len(class_names)), labels=class_names, fontsize=7)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Confusion matrix - {dataset_name} (test set, {len(class_names)} classes)")
    ax.grid(False)
    fig.tight_layout()
    return fig


def predict(model, dataset, indices, class_names, device):
    """Return one prediction record per image index."""
    model.eval()
    records = []
    with torch.no_grad():
        for idx in indices:
            image, true_label = dataset[idx]
            predicted = model(image.unsqueeze(0).to(device)).argmax(dim=1).item()
            records.append({
                "index": idx,
                "true": int(true_label),
                "true_name": class_names[int(true_label)],
                "predicted": predicted,
                "predicted_name": class_names[predicted],
            })
    return records


def first_index_per_class(dataset, limit):
    """Index of the first image of each class, for up to `limit` classes."""
    first = {}
    for idx, label in enumerate(dataset.targets):
        first.setdefault(label, idx)
    return [first[label] for label in sorted(first)[:limit]]


def raw_image(dataset, idx, scale=2):
    """Image as the model sees it (resized and cropped, before normalization),
    as an upscaled HxWx3 uint8 array."""
    path, _ = dataset.samples[idx]
    size = dataset.image_size
    image = transforms.Compose([
        transforms.Resize(size + size // 8),
        transforms.CenterCrop(size),
    ])(load_rgb(path))
    return np.asarray(image, dtype=np.uint8).repeat(scale, axis=0).repeat(scale, axis=1)


def image_grid(images, columns, padding=4):
    """Arrange equally sized RGB images in a grid with a black border between them."""
    height, width, channels = images[0].shape
    rows = -(-len(images) // columns)
    grid = np.zeros(
        (rows * (height + padding) + padding, columns * (width + padding) + padding, channels),
        dtype=np.uint8,
    )
    for i, image in enumerate(images):
        top = padding + (i // columns) * (height + padding)
        left = padding + (i % columns) * (width + padding)
        grid[top:top + height, left:left + width] = image
    return grid


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")


def record_name(rec):
    # The label index keeps names unique even if two classes share a short name.
    return (
        f"class_{rec['true']:03d}_{safe_name(rec['true_name'])}"
        f"_pred_{rec['predicted']:03d}_{safe_name(rec['predicted_name'])}"
    )


def activation_maps(model, image):
    """Output of every convolutional block for one normalized image (C x H x W each)."""
    activations = {}
    hooks = [
        getattr(model, block).register_forward_hook(
            lambda _module, _inputs, output, block=block: activations.__setitem__(block, output)
        )
        for block in FEATURE_BLOCKS
    ]
    model.eval()
    with torch.no_grad():
        model(image.unsqueeze(0))
    for hook in hooks:
        hook.remove()
    return {block: activations[block][0].cpu() for block in FEATURE_BLOCKS}


def plot_activation_maps(original, activations, title):
    """Original image on the left; for each block, the CHANNELS_PER_BLOCK most
    active channels, so the shrinking resolution (32 -> 16 -> 8) is visible."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = len(activations)
    fig, axes = plt.subplots(
        rows, CHANNELS_PER_BLOCK + 1, figsize=(2 * (CHANNELS_PER_BLOCK + 1), 2.2 * rows)
    )
    for ax in axes.flat:
        ax.axis("off")
    axes[0, 0].imshow(original)
    axes[0, 0].set_title(f"input 3x{original.shape[0]}x{original.shape[1]}", fontsize=9)

    for row, (block, maps) in enumerate(activations.items()):
        strongest = maps.mean(dim=(1, 2)).argsort(descending=True)[:CHANNELS_PER_BLOCK]
        for col, channel in enumerate(strongest.tolist(), start=1):
            axes[row, col].imshow(maps[channel].numpy(), cmap="viridis")
            axes[row, col].set_title(f"ch {channel}", fontsize=8)
        channels, height, width = maps.shape
        axes[row, 1].text(
            -0.15, 0.5, f"{block}\n{channels}x{height}x{width}",
            transform=axes[row, 1].transAxes, ha="right", va="center", fontsize=10,
        )
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def log_activation_maps(mlflow, model, test_dataset, records, device):
    import matplotlib.pyplot as plt

    for rec in records:
        image, _ = test_dataset[rec["index"]]
        activations = activation_maps(model, image.to(device))
        fig = plot_activation_maps(
            raw_image(test_dataset, rec["index"], scale=1),
            activations,
            f"Activation maps - true: {rec['true_name']} | predicted: {rec['predicted_name']}",
        )
        mlflow.log_figure(fig, f"images/feature_maps/{record_name(rec)}.png")
        plt.close(fig)


def log_images(mlflow, test_dataset, class_records, sample_records, class_names):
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
            "class_order": class_names,
            "class_examples": class_records,
            "random_samples": sample_records,
        },
        "predictions.json",
    )


def log_confusion_matrix(mlflow, matrix, class_names, dataset_name):
    import matplotlib.pyplot as plt

    fig = plot_confusion_matrix(matrix.numpy(), class_names, dataset_name)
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
    mlflow.log_text(architecture_summary(model), "model/architecture.txt")


def architecture_summary(model):
    """Layer table with output shapes and parameters (torchinfo), or the plain repr."""
    try:
        from torchinfo import summary
    except ImportError:
        return str(model)
    size = HYPERPARAMS["image_size"]
    return str(summary(model, input_size=(1, 3, size, size), device="cpu", verbose=0))


def log_run_config(mlflow, model, manifest, device):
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
        "optimizer": "AdamW (state kept across rounds on each worker)",
        "lr_schedule": LR_SCHEDULE,
        "loss_function": "CrossEntropyLoss",
        # Data
        "dataset": manifest["name"],
        "dataset_uri": DATASET_URI,
        "train_samples": manifest["splits"]["train"]["num_images"],
        "train_chunks": manifest["splits"]["train"]["num_chunks"],
        "val_samples": manifest["splits"]["val"]["num_images"],
        "test_samples": manifest["splits"]["test"]["num_images"],
        # Model
        "num_classes": len(manifest["classes"]),
        "model": (
            f"CNN {len(CONV_CHANNELS)}x[Conv3x3-BN-ReLU-MaxPool]"
            f"({'-'.join(map(str, CONV_CHANNELS))})-GAP"
            + (f"-Linear({HYPERPARAMS['hidden_units']})-ReLU" if HYPERPARAMS["hidden_units"] else "")
            + f"-Dropout({DROPOUT})-Linear"
        ),
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "master_device": device_name(device),
        "torch_version": torch.__version__,
    })


def main():
    mlflow = setup_tracking()
    device = get_device()
    store = Store(DATASET_URI)
    manifest = load_manifest(store)
    class_names = class_display_names(manifest)
    num_classes = len(class_names)
    # Training resolution: IMAGE_SIZE on the master wins, then the dataset's
    # recommendation, then the default. It is sent to every worker.
    HYPERPARAMS["image_size"] = int(
        os.environ.get("IMAGE_SIZE") or manifest.get("image_size", IMAGE_SIZE)
    )
    train_chunks = manifest["splits"]["train"]["num_chunks"]
    if train_chunks < len(WORKERS):
        raise ValueError(
            f"El dataset tiene {train_chunks} chunks de entrenamiento y hay {len(WORKERS)} "
            "workers: cada worker necesita al menos un chunk."
        )
    print(
        f"Dataset '{manifest['name']}': {num_classes} clases, "
        f"{manifest['splits']['train']['num_images']} imágenes de entrenamiento "
        f"repartidas en {train_chunks} chunks entre {len(WORKERS)} workers. "
        f"Imágenes de {HYPERPARAMS['image_size']}x{HYPERPARAMS['image_size']}. "
        f"Master en {device_name(device)}."
    )

    # The master only needs validation and test; the workers download their own shards.
    val_dataset = ChunkDataset(
        fetch_chunks(store, "val", range(manifest["splits"]["val"]["num_chunks"])),
        train=False,
        image_size=HYPERPARAMS["image_size"],
    )
    test_dataset = ChunkDataset(
        fetch_chunks(store, "test", range(manifest["splits"]["test"]["num_chunks"])),
        train=False,
        image_size=HYPERPARAMS["image_size"],
    )
    global_model = ImageNetCNN(num_classes, HYPERPARAMS["hidden_units"]).to(device)

    with mlflow.start_run() if mlflow else nullcontext():
        if mlflow:
            log_run_config(mlflow, global_model, manifest, device)

        for r in range(1, ROUNDS + 1):
            print(f"=== Ronda de entrenamiento paralelo {r}/{ROUNDS} (lr={round_learning_rate(r):.6f}) ===")
            # Weights travel on CPU so that no machine needs CUDA to read them.
            global_weights = cpu_state_dict(global_model)
            round_started = time.perf_counter()

            # Distribuir el trabajo en paralelo a los workers
            with ThreadPoolExecutor(max_workers=len(WORKERS)) as executor:
                futures = [
                    executor.submit(train_on_worker, addr, global_weights, shard_index, r)
                    for shard_index, addr in enumerate(WORKERS)
                ]
                results = [f.result() for f in futures]

            round_time_s = time.perf_counter() - round_started
            metrics = {"round_time_s": round_time_s, "learning_rate": round_learning_rate(r)}
            for idx, res in enumerate(results):
                print(
                    f"  Worker {idx + 1}/{len(WORKERS)} ({WORKERS[idx][0]}:{WORKERS[idx][1]}, "
                    f"{res.get('device', '?')}) -> "
                    f"Loss: {res['loss']:.4f} | Acc: {100 * res['accuracy']:.2f}% | "
                    f"{res['train_time_s']:.1f}s"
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
            val = evaluate(global_model, val_dataset, device)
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
                        f"worker_{idx}_{key}": res[field]
                        for idx, res in enumerate(results)
                        for key, field in (("train_samples", "num_samples"), ("device", "device"))
                        if field in res
                    })

        test = evaluate(global_model, test_dataset, device)
        matrix = confusion_matrix(test["preds"], test["labels"], num_classes)

        print("\n=== Resultado final ===")
        print(f"  Train loss: {metrics['train_loss']:.4f} | Train acc: {100 * metrics['train_accuracy']:.2f}%")
        print(f"  Val loss:   {metrics['val_loss']:.4f} | Val acc:   {100 * metrics['val_accuracy']:.2f}%")
        print(f"  Test loss:  {test['loss']:.4f} | Test acc:  {100 * test['accuracy']:.2f}%")
        print(f"  (Azar con {num_classes} clases: {100 / num_classes:.2f}%)")

        sample_indices = random.sample(
            range(len(test_dataset)), min(NUM_PREDICTION_SAMPLES, len(test_dataset))
        )
        sample_records = predict(global_model, test_dataset, sample_indices, class_names, device)
        print("\n--- Predicciones de prueba ---")
        for rec in sample_records:
            print(
                f"Imagen #{rec['index']}: Clase real = '{rec['true_name']}' | "
                f"La red dice que es = '{rec['predicted_name']}'"
            )

        if mlflow:
            class_records = predict(
                global_model,
                test_dataset,
                first_index_per_class(test_dataset, NUM_CLASS_EXAMPLES),
                class_names,
                device,
            )
            mlflow.log_metrics({"test_loss": test["loss"], "test_accuracy": test["accuracy"]})
            log_confusion_matrix(mlflow, matrix, class_names, manifest["name"])
            log_images(mlflow, test_dataset, class_records, sample_records, class_names)
            log_activation_maps(
                mlflow, global_model, test_dataset, class_records[:NUM_FEATURE_MAP_IMAGES], device
            )
            log_model_weights(mlflow, global_model)
            print(
                "\nRun registrado en MLflow (parámetros, métricas, matriz de confusión, "
                "imágenes, mapas de activación y modelo)."
            )


if __name__ == "__main__":
    main()
