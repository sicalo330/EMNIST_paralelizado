import os
import socket
import time

import torch.nn as nn
from torch.utils.data import DataLoader

from common import (
    DATASET_URI,
    ChunkDataset,
    IMAGE_SIZE,
    ImageNetCNN,
    Store,
    cpu_state_dict,
    device_name,
    fetch_chunks,
    get_device,
    load_manifest,
    make_optimizer,
    recv_msg,
    send_msg,
    shard_range,
)

# The worker only needs to know which port to listen on. Its shard of the
# dataset and the hyperparameters are assigned by the master in every round,
# so the same command works on every worker machine.
PORT = int(os.environ.get("PORT", 5001))
LOADER_PROCESSES = int(os.environ.get("LOADER_PROCESSES", min(4, os.cpu_count() or 1)))


def train_one_epoch(model, loader, optimizer, criterion, device):
    """Return the average loss and the accuracy over this epoch's batches."""
    model.train()
    total_loss = 0.0
    correct = 0
    seen = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)

    return total_loss / seen, correct / seen


def train_round(model, optimizer, shard, config, device):
    """Train locally with the hyperparameters sent by the master."""
    loader = DataLoader(
        shard,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=LOADER_PROCESSES,
        pin_memory=device.type == "cuda",
        # BatchNorm cannot train on a last batch of a single image.
        drop_last=len(shard) > config["batch_size"],
    )
    # The optimizer persists across rounds (Adam keeps its moment estimates);
    # only the learning rate is updated with the value the master sends.
    for group in optimizer.param_groups:
        group["lr"] = config["learning_rate"]
    criterion = nn.CrossEntropyLoss()

    loss, accuracy = 0.0, 0.0
    for _ in range(config["local_epochs"]):
        loss, accuracy = train_one_epoch(model, loader, optimizer, criterion, device)
    return loss, accuracy


class ShardCache:
    """Downloads this worker's shard the first time it is assigned (from S3 to the
    local disk) and keeps it for the following rounds."""

    def __init__(self):
        self.key = None
        self.dataset = None
        self.num_classes = None
        self.label = ""

    def get(self, shard_index, num_shards, image_size, dataset_uri, augment):
        key = (shard_index, num_shards, image_size, dataset_uri, augment)
        if self.key != key:
            store = Store(dataset_uri)
            manifest = load_manifest(store)
            total = manifest["splits"]["train"]["num_chunks"]
            start, end = shard_range(shard_index, num_shards, total)
            started = time.perf_counter()
            samples = fetch_chunks(store, "train", range(start, end))
            self.dataset = ChunkDataset(
                samples, train=True, image_size=image_size, augment=augment
            )
            self.num_classes = len(manifest["classes"])
            self.key = key
            self.label = f"[Worker {shard_index + 1}/{num_shards}]"
            print(
                f"{self.label} Shard: chunks {start}-{end - 1} ({len(samples)} imágenes) "
                f"listos en disco local en {time.perf_counter() - started:.1f}s",
                flush=True,
            )
        return self.dataset


def main():
    device = get_device()
    hardware = device_name(device)
    print(f"[Worker :{PORT}] Dispositivo de entrenamiento: {hardware}", flush=True)

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", PORT))
    server.listen(1)
    print(
        f"[Worker :{PORT}] Escuchando en el puerto {PORT}. "
        "El master le asignará su parte del dataset en cada ronda.",
        flush=True,
    )

    cache = ShardCache()
    model = None
    optimizer = None
    while True:
        conn, addr = server.accept()
        with conn:
            message = recv_msg(conn)
            if message is None:
                continue

            config = message["config"]
            shard = cache.get(
                config["shard_index"],
                config["num_shards"],
                config.get("image_size", IMAGE_SIZE),
                # The master's dataset wins; DATASET_URI is only the fallback.
                config.get("dataset_uri") or DATASET_URI,
                config.get("augment", "light"),
            )
            # The master decides the architecture and the dataset (number of
            # classes); rebuild the model whenever either changed.
            hidden_units = config.get("hidden_units", 0)
            rebuilt = model is None or (model.num_classes, model.hidden_units) != (
                cache.num_classes, hidden_units
            )
            if rebuilt:
                model = ImageNetCNN(cache.num_classes, hidden_units).to(device)
            # A new training run (round 1) or a new model starts with a fresh
            # AdamW state; later rounds of the same run keep it.
            if rebuilt or optimizer is None or config.get("round", 1) == 1:
                optimizer = make_optimizer(
                    model, config["learning_rate"], config.get("weight_decay", 0.0)
                )

            model.load_state_dict(message["weights"])
            started = time.perf_counter()
            loss, accuracy = train_round(model, optimizer, shard, config, device)
            train_time_s = time.perf_counter() - started
            print(
                f"{cache.label} {len(shard)} imágenes | {hardware} | "
                f"{config['local_epochs']} época/s, lr={config['learning_rate']:.6f}, "
                f"batch={config['batch_size']} | Loss: {loss:.4f} | "
                f"Acc: {100 * accuracy:.2f}% | Tiempo: {train_time_s:.2f}s",
                flush=True,
            )
            send_msg(
                conn,
                {
                    # On CPU, so the master can load them without CUDA.
                    "weights": cpu_state_dict(model),
                    "loss": loss,
                    "accuracy": accuracy,
                    "train_time_s": train_time_s,
                    "num_samples": len(shard),
                    "device": hardware,
                },
            )


if __name__ == "__main__":
    main()
