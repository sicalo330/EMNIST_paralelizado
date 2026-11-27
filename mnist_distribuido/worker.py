import os
import socket
import time

import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from common import TRAIN_SIZE, EMNISTNet, emnist_dataset, recv_msg, send_msg

PORT = int(os.environ.get("PORT", 5021))
WORKER_ID = int(os.environ.get("WORKER_ID", 0))
NUM_WORKERS = 2


def load_data_shard(worker_id, num_workers):
    """This worker's slice of the training split (validation images excluded)."""
    full_dataset = emnist_dataset(train=True)
    shard_size = TRAIN_SIZE // num_workers
    start = worker_id * shard_size
    end = start + shard_size
    return Subset(full_dataset, range(start, end))


def train_one_epoch(model, loader, optimizer, criterion):
    """Return the average loss and the accuracy over this epoch's batches."""
    model.train()
    total_loss = 0.0
    correct = 0
    seen = 0

    for images, labels in loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)

    return total_loss / seen, correct / seen


def train_round(model, shard, config):
    """Train locally with the hyperparameters sent by the master."""
    loader = DataLoader(shard, batch_size=config["batch_size"], shuffle=True)
    optimizer = optim.Adam(model.parameters(), lr=config["learning_rate"])
    criterion = nn.CrossEntropyLoss()

    loss, accuracy = 0.0, 0.0
    for _ in range(config["local_epochs"]):
        loss, accuracy = train_one_epoch(model, loader, optimizer, criterion)
    return loss, accuracy


def main():
    print(f"[Worker {WORKER_ID}] Cargando su parte del dataset EMNIST (balanced)...", flush=True)
    shard = load_data_shard(WORKER_ID, NUM_WORKERS)
    model = EMNISTNet()

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", PORT))
    server.listen(1)
    print(
        f"[Worker {WORKER_ID}] {len(shard)} imágenes de entrenamiento. "
        f"Escuchando en el puerto {PORT}...",
        flush=True,
    )

    while True:
        conn, addr = server.accept()
        with conn:
            message = recv_msg(conn)
            if message is None:
                continue

            model.load_state_dict(message["weights"])
            config = message["config"]
            started = time.perf_counter()
            loss, accuracy = train_round(model, shard, config)
            train_time_s = time.perf_counter() - started
            print(
                f"[Worker {WORKER_ID}] Ronda terminada ({config['local_epochs']} época/s, "
                f"lr={config['learning_rate']}, batch={config['batch_size']}) "
                f"| Loss: {loss:.4f} | Acc: {100 * accuracy:.2f}% "
                f"| Tiempo: {train_time_s:.2f}s",
                flush=True,
            )
            send_msg(
                conn,
                {
                    "weights": model.state_dict(),
                    "loss": loss,
                    "accuracy": accuracy,
                    "train_time_s": train_time_s,
                    "num_samples": len(shard),
                },
            )


if __name__ == "__main__":
    main()
