import os
import socket
import time

import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from common import EMNISTNet, emnist_dataset, recv_msg, send_msg, shard_range

# The worker only needs to know which port to listen on. Its shard of the
# dataset and the hyperparameters are assigned by the master in every round,
# so the same command works on every worker machine.
PORT = int(os.environ.get("PORT", 5001))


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
    print(f"[Worker :{PORT}] Cargando el dataset EMNIST (balanced)...", flush=True)
    train_dataset = emnist_dataset(train=True)
    model = EMNISTNet()

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", PORT))
    server.listen(1)
    print(
        f"[Worker :{PORT}] Escuchando en el puerto {PORT}. "
        "El master le asignará su parte del dataset en cada ronda.",
        flush=True,
    )

    while True:
        conn, addr = server.accept()
        with conn:
            message = recv_msg(conn)
            if message is None:
                continue

            config = message["config"]
            start, end = shard_range(config["shard_index"], config["num_shards"])
            shard = Subset(train_dataset, range(start, end))
            label = f"[Worker {config['shard_index'] + 1}/{config['num_shards']}]"

            model.load_state_dict(message["weights"])
            started = time.perf_counter()
            loss, accuracy = train_round(model, shard, config)
            train_time_s = time.perf_counter() - started
            print(
                f"{label} Imágenes {start}-{end - 1} ({len(shard)}) | "
                f"{config['local_epochs']} época/s, lr={config['learning_rate']}, "
                f"batch={config['batch_size']} | Loss: {loss:.4f} | "
                f"Acc: {100 * accuracy:.2f}% | Tiempo: {train_time_s:.2f}s",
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
