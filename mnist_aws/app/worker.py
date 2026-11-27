import os
import socket
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from common import MNISTNet, recv_msg, send_msg

PORT = int(os.environ.get("PORT", 5001))
WORKER_ID = int(os.environ.get("WORKER_ID", 0))
NUM_WORKERS = 2


def load_data_shard(worker_id, num_workers):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    full_dataset = datasets.MNIST(
        root="./data", train=True, download=True, transform=transform
    )
    shard_size = len(full_dataset) // num_workers
    start = worker_id * shard_size
    end = start + shard_size
    subset = Subset(full_dataset, range(start, end))
    return DataLoader(subset, batch_size=64, shuffle=True)


def train_one_epoch(model, loader):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    model.train()
    total_loss = 0.0

    for images, labels in loader:
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


def main():
    print(f"[Worker {WORKER_ID}] Cargando mitad del dataset MNIST...", flush=True)
    loader = load_data_shard(WORKER_ID, NUM_WORKERS)
    model = MNISTNet()

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", PORT))
    server.listen(1)
    print(f"[Worker {WORKER_ID}] Escuchando en el puerto {PORT}...", flush=True)

    while True:
        conn, addr = server.accept()
        with conn:
            weights = recv_msg(conn)
            if weights is None:
                continue

            model.load_state_dict(weights)
            avg_loss = train_one_epoch(model, loader)
            print(
                f"[Worker {WORKER_ID}] Época terminada | Loss: {avg_loss:.4f}",
                flush=True,
            )
            send_msg(conn, {"weights": model.state_dict(), "loss": avg_loss})


if __name__ == "__main__":
    main()