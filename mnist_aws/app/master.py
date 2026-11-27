import random
import socket
from concurrent.futures import ThreadPoolExecutor

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from common import MNISTNet, recv_msg, send_msg
import os

WORKERS = [
    (os.environ.get("WORKER_1_HOST", "mnist-worker-1"), 5001),
    (os.environ.get("WORKER_2_HOST", "mnist-worker-2"), 5002),
]

ROUNDS = 3


def train_on_worker(worker_addr, global_weights):
    host, port = worker_addr
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.connect((host, port))
        send_msg(sock, global_weights)
        response = recv_msg(sock)
    return response


def average_weights(weights_list):
    avg_state = {}
    for key in weights_list[0].keys():
        stacked = torch.stack([w[key].float() for w in weights_list])
        avg_state[key] = stacked.mean(dim=0)
    return avg_state


def evaluate_and_predict(model):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,)),
    ])
    test_dataset = datasets.MNIST(
        root="./data", train=False, download=True, transform=transform
    )
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False)

    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            preds = model(images).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    print(f"\nPrecisión global en test: {100 * correct / total:.2f}%\n")

    # Predicción individual de 5 ejemplos aleatorios
    print("--- Predicciones de prueba (0 al 9) ---")
    with torch.no_grad():
        for i in range(5):
            idx = random.randint(0, len(test_dataset) - 1)
            image, true_label = test_dataset[idx]
            logits = model(image.unsqueeze(0))
            predicted_digit = logits.argmax(dim=1).item()
            print(
                f"Imagen #{idx}: Número real = {true_label} | "
                f"La red dice que es el número = {predicted_digit}"
            )


def main():
    global_model = MNISTNet()

    for r in range(1, ROUNDS + 1):
        print(f"=== Ronda de entrenamiento paralelo {r}/{ROUNDS} ===")
        global_weights = global_model.state_dict()

        # Distribuir el trabajo en paralelo a los 2 contenedores Ubuntu
        with ThreadPoolExecutor(max_workers=len(WORKERS)) as executor:
            futures = [
                executor.submit(train_on_worker, addr, global_weights)
                for addr in WORKERS
            ]
            results = [f.result() for f in futures]

        for idx, res in enumerate(results):
            print(f"  Worker {idx} (puerto {WORKERS[idx][1]}) -> Loss: {res['loss']:.4f}")

        # Promediar pesos y actualizar modelo global
        new_weights = average_weights([r["weights"] for r in results])
        global_model.load_state_dict(new_weights)

    evaluate_and_predict(global_model)


if __name__ == "__main__":
    main()