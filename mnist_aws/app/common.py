import pickle
import struct

import torch.nn as nn
from torchvision import datasets, transforms

# EMNIST "balanced": 47 classes (digits, uppercase and the lowercase letters that
# do not look like their uppercase version), 112,800 train / 18,800 test images.
EMNIST_SPLIT = "balanced"
NUM_CLASSES = 47

# Train set split: the first TRAIN_SIZE images are shared among the workers for
# training; the remaining 12,800 are a validation set for the master.
TRAIN_SIZE = 100_000


def shard_range(shard_index, num_shards, total=TRAIN_SIZE):
    """[start, end) of the training images assigned to one shard.

    Shards are contiguous and equally sized; the last shard also takes the
    remainder so that every training image is used exactly once.
    """
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError(f"Shard inválido: índice {shard_index} de {num_shards}")
    size = total // num_shards
    start = shard_index * size
    end = total if shard_index == num_shards - 1 else start + size
    return start, end


def upright(image):
    """EMNIST images are stored transposed; flip them back to reading orientation."""
    return image.transpose(1, 2)


def emnist_dataset(train):
    transform = transforms.Compose([
        transforms.ToTensor(),
        upright,
        transforms.Normalize((0.1751,), (0.3332,)),
    ])
    return datasets.EMNIST(
        root="./data", split=EMNIST_SPLIT, train=train, download=True, transform=transform
    )


class EMNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, NUM_CLASSES),
        )

    def forward(self, x):
        return self.net(x)


def send_msg(sock, obj):
    """Serializa un objeto y lo envía precedido por su tamaño (4 bytes)."""
    data = pickle.dumps(obj)
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_all(sock, n):
    """Lee exactamente n bytes del socket."""
    buffer = bytearray()
    while len(buffer) < n:
        packet = sock.recv(n - len(buffer))
        if not packet:
            return None
        buffer.extend(packet)
    return bytes(buffer)


def recv_msg(sock):
    """Recibe un mensaje completo y lo deserializa."""
    raw_len = recv_all(sock, 4)
    if not raw_len:
        return None
    msg_len = struct.unpack(">I", raw_len)[0]
    raw_data = recv_all(sock, msg_len)
    if not raw_data:
        return None
    return pickle.loads(raw_data)