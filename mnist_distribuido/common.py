import pickle
import struct
import torch.nn as nn


class MNISTNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10),  # 10 clases: dígitos del 0 al 9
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