import json
import os
import pickle
import shutil
import struct
import tarfile
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# Images are resized to IMAGE_SIZE x IMAGE_SIZE RGB and normalized with the
# standard ImageNet statistics.
IMAGE_SIZE = 64
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Layout of the prepared dataset (see prepare_dataset.py):
#   <DATASET_URI>/manifest.json
#   <DATASET_URI>/{train,val,test}/chunk_00000.tar   (images + labels.txt)
MANIFEST = "manifest.json"
LABELS_FILE = "labels.txt"
SPLITS = ("train", "val", "test")

# Names of the convolutional blocks, used to hook their activation maps.
FEATURE_BLOCKS = ("block1", "block2", "block3")


def default_data_dir():
    """Local cache for the downloaded chunks: the instance store NVMe when mounted."""
    if os.path.ismount("/mnt/nvme"):
        return "/mnt/nvme/data"
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


DATA_DIR = os.environ.get("DATA_DIR") or default_data_dir()
DATASET_URI = os.environ.get("DATASET_URI", "")


def shard_range(shard_index, num_shards, total):
    """[start, end) of the training chunks assigned to one shard.

    Shards are contiguous and equally sized; the last shard also takes the
    remainder so that every training chunk is used exactly once.
    """
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError(f"Shard inválido: índice {shard_index} de {num_shards}")
    if total < num_shards:
        raise ValueError(f"Hay {total} chunks de entrenamiento para {num_shards} workers")
    size = total // num_shards
    start = shard_index * size
    end = total if shard_index == num_shards - 1 else start + size
    return start, end


class Store:
    """Where the prepared dataset lives: s3://bucket/prefix, or a local directory
    (handy for local tests without AWS)."""

    def __init__(self, uri):
        if not uri:
            raise ValueError("DATASET_URI no está definida (ej: s3://<bucket>/dataset).")
        self.uri = uri.rstrip("/")
        self.is_s3 = self.uri.startswith("s3://")
        if self.is_s3:
            import boto3

            self.bucket, _, self.prefix = self.uri[len("s3://"):].partition("/")
            self.s3 = boto3.client("s3")
        else:
            self.root = self.uri.removeprefix("file://")

    def _key(self, name):
        return f"{self.prefix}/{name}" if self.prefix else name

    def exists(self, name):
        if not self.is_s3:
            return os.path.exists(os.path.join(self.root, name))
        from botocore.exceptions import ClientError

        try:
            self.s3.head_object(Bucket=self.bucket, Key=self._key(name))
            return True
        except ClientError as error:
            if error.response["Error"]["Code"] in ("404", "NoSuchKey", "NotFound"):
                return False
            raise

    def download(self, name, dest):
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        if self.is_s3:
            self.s3.download_file(self.bucket, self._key(name), dest)
        else:
            shutil.copyfile(os.path.join(self.root, name), dest)

    def upload(self, path, name):
        if self.is_s3:
            self.s3.upload_file(path, self.bucket, self._key(name))
        else:
            target = os.path.join(self.root, name)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            shutil.copyfile(path, target)


def chunk_name(split, index):
    return f"{split}/chunk_{index:05d}.tar"


def load_manifest(store, data_dir=DATA_DIR):
    """Download (always fresh, it is tiny) and parse the dataset manifest."""
    if not store.exists(MANIFEST):
        raise FileNotFoundError(
            f"No existe {store.uri}/{MANIFEST}. Prepara el dataset primero: ./mnist.sh prepare"
        )
    path = os.path.join(data_dir, MANIFEST)
    store.download(MANIFEST, path)
    with open(path) as f:
        return json.load(f)


def class_display_names(manifest):
    """Readable name per label index, e.g. 'goldfish' instead of 'n01443537'."""
    names = manifest.get("class_names", {})
    return [names.get(wnid, wnid).split(",")[0].strip() for wnid in manifest["classes"]]


def _extract(tar_path, target):
    with tarfile.open(tar_path) as tar:
        if hasattr(tarfile, "data_filter"):
            tar.extractall(target, filter="data")
        else:
            tar.extractall(target)


def fetch_chunks(store, split, chunk_ids, data_dir=DATA_DIR, max_parallel=16):
    """Download and extract chunks in parallel (idempotent: already extracted chunks
    are reused). Return the list of (image_path, label)."""

    def fetch(index):
        target = os.path.join(data_dir, split, f"chunk_{index:05d}")
        done = os.path.join(target, ".done")
        if not os.path.exists(done):
            shutil.rmtree(target, ignore_errors=True)
            os.makedirs(target)
            tar_path = target + ".tar"
            store.download(chunk_name(split, index), tar_path)
            _extract(tar_path, target)
            os.remove(tar_path)
            open(done, "w").close()
        with open(os.path.join(target, LABELS_FILE)) as f:
            rows = [line.split() for line in f if line.strip()]
        return [(os.path.join(target, name), int(label)) for name, label in rows]

    with ThreadPoolExecutor(max_parallel) as executor:
        chunks = list(executor.map(fetch, chunk_ids))
    return [sample for chunk in chunks for sample in chunk]


def image_transform(train):
    """Resize + crop to IMAGE_SIZE; light augmentation (random crop and flip) for training."""
    steps = [transforms.Resize(IMAGE_SIZE + IMAGE_SIZE // 8)]
    if train:
        steps += [transforms.RandomCrop(IMAGE_SIZE), transforms.RandomHorizontalFlip()]
    else:
        steps += [transforms.CenterCrop(IMAGE_SIZE)]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


class ChunkDataset(Dataset):
    """Images extracted from the dataset chunks, as (tensor, label)."""

    def __init__(self, samples, train):
        self.samples = samples
        self.targets = [label for _, label in samples]
        self.transform = image_transform(train)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return self.transform(load_rgb(path)), label


def conv_block(in_channels, out_channels):
    """Conv 3x3 -> BatchNorm -> ReLU -> MaxPool (halves the height and width)."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class ImageNetCNN(nn.Module):
    """3x64x64 -> block1 32x32x32 -> block2 64x16x16 -> block3 128x8x8
    -> global average pooling -> linear classifier."""

    def __init__(self, num_classes):
        super().__init__()
        self.block1 = conv_block(3, 32)
        self.block2 = conv_block(32, 64)
        self.block3 = conv_block(64, 128)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.block3(self.block2(self.block1(x)))
        return self.classifier(torch.flatten(self.pool(x), 1))


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_name(device):
    return f"GPU: {torch.cuda.get_device_name(device)}" if device.type == "cuda" else "CPU"


def cpu_state_dict(model):
    """Weights on CPU, so they can be pickled and loaded on a machine without CUDA."""
    return {key: value.detach().cpu() for key, value in model.state_dict().items()}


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
