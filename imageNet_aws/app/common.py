import json
import os
import re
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

# Images are resized to image_size x image_size RGB and normalized with the
# standard ImageNet statistics.
# Default training resolution. A prepared dataset may recommend another one in
# its manifest ("image_size"), and IMAGE_SIZE on the master overrides both.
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
FEATURE_BLOCKS = ("block1", "block2", "block3", "block4")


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

    def cache_dir(self, data_dir):
        """Local cache for this dataset: one folder per dataset URI, so chunks of
        different datasets never mix."""
        return os.path.join(data_dir, re.sub(r"[^A-Za-z0-9]+", "_", self.uri).strip("_"))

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
    path = os.path.join(store.cache_dir(data_dir), MANIFEST)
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
        target = os.path.join(store.cache_dir(data_dir), split, f"chunk_{index:05d}")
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


AUGMENTATIONS = ("light", "strong")


def image_transform(train, image_size=IMAGE_SIZE, augment="light"):
    """Resize + crop to image_size. Training images are augmented:
    - light:  random crop + horizontal flip.
    - strong: random crop of random size and aspect (35-100% of the image) +
              flip + random brightness/contrast/saturation/hue. Harder to
              memorize, so the model generalizes better (needs more rounds)."""
    if train and augment == "strong":
        steps = [
            transforms.RandomResizedCrop(image_size, scale=(0.35, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
        ]
    elif train:
        steps = [
            transforms.Resize(image_size + image_size // 8),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(),
        ]
    else:
        steps = [transforms.Resize(image_size + image_size // 8), transforms.CenterCrop(image_size)]
    steps += [transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    return transforms.Compose(steps)


def load_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


class ChunkDataset(Dataset):
    """Images extracted from the dataset chunks, as (tensor, label)."""

    def __init__(self, samples, train, image_size=IMAGE_SIZE, augment="light"):
        self.samples = samples
        self.targets = [label for _, label in samples]
        self.image_size = image_size
        self.transform = image_transform(train, image_size, augment)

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


# Channels of each convolutional block; also used to describe the model in MLflow.
CONV_CHANNELS = (64, 128, 256, 256)
DROPOUT = 0.3
# Neurons of the hidden fully connected layer between the convolutions and the
# classifier (0 = no hidden layer). The master sends it to the workers.
DEFAULT_HIDDEN_UNITS = 512


class ImageNetCNN(nn.Module):
    """3x64x64 -> block1 64x32x32 -> block2 128x16x16 -> block3 256x8x8
    -> block4 256x4x4 -> global average pooling -> [Linear -> ReLU] -> dropout
    -> linear classifier."""

    def __init__(self, num_classes, hidden_units=0):
        super().__init__()
        self.num_classes = num_classes
        self.hidden_units = hidden_units
        c1, c2, c3, c4 = CONV_CHANNELS
        self.block1 = conv_block(3, c1)
        self.block2 = conv_block(c1, c2)
        self.block3 = conv_block(c2, c3)
        self.block4 = conv_block(c3, c4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        # Optional hidden layer: the ReLU lets the classifier learn non-linear
        # combinations of the convolutional features, not only a weighted sum.
        if hidden_units > 0:
            self.hidden = nn.Sequential(nn.Linear(c4, hidden_units), nn.ReLU(inplace=True))
            features = hidden_units
        else:
            self.hidden = nn.Identity()
            features = c4
        # Randomly zeroes features while training so the larger model does not memorize.
        self.dropout = nn.Dropout(DROPOUT)
        self.classifier = nn.Linear(features, num_classes)

    def forward(self, x):
        x = self.block4(self.block3(self.block2(self.block1(x))))
        x = self.hidden(torch.flatten(self.pool(x), 1))
        return self.classifier(self.dropout(x))


def make_optimizer(model, learning_rate, weight_decay):
    """AdamW: Adam with weight decay applied directly to the weights, which pulls
    them towards 0 so the model cannot rely on a few huge weights (memorization).
    Biases and BatchNorm parameters (1-D) are not decayed, as usual."""
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=learning_rate,
    )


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
