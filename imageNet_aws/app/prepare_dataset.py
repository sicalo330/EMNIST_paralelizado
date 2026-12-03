"""Build the chunked dataset once and upload it (to S3 or a local directory).

Run on the master (./mnist.sh prepare), never on the laptop:

    python3 prepare_dataset.py --source <url|s3://...|path> --dest s3://<bucket>/dataset

The source is an archive (.zip, .tar, .tar.gz) or a directory in ImageFolder
style. Supported layouts:
  * train/<class>/**/*.JPEG and val/<class>/**/*.JPEG       (ImageFolder)
  * Tiny ImageNet: val/images/*.JPEG + val/val_annotations.txt
  * ILSVRC (Kaggle): flat val/*.JPEG + LOC_val_solution.csv
  * ImageNet-100 (Kaggle ambityga/imagenet100): train.X1..train.X4/<class>/ and
    val.X/<class>/, with Labels.json
Class names are read from words.txt, LOC_synset_mapping.txt or Labels.json.

The training list is shuffled with a fixed seed before chunking: ImageFolder
orders images by class, and without the shuffle each worker's shard would only
contain a few classes (non-IID data), which breaks FedAvg.

Zip and plain tar archives are read member by member (no full extraction), so
the master's disk only holds the archive plus one chunk at a time. Compressed
tar archives cannot be read randomly: they are extracted and deleted first.
"""

import argparse
import csv
import io
import json
import os
import random
import shutil
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial

from common import LABELS_FILE, MANIFEST, SPLITS, Store, chunk_name

IMAGE_EXTENSIONS = (".jpeg", ".jpg", ".png")
MAX_UPLOADS_IN_FLIGHT = 8


class ZipSource:
    def __init__(self, path):
        self.archive = zipfile.ZipFile(path)

    def names(self):
        return [info.filename for info in self.archive.infolist() if not info.is_dir()]

    def read(self, name):
        return self.archive.read(name)


class TarSource:
    """Uncompressed tar: members can be read in any order by seeking."""

    def __init__(self, path):
        self.archive = tarfile.open(path, "r:")
        self.members = {m.name: m for m in self.archive.getmembers() if m.isfile()}

    def names(self):
        return list(self.members)

    def read(self, name):
        return self.archive.extractfile(self.members[name]).read()


class DirSource:
    def __init__(self, root):
        self.root = root

    def names(self):
        return [
            os.path.relpath(os.path.join(dirpath, f), self.root)
            for dirpath, _, files in os.walk(self.root)
            for f in files
        ]

    def read(self, name):
        with open(os.path.join(self.root, name), "rb") as f:
            return f.read()


def obtain(source, workdir):
    """Return (local path, downloaded?) for the source; remote sources are downloaded."""
    if source.startswith(("http://", "https://")):
        filename = os.path.basename(urllib.parse.urlparse(source).path) or "dataset"
        dest = os.path.join(workdir, filename)
        print(f"Descargando {filename} ...", flush=True)
        urllib.request.urlretrieve(source, dest)
        return dest, True
    if source.startswith("s3://"):
        bucket, _, key = source[len("s3://"):].partition("/")
        dest = os.path.join(workdir, os.path.basename(key))
        print(f"Descargando {source} ...", flush=True)
        import boto3

        boto3.client("s3").download_file(bucket, key, dest)
        return dest, True
    if not os.path.exists(source):
        raise FileNotFoundError(f"No existe la fuente: {source}")
    return source, False


def open_source(path, workdir, downloaded):
    if os.path.isdir(path):
        return DirSource(path)
    if zipfile.is_zipfile(path):
        return ZipSource(path)
    if tarfile.is_tarfile(path):
        try:
            return TarSource(path)
        except tarfile.ReadError:
            pass
        # Compressed tar: extract once, then free the archive's space.
        target = os.path.join(workdir, "extracted")
        print("Archivo .tar comprimido: extrayendo (no admite lectura aleatoria) ...", flush=True)
        with tarfile.open(path) as tar:
            if hasattr(tarfile, "data_filter"):
                tar.extractall(target, filter="data")
            else:
                tar.extractall(target)
        if downloaded:
            os.remove(path)
        return DirSource(target)
    raise ValueError(f"Formato no soportado: {path} (usa .zip, .tar, .tar.gz o un directorio)")


def split_parts(name, split):
    """Path components after the '<split>' directory (also '<split>.X1', '<split>.X'),
    or None if the file is not inside it."""
    parts = name.replace("\\", "/").split("/")
    for i, part in enumerate(parts[:-1]):
        if part == split or part.startswith(split + "."):
            return parts[i + 1:]
    return None


def read_class_names(source, names):
    """wnid -> readable name, from words.txt or LOC_synset_mapping.txt."""
    mapping = {}
    for name in names:
        if os.path.basename(name) == "Labels.json":  # ImageNet-100 on Kaggle
            mapping.update(json.loads(source.read(name)))
        elif os.path.basename(name) in ("words.txt", "LOC_synset_mapping.txt"):
            for line in source.read(name).decode("utf-8", "replace").splitlines():
                wnid, _, label = line.replace("\t", " ").partition(" ")
                if wnid and label:
                    mapping[wnid] = label.strip()
    return mapping


def read_val_labels(source, names):
    """filename -> class, for layouts whose val images are not in class folders."""
    labels = {}
    for name in names:
        base = os.path.basename(name)
        if base == "val_annotations.txt":  # Tiny ImageNet
            for line in source.read(name).decode().splitlines():
                cols = line.split("\t")
                if len(cols) >= 2:
                    labels[cols[0]] = cols[1]
        elif base == "LOC_val_solution.csv":  # ILSVRC on Kaggle
            rows = csv.DictReader(io.StringIO(source.read(name).decode()))
            for row in rows:
                labels[row["ImageId"] + ".JPEG"] = row["PredictionString"].split()[0]
    return labels


def index(source):
    """Return (train, test, classes, class_names), samples as (member name, label)."""
    names = [n for n in source.names() if n.lower().endswith(IMAGE_EXTENSIONS)]
    all_names = source.names()

    train_by_class = []
    for name in names:
        parts = split_parts(name, "train")
        if parts and len(parts) >= 2:
            train_by_class.append((name, parts[0]))
    classes = sorted({cls for _, cls in train_by_class})
    if not classes:
        raise ValueError("No se encontraron imágenes en train/<clase>/ dentro de la fuente.")
    class_to_idx = {cls: i for i, cls in enumerate(classes)}

    val_labels = read_val_labels(source, all_names)
    test = []
    for name in names:
        parts = split_parts(name, "val")
        if not parts:
            continue
        cls = parts[0] if len(parts) >= 2 and parts[0] in class_to_idx else None
        cls = cls or val_labels.get(os.path.basename(name))
        if cls in class_to_idx:
            test.append((name, class_to_idx[cls]))

    train = [(name, class_to_idx[cls]) for name, cls in train_by_class]
    return train, test, classes, read_class_names(source, all_names)


def shrink(data, short_side):
    """Re-encode an image as JPEG with its shorter side resized to short_side
    (never upscaled). Runs in worker processes, so it must be top-level."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        image = image.convert("RGB")
        scale = short_side / min(image.size)
        if scale < 1:
            size = (round(image.width * scale), round(image.height * scale))
            image = image.resize(size, Image.BILINEAR)
        out = io.BytesIO()
        image.save(out, "JPEG", quality=90)
        return out.getvalue()


def write_split(source, store, split, samples, chunk_size, workdir, resize=None, pool=None):
    """Pack the samples into tar chunks and upload them; return the number of chunks.

    With resize, every image is shrunk in parallel (pool) before packing: the
    dataset gets much smaller and the workers no longer decode large photos."""
    num_chunks = -(-len(samples) // chunk_size)
    pending = []

    def upload(path, index):
        store.upload(path, chunk_name(split, index))
        os.remove(path)

    with ThreadPoolExecutor(MAX_UPLOADS_IN_FLIGHT) as executor:
        for index in range(num_chunks):
            batch = samples[index * chunk_size:(index + 1) * chunk_size]
            path = os.path.join(workdir, f"{split}_{index:05d}.tar")
            labels = []
            # Archive members are read in this process (zip/tar handles are not
            # shareable); only the CPU-heavy resizing goes to the pool.
            raw = [source.read(name) for name, _ in batch]
            if resize:
                raw = list(pool.map(partial(shrink, short_side=resize), raw, chunksize=16))
            with tarfile.open(path, "w") as tar:
                for position, ((name, label), data) in enumerate(zip(batch, raw)):
                    ext = ".jpg" if resize else os.path.splitext(name)[1].lower()
                    filename = f"{index * chunk_size + position:08d}{ext}"
                    _add_bytes(tar, filename, data)
                    labels.append(f"{filename} {label}\n")
                _add_bytes(tar, LABELS_FILE, "".join(labels).encode())

            # Bound the chunks waiting on disk while they upload.
            pending.append(executor.submit(upload, path, index))
            if len(pending) >= MAX_UPLOADS_IN_FLIGHT:
                pending.pop(0).result()
            if (index + 1) % 10 == 0 or index + 1 == num_chunks:
                print(f"  {split}: {index + 1}/{num_chunks} chunks", flush=True)
        for future in pending:
            future.result()
    return num_chunks


def _add_bytes(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = int(time.time())
    tar.addfile(info, io.BytesIO(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", default=os.environ.get("DATASET_SOURCE"), required=False)
    parser.add_argument("--dest", default=os.environ.get("DATASET_URI"))
    parser.add_argument("--name", default=None, help="Dataset name for the manifest")
    parser.add_argument("--workdir", default=os.path.expanduser("~"), help="Where the temporary work directory is created")
    parser.add_argument("--chunk-size", type=int, default=1000)
    parser.add_argument("--val-fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resize", type=int, default=None,
        help="Shrink every image so its shorter side is this many pixels (e.g. 144)",
    )
    parser.add_argument(
        "--image-size", type=int, default=None,
        help="Training resolution recommended in the manifest (default: 8/9 of --resize)",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild even if a manifest exists")
    args = parser.parse_args()
    if not args.source or not args.dest:
        parser.error("--source y --dest son obligatorios (o DATASET_SOURCE y DATASET_URI)")

    store = Store(args.dest)
    if store.exists(MANIFEST) and not args.force:
        print(f"El dataset ya está preparado en {store.uri} (usa --force para rehacerlo).")
        return

    os.makedirs(args.workdir, exist_ok=True)
    workdir = tempfile.mkdtemp(prefix="prepare_", dir=args.workdir)
    started = time.perf_counter()
    try:
        path, downloaded = obtain(args.source, workdir)
        source = open_source(path, workdir, downloaded)
        train, test, classes, class_names = index(source)

        rng = random.Random(args.seed)
        rng.shuffle(train)
        rng.shuffle(test)
        num_val = max(1, int(len(train) * args.val_fraction))
        val, train = train[:num_val], train[num_val:]
        if not test:
            # No labeled val/ in the source: carve the test set out of train as well.
            print("La fuente no trae val/ etiquetado: el test sale de train.")
            test, train = train[:num_val], train[num_val:]

        print(
            f"{len(classes)} clases | train {len(train)} | val {len(val)} | test {len(test)}",
            flush=True,
        )
        splits = {}
        pool = ProcessPoolExecutor() if args.resize else None
        try:
            for split, samples in zip(SPLITS, (train, val, test)):
                num_chunks = write_split(
                    source, store, split, samples, args.chunk_size, workdir, args.resize, pool
                )
                splits[split] = {"num_chunks": num_chunks, "num_images": len(samples)}
        finally:
            if pool:
                pool.shutdown()

        manifest = {
            "name": args.name or os.path.basename(urllib.parse.urlparse(args.source).path.rstrip("/")),
            "seed": args.seed,
            "chunk_size": args.chunk_size,
            "classes": classes,
            "class_names": {wnid: class_names[wnid] for wnid in classes if wnid in class_names},
            "splits": splits,
        }
        image_size = args.image_size or (args.resize * 8 // 9 if args.resize else None)
        if image_size:
            manifest["image_size"] = image_size
        if args.resize:
            manifest["stored_short_side"] = args.resize
        manifest_path = os.path.join(workdir, MANIFEST)
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)
        # The manifest goes last: its presence means the dataset is complete.
        store.upload(manifest_path, MANIFEST)
    finally:
        # Only the temporary directory is removed (downloaded archive and leftovers).
        shutil.rmtree(workdir, ignore_errors=True)

    print(f"Dataset listo en {store.uri} en {time.perf_counter() - started:.0f}s.")


if __name__ == "__main__":
    main()
