"""Dataset metadata and offline CIFAR-10 support. Samples stay in NCHW order."""
import hashlib
from pathlib import Path
import tarfile
import numpy as np

DATASETS = {
    # CHW, official training size, class count
    "MNIST": ((1, 28, 28), 60000, 10),
    "Fashion-MNIST": ((1, 28, 28), 60000, 10),
    "CIFAR-10": ((3, 32, 32), 50000, 10),
    "CIFAR-100": ((3, 32, 32), 50000, 100),
}
CIFAR_NAMES = "airplane automobile bird cat deer dog frog horse ship truck".split()
# Hash of the official train/test arrays including their dtype, order and shape.
CIFAR_ARRAYS = "f1151c5d519027fbb30880810b459fa5126605ba28f1cb49841a49413b0473d7"
ARCHIVE = "cifar-10-binary.tar.gz"
ARCHIVE_SHA256 = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"


def resolved_names(names, fingerprint):
    """Recognize previous CIFAR-10 runs by array content, never by file name."""
    if fingerprint == CIFAR_ARRAYS and (not names or names == list(map(str, range(10)))):
        return CIFAR_NAMES.copy()
    return names


def check_archive(path):
    with open(path, "rb") as f:
        checksum = hashlib.sha256()
        for block in iter(lambda: f.read(1024 * 1024), b""):
            checksum.update(block)
        digest = checksum.hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError("Invalid CIFAR-10 binary archive")


def cache_archive(path):
    from core.paths import get_dataset_cache_root
    import shutil
    import tempfile
    dest = get_dataset_cache_root() / ARCHIVE
    if Path(path).resolve() == dest.resolve():
        check_archive(path)
        return
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        shutil.copyfile(path, pending)
        check_archive(pending)
        pending.replace(dest)
    finally:
        pending.unlink(missing_ok=True)


def cifar10(path):
    check_archive(path)
    parts = {}
    with tarfile.open(path, 'r|gz') as archive:
        for member in archive:
            if member.name.endswith('.bin'):
                record = archive.extractfile(member).read()
                parts[Path(member.name).name] = np.frombuffer(record, np.uint8).reshape(10000, 3073)
    train = np.concatenate([parts[f'data_batch_{i}.bin'] for i in range(1, 6)])
    return {k: (v[:, 1:].reshape(-1, 3, 32, 32), v[:, 0])
            for k, v in [('train', train), ('test', parts['test_batch.bin'])]}


def builtin_splits(name):
    from core.paths import get_dataset_cache_root
    root = get_dataset_cache_root()
    if name == 'CIFAR-10' and (root / ARCHIVE).is_file():
        return cifar10(root / ARCHIVE), CIFAR_NAMES
    from torchvision import datasets
    cls = {'MNIST': datasets.MNIST, 'Fashion-MNIST': datasets.FashionMNIST,
           'CIFAR-10': datasets.CIFAR10, 'CIFAR-100': datasets.CIFAR100}[name]
    raw = {}
    for fold in ('train', 'test'):
        ds = cls(str(root), train=fold == 'train', download=True)
        images = np.asarray(ds.data)
        if images.ndim == 4:
            images = images.transpose(0, 3, 1, 2)
        raw[fold] = (images, np.asarray(ds.targets, dtype=np.uint8 if images.ndim == 4 else None))
    return raw, None if name == 'MNIST' else list(ds.classes)
