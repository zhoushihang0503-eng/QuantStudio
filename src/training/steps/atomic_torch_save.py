import os
from pathlib import Path

import torch


def atomic_torch_save(obj, path):
    """先写临时文件并 fsync，再原子替换目标文件；中途断电时旧文件保持完好。"""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as handle:
        torch.save(obj, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)