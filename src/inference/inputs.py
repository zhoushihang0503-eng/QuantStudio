"""推理输入：把外部文件读成模型输入布局（不依赖 torch / Qt）。

预处理按运行目录 data_meta.json 里的 normalization 标志复现训练时的处理
（divide_by_255 / flatten / add_channel_dim），并按单样本元素数校验形状。
支持：.npy、.npz（自动找 X 与可选标签 y）、.png/.jpg/.jpeg/.bmp（按模型选择灰度或 RGB，按需缩放）。
"""
import math
from pathlib import Path

import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
ARRAY_SUFFIXES = {".npy", ".npz"}
X_KEYS = ("x", "X", "data", "images", "inputs", "arr_0")
Y_KEYS = ("y", "Y", "labels", "label", "targets")


class InputError(Exception):
    """输入文件无法转成模型输入，消息可直接展示给用户。"""


def sample_size(x_shape):
    return int(np.prod(x_shape)) if x_shape else 0


def preprocess(X, normalization, x_shape):
    """原始数组（带批维）→ 与训练一致的预处理；返回 (X, notes)。"""
    flags = normalization or {}
    notes = []
    X = np.asarray(X, dtype=np.float32)
    if flags.get("divide_by_255"):
        X = X / 255.0
    if flags.get("flatten"):
        X = X.reshape(len(X), -1)
    if flags.get("add_channel_dim") and X.ndim == 3:
        X = X[:, None, :, :]
    expected = sample_size(x_shape)
    if expected and list(X.shape[1:]) != list(x_shape):
        raise InputError(
            f"单样本元素数 {int(np.prod(X.shape[1:]))} 与模型期望的 {expected} 不一致"
            f"（训练输入形状 {list(x_shape)}）")
    if "mean" in flags:
        X=(X-np.asarray(flags["mean"],dtype="float32")[:,None])/np.asarray(flags["std"],dtype="float32")[:,None]
    return np.ascontiguousarray(X), notes


def _as_batch(arr, x_shape, source):
    """判断数组是单个样本还是一批样本，返回带批维的数组。"""
    expected = sample_size(x_shape)
    arr = np.asarray(arr)
    if not expected:
        return arr if arr.ndim >= 2 else arr[None]
    if list(arr.shape[1:])==list(x_shape):return arr
    if arr.size == expected:
        return arr.reshape((1,) + arr.shape)
    if arr.ndim >= 2 and int(np.prod(arr.shape[1:])) == expected:
        return arr
    raise InputError(
        f"{source}：数组形状 {list(arr.shape)} 无法对应单样本 {list(x_shape)}"
        f"（需要单个样本，或第一维为样本数）")


def _load_array_file(path, x_shape, key=None):
    labels = None
    if path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as data:
            from training.data.archive import resolve_pairs,inspect_npz
            pairs=resolve_pairs(inspect_npz(path),key,predict=True)
            x_key,y_key=next(iter(pairs.values()))
            raw=data[x_key]
            if y_key is not None:
                labels = np.asarray(data[y_key]).reshape(-1)
    else:
        raw = np.load(path, allow_pickle=False)
    batch = _as_batch(raw, x_shape, path.name)
    if labels is not None and len(labels) != len(batch):
        labels = None
    return batch, labels


def _image_side(x_shape):
    if x_shape and len(x_shape) >= 2:
        return int(x_shape[-2]), int(x_shape[-1])
    size = sample_size(x_shape)
    side = math.isqrt(size) if size else 0
    if side and side * side == size:
        return side, side
    raise InputError("无法从模型输入形状推断图片尺寸，请改用 .npy / .npz 文件")


def _load_image(path, x_shape, invert, normalization=None):
    from PIL import Image
    height, width = _image_side((normalization or {}).get("image_shape") or x_shape)
    try:
        with Image.open(path) as img:
            layout = (normalization or {}).get("image_shape") or x_shape
            channels = layout[0] if len(layout) == 3 else 1
            if channels not in (1, 3):
                raise InputError("Only grayscale and RGB images are supported. Use NumPy for other layouts.")
            pixels = img.convert("RGB" if channels == 3 else "L").resize(
                (width, height), Image.BILINEAR)
            arr = np.asarray(pixels, dtype=np.float32)
            if channels == 3:
                arr = arr.transpose(2, 0, 1)
            elif len(layout) == 3:
                arr = arr[None]
    except InputError:
        raise
    except Exception as exc:
        raise InputError(f"{path.name}：图片读取失败（{exc}）") from exc
    if invert:
        arr = 255.0 - arr
    return arr[None]


def load_inputs(paths, normalization, x_shape, invert=False, keys=None):
    """读取若干文件，返回 {"X", "labels", "names", "notes"}；X 已是模型输入布局。"""
    chunks, names, notes, label_parts = [], [], [], []
    for item in paths:
        path = Path(item)
        suffix = path.suffix.lower()
        if suffix in ARRAY_SUFFIXES:
            batch, labels = _load_array_file(path, x_shape,(keys or {}).get(str(path)))
        elif suffix in IMAGE_SUFFIXES:
            batch, labels = _load_image(path, x_shape, invert, normalization), None
        else:
            raise InputError(f"{path.name}：不支持的文件类型 {suffix or '(无扩展名)'}")
        batch, file_notes = preprocess(batch, normalization, x_shape)
        notes.extend(f"{path.name}：{n}" for n in file_notes)
        chunks.append(batch)
        label_parts.append(labels)
        names.extend([path.name] if len(batch) == 1
                     else [f"{path.name}#{i}" for i in range(len(batch))])
    if not chunks:
        raise InputError("没有选择任何输入文件")
    try:
        X = np.concatenate(chunks, axis=0)
    except ValueError as exc:
        raise InputError(f"各文件的样本形状不一致，无法合并：{exc}") from exc
    labels = (np.concatenate(label_parts)
              if all(part is not None for part in label_parts) else None)
    return {"X": X, "labels": labels, "names": names, "notes": notes}