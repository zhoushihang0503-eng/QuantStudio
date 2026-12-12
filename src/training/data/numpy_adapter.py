"""NumPy 数据适配器：.npy 双文件（X 与 y 分开）或单文件 .npz。

声明参数（来自样本输入页 collect_data_source_params）：
    x_paths: [str]      X 文件，多个 .npy 沿样本维拼接
    y_paths: [str]|None y 文件；.npz 单文件时为 None，从 x_key/y_key 读取
    x_key / y_key: str  仅 .npz 时使用；留空按常见名自动匹配
    normalize: bool     X 除以 255（uint8 图像类数据）
    add_channel_dim: bool 单样本缺通道维时补成 (1,H,W)（供 Conv2d）
    label_transform: "none" | "binary_any"
                        binary_any：多热标签 (N,k) 中任一 >=1 记为 1（光纤例子）
"""
from pathlib import Path

import numpy as np

_NPZ_X_KEYS = ("x", "X", "data", "images", "inputs")
_NPZ_Y_KEYS = ("y", "Y", "labels", "targets")


def load_numpy(params):
    x_paths = [Path(p) for p in params.get("x_paths") or []]
    if not x_paths:
        raise ValueError("未选择 NumPy 数据文件")
    for p in x_paths:
        if not p.exists():
            raise FileNotFoundError(f"数据文件不存在：{p}")

    y_paths = params.get("y_paths")
    if y_paths:
        X = _stack([np.load(p) for p in x_paths], "X")
        y = _stack([np.load(Path(p)) for p in y_paths], "y")
    elif str(x_paths[0]).lower().endswith(".npz"):
        if len(x_paths) > 1:
            raise ValueError("多选拼接暂只支持 .npy，不支持多个 .npz")
        X, y = _load_npz(x_paths[0], params.get("x_key"), params.get("y_key"))
    else:
        raise ValueError("NumPy 数据源必须提供 y 文件，或使用含 X 和 y 的 .npz")

    if len(X) != len(y):
        raise ValueError(f"X 与 y 样本数不一致：{len(X)} vs {len(y)}")

    notes = []
    normalize = bool(params.get("normalize", False))
    if normalize:
        X = X.astype(np.float32) / 255.0
        notes.append("X 已除以 255")

    if bool(params.get("add_channel_dim", False)) and X.ndim == 3:
        X = X[:, np.newaxis, :, :]
        notes.append("已补通道维 (N,1,H,W)")

    label_transform = params.get("label_transform", "none")
    if label_transform == "binary_any":
        y = np.any(np.asarray(y) >= 1, axis=-1).astype(np.int64)
        notes.append("多热标签已转换为二分类")
    else:
        y = np.asarray(y)
        if y.ndim > 1 and y.shape[-1] == 1:
            y = y.squeeze(-1)

    meta = _make_meta(X, y, params, notes)
    return X, y, meta


def _stack(arrays, what):
    shapes = {a.shape[1:] for a in arrays}
    if len(shapes) > 1:
        raise ValueError(f"{what} 多文件的单样本形状不一致：{shapes}")
    return np.concatenate(arrays, axis=0)


def _load_npz(path, x_key, y_key):
    with np.load(path) as data:
        keys = set(data.files)
        x_key = x_key or next((k for k in _NPZ_X_KEYS if k in keys), None)
        y_key = y_key or next((k for k in _NPZ_Y_KEYS if k in keys), None)
        if x_key is None or y_key is None or x_key not in keys or y_key not in keys:
            raise ValueError(
                f".npz 中无法确定 X/y 键名（现有键：{sorted(keys)}）；"
                "请在样本输入页填写键名"
            )
        return data[x_key], data[y_key]


def _make_meta(X, y, params, notes):
    from training.data.base import DatasetMeta

    labels = np.asarray(y) if np.asarray(y).ndim == 1 else np.argmax(np.asarray(y), axis=-1)
    classes = np.unique(labels)
    return DatasetMeta(
        source="numpy",
        x_shape=list(X.shape[1:]),
        dtype=str(X.dtype),
        num_classes=int(len(classes)) if classes.size else 0,
        class_names=[str(c) for c in classes],
        normalization={
            "divide_by_255": bool(params.get("normalize", False)),
            "add_channel_dim": bool(params.get("add_channel_dim", False)),
            "label_transform": params.get("label_transform", "none"),
        },
        notes=notes,
    )
