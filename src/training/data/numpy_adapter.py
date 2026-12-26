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
        if len(x_paths)!=len(y_paths):raise ValueError("Select one target file per input file")
        for a,b in zip(x_paths,y_paths):
            if len(np.load(a,mmap_mode="r"))!=len(np.load(b,mmap_mode="r")):raise ValueError("Shard length mismatch")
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

    return transform(X,y,params)

def transform(X,y,params):
    notes = []
    normalize = params.get("normalize") in (True, "divide_255")
    if normalize:
        X = X.astype(np.float32) / 255.0
        notes.append("X 已除以 255")

    if bool(params.get("add_channel_dim", params.get("auto_channel", False))) and X.ndim == 3:
        X = X[:, np.newaxis, :, :]
        notes.append("已补通道维 (N,1,H,W)")

    label_transform = params.get("label_transform", "none")
    if label_transform == "argmax":
        if y.ndim != 2 or not np.isin(y, [0,1]).all() or not (y.sum(1)==1).all():
            raise ValueError("argmax requires one-hot rows")
        y = y.argmax(1)
    elif label_transform in ("binary_any","multihot_to_binary"):
        y = np.any(np.asarray(y) >= 1, axis=-1).astype(np.int64)
        notes.append("多热标签已转换为二分类")
    else:
        y = np.asarray(y)
        if params.get('task')=='forecasting':
            if y.ndim==1:
                y=y[:,None,None]
            elif y.ndim==2:
                y=y[...,None]
            elif y.ndim==4 and y.shape[-1]==1:
                y=y.squeeze(-1)  # legacy compensating axis
        elif y.ndim > 1 and y.shape[-1] == 1:
            y = y.squeeze(-1)

    meta = _make_meta(X, y, params, notes)
    return X, y, meta


def _stack(arrays, what):
    shapes = {a.shape[1:] for a in arrays}
    if len(shapes) > 1:
        raise ValueError(f"{what} 多文件的单样本形状不一致：{shapes}")
    return np.concatenate(arrays, axis=0)


def _load_npz(path, x_key, y_key):
    from training.data.archive import inspect_npz,resolve_pairs
    pairs=resolve_pairs(inspect_npz(path),x_key,y_key)
    with np.load(path,allow_pickle=False) as data:
        a,b=pairs.get("",pairs.get("train"))
        return data[a],data[b]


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
            "divide_by_255": params.get("normalize") in (True, "divide_255"),
            "add_channel_dim": bool(params.get("add_channel_dim", params.get("auto_channel", False))),
            "label_transform": params.get("label_transform", "none"),
        },
        notes=notes,
    )
