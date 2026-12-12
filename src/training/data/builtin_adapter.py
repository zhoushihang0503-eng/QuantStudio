"""内置数据集适配器（第一版：MNIST，torchvision 载入）。

声明参数：
    dataset: "MNIST"
    input_format: "image" | "feature_vector"   与画布 Input 层一致
    max_samples: int   0 表示全部；先取前 N 张再划分（与课程例子一致）

缓存目录由 core.paths.get_dataset_cache_root() 决定：
首次联网下载，之后离线读取。
"""
import numpy as np


def load_builtin(params):
    dataset = (params.get("dataset") or "").upper()
    if dataset != "MNIST":
        raise ValueError(f"暂不支持的内置数据集：{dataset}")

    from torchvision.datasets import MNIST

    from core.paths import get_dataset_cache_root

    root = get_dataset_cache_root()
    train_set = MNIST(root=str(root), train=True, download=True)
    test_set = MNIST(root=str(root), train=False, download=True)

    X = np.concatenate([train_set.data.numpy(), test_set.data.numpy()], axis=0)
    y = np.concatenate([train_set.targets.numpy(), test_set.targets.numpy()], axis=0)

    notes = ["来源 torchvision MNIST，已合并 train+test 后统一划分"]
    input_format = params.get("input_format", "feature_vector")
    if input_format == "feature_vector":
        X = X.reshape(len(X), -1)
        notes.append("已展平为 (N,784)")
    X = X.astype(np.float32) / 255.0
    notes.append("X 已除以 255")
    if input_format == "image":
        X = X[:, np.newaxis, :, :]
        notes.append("已补通道维 (N,1,28,28)")

    meta = _make_meta(X, y, params, notes)
    return X, y, meta


def _make_meta(X, y, params, notes):
    from training.data.base import DatasetMeta

    classes = np.unique(y)
    return DatasetMeta(
        source="builtin:MNIST",
        x_shape=list(X.shape[1:]),
        dtype=str(X.dtype),
        num_classes=int(len(classes)),
        class_names=[str(c) for c in classes],
        normalization={
            "divide_by_255": True,
            "flatten": params.get("input_format") == "feature_vector",
            "add_channel_dim": params.get("input_format") == "image",
        },
        notes=notes,
    )
