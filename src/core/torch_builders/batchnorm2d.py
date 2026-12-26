import torch.nn as nn


def build_batchnorm2d(module, input_shape):
    if input_shape is None or input_shape.channels is None:
        raise ValueError("BatchNorm2d 缺少输入通道数")

    params = module.params

    num_features = params.get("num_features", "auto")

    if num_features == "auto":
        num_features = input_shape.channels
    elif num_features != input_shape.channels:
        raise ValueError(
            "num_features 与上一模块输出通道数不一致："
            f"{num_features} ≠ {input_shape.channels}"
        )

    return nn.BatchNorm2d(
        num_features=num_features,
        eps=params.get("eps", 1e-5),
        momentum=params.get("momentum", 0.1),
        affine=params.get("affine", True),
        track_running_stats=params.get(
            "track_running_stats",
            True,
        ),
    )