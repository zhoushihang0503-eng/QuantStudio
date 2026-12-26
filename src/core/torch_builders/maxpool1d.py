import torch.nn as nn


def build_maxpool1d(module, input_shape):
    params = module.params

    stride = params.get("stride")

    if stride is None:
        stride = params.get("kernel_size", 2)

    return nn.MaxPool1d(
        kernel_size=params.get("kernel_size", 2),
        stride=stride,
        padding=params.get("padding", 0),
        dilation=params.get("dilation", 1),
        return_indices=params.get(
            "return_indices",
            False,
        ),
        ceil_mode=params.get("ceil_mode", False),
    )