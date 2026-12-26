import torch.nn as nn


from core.torch_builders.common import (
    get_extra_params,
    require_param,
)



def build_conv1d(module, input_shape):
    if input_shape is None or input_shape.channels is None:
        raise ValueError(
            "Conv1d requires a known input channel count"
        )

    params = module.params

    in_channels = params.get("in_channels", "auto")

    if in_channels == "auto":
        in_channels = input_shape.channels
    elif in_channels != input_shape.channels:
        raise ValueError(
            "in_channels does not match the "
            "previous module's output channel "
            f"count: {in_channels} != "
            f"{input_shape.channels}"
        )

    extras = {
        "dilation": 1,
        "groups": 1,
        "bias": True,
        "padding_mode": "zeros",
    }
    extras.update(get_extra_params(module))

    return nn.Conv1d(
        in_channels=in_channels,
        out_channels=require_param(
            module, "out_channels", "Conv1d"
        ),
        kernel_size=require_param(
            module, "kernel_size", "Conv1d"
        ),
        stride=require_param(
            module, "stride", "Conv1d"
        ),
        padding=require_param(
            module, "padding", "Conv1d"
        ),
        dilation=extras["dilation"],
        groups=extras["groups"],
        bias=extras["bias"],
        padding_mode=extras["padding_mode"],
    )