import torch.nn as nn


from core.torch_builders.common import require_param



def build_linear(module, input_shape):
    if input_shape is None or input_shape.channels is None:
        raise ValueError(
            "Linear requires a known input feature count"
        )

    params = module.params

    in_features = params.get("in_features", "auto")

    if in_features == "auto":
        in_features = input_shape.channels
    elif in_features != input_shape.channels:
        raise ValueError(
            "in_features does not match the "
            "previous module's output feature "
            f"count: {in_features} != "
            f"{input_shape.channels}"
        )

    return nn.Linear(
        in_features=in_features,
        out_features=require_param(
            module, "out_features", "Linear"
        ),
        bias=params.get("bias", True),
    )