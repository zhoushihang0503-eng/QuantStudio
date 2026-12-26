import torch.nn as nn

from core.torch_builders.common import require_param


def build_adaptiveavgpool2d(module, input_shape):
    return nn.AdaptiveAvgPool2d(
        output_size=require_param(
            module,
            "output_size",
            "AdaptiveAvgPool2d",
        )
    )