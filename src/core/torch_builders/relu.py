import torch.nn as nn


def build_relu(module, input_shape):
    return nn.ReLU(
        inplace=module.params.get("inplace", False)
    )