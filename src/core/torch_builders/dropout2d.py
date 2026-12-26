import torch.nn as nn


def build_dropout2d(module, input_shape):
    return nn.Dropout2d(
        p=module.params.get("p", 0.5),
        inplace=module.params.get("inplace", False),
    )