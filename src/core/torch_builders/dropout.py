import torch.nn as nn


def build_dropout(module, input_shape):
    return nn.Dropout(
        p=module.params.get("p", 0.5),
        inplace=module.params.get("inplace", False),
    )