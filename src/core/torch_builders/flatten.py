import torch.nn as nn


def build_flatten(module, input_shape):
    return nn.Flatten()