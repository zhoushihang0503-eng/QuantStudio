import torch.nn as nn


def build_sigmoid(module, input_shape):
    return nn.Sigmoid()