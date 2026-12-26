import torch.nn as nn

def build_l1loss(module):
    return nn.L1Loss(
        reduction=module.params.get(
            "reduction",
            "mean",
        )
    )