import torch.nn as nn

def build_mseloss(module):
    return nn.MSELoss(
        reduction=module.params.get(
            "reduction",
            "mean",
        )
    )