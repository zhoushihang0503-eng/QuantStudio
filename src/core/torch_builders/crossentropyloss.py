import torch.nn as nn

def build_crossentropyloss(module):
    return nn.CrossEntropyLoss(
        # num_classes=module.params["num_classes"],
        reduction=module.params.get(
            "reduction",
            "mean",
        ),
        label_smoothing=module.params.get(
            "label_smoothing",
            0.0,
        ),
        ignore_index=module.params.get(
            "ignore_index",
            -100,
        ),
    )