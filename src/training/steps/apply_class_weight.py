import torch


def apply_class_weight(loss_fn, class_weight, bundle):
    """class_weight 仅对 CrossEntropyLoss 生效。"""
    if not class_weight or not isinstance(loss_fn, torch.nn.CrossEntropyLoss):
        return
    num_classes = bundle.meta.num_classes or (max(class_weight) + 1)
    weights = torch.ones(num_classes, dtype=torch.float32)
    for cls, w in class_weight.items():
        if 0 <= cls < num_classes:
            weights[cls] = float(w)
    loss_fn.weight = weights