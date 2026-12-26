import numpy as np


def resolve_num_classes(bundle):
    n = getattr(bundle.meta, "num_classes", None)
    if n:
        return int(n)
    top = 0
    for name in ("train_y", "val_y", "test_y"):
        y = getattr(bundle, name, None)
        if y is not None and len(y):
            top = max(top, int(np.max(y)))
    return top + 1