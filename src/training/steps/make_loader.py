import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def make_loader(X, y, loss_fn, batch_size, shuffle):
    X_t = torch.as_tensor(np.ascontiguousarray(X), dtype=torch.float32)
    if isinstance(loss_fn, torch.nn.CrossEntropyLoss):
        y_t = torch.as_tensor(np.asarray(y).reshape(len(y)), dtype=torch.long)
    else:
        y_t = torch.as_tensor(np.asarray(y), dtype=torch.float32)
    return DataLoader(
        TensorDataset(X_t, y_t), batch_size=int(batch_size), shuffle=shuffle)