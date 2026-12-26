import numpy as np
import torch

from core.loss_wrappers import PROBABILITIES


def mean_probability_matrix(model, loader, num_classes):
    """测试集上按真实类别平均的预测概率（行=真实类别，列=预测类别）。"""
    try:
        model.eval()
        outputs_are_probs = getattr(model, "output_kind", None) == PROBABILITIES
        sums = np.zeros((num_classes, num_classes), dtype=np.float64)
        counts = np.zeros(num_classes, dtype=np.float64)
        with torch.no_grad():
            for X_batch, y_batch in loader:
                output = model(X_batch)
                probs = output if outputs_are_probs else torch.softmax(output, dim=-1)
                probs = probs.cpu().numpy()
                labels = y_batch.cpu().numpy()
                np.add.at(sums, labels, probs)
                np.add.at(counts, labels, 1.0)
        mean = np.divide(
            sums, counts[:, None], out=np.zeros_like(sums),
            where=counts[:, None] > 0)
        return mean.tolist()
    except Exception:
        return None