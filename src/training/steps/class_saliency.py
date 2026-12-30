import logging
import numpy as np
import torch

from core.loss_wrappers import LOGITS, PROBABILITIES, class_logits


@torch.enable_grad()
def class_saliency(model, loader, num_classes, max_per_class=200,
                   max_values=2_000_000, *, task="multiclass", explicit=False, info=None):
    """每个类别：该类别 logit 对输入的梯度，对真实类别为该类的测试样本取平均（带符号）。

    返回形状 (num_classes, *单样本形状) 的嵌套列表；输入太大或出错返回 None。
    单层线性模型时它恰好等于该类别的权重行；多层/卷积模型则是"该类别最敏感的输入像素"。
    与交叉熵共用同一次前向的 Softmax 前 logits。
    """
    was_training = model.training
    try:
        model.eval()
        kind = PROBABILITIES if explicit else getattr(model, "output_kind", LOGITS)
        dense = task in ("segmentation", "sequence_labeling")
        sums = None
        counts = np.zeros(num_classes, dtype=np.float64)
        for X_batch, y_batch in loader:
            if sums is None:
                size = int(np.prod(X_batch.shape[1:]))
                if size * num_classes > max_values:
                    return None
                sums = np.zeros(
                    (num_classes,) + tuple(X_batch.shape[1:]), dtype=np.float64)
            for cls in range(num_classes):
                room = int(max_per_class - counts[cls])
                if room <= 0:
                    continue
                if task == "multilabel":
                    mask = y_batch[:, cls] == 1
                elif dense:
                    mask = (y_batch == cls).flatten(1).any(1)
                else:
                    mask = y_batch.reshape(-1) == cls
                if not bool(mask.any()):
                    continue
                xs = X_batch[mask][:room].clone().requires_grad_(True)
                output = model(xs)
                logits = class_logits(output, kind)
                if task == "binary":
                    # Opposite log odds for the two classes of a one-logit head.
                    scores = logits.reshape(-1) * (1 if cls else -1)
                elif dense:
                    # Equal weight per sample, regardless of region size.
                    region = (y_batch[mask][:room] == cls).flatten(1)
                    scores = (logits[:, cls].flatten(1) * region).sum(1) / region.sum(1)
                else:
                    scores = logits[:, cls]
                grad = torch.autograd.grad(scores.sum(), xs)[0]
                sums[cls] += grad.detach().cpu().numpy().sum(axis=0)
                counts[cls] += xs.shape[0]
            if counts.min() >= max_per_class:
                break
        if sums is None or not np.isfinite(sums).all():
            return None
        if info is not None:
            info["saliency_counts"] = counts.astype(int).tolist()
        denom = np.maximum(counts, 1.0).reshape((-1,) + (1,) * (sums.ndim - 1))
        return np.round(sums / denom, 5).tolist()
    except Exception as exc:
        logging.getLogger(__name__).warning("Class saliency unavailable (%s)", type(exc).__name__)
        return None
    finally:
        model.train(was_training)
