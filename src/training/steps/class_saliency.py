import numpy as np
import torch

from training.steps.find_softmax_tracker import find_softmax_tracker


def class_saliency(model, loader, num_classes, max_per_class=200,
                   max_values=2_000_000):
    """每个类别：该类别 logit 对输入的梯度，对真实类别为该类的测试样本取平均（带符号）。

    返回形状 (num_classes, *单样本形状) 的嵌套列表；输入太大或出错返回 None。
    单层线性模型时它恰好等于该类别的权重行；多层/卷积模型则是"该类别最敏感的输入像素"。
    模型输出为概率时，改用 SoftmaxTracker 记下的 softmax 之前的 logits。
    """
    try:
        model.eval()
        tracker = find_softmax_tracker(model)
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
                mask = y_batch == cls
                if not bool(mask.any()):
                    continue
                xs = X_batch[mask][:room].clone().requires_grad_(True)
                output = model(xs)
                logits = tracker.last_logits if tracker is not None else output
                grad = torch.autograd.grad(logits[:, cls].sum(), xs)[0]
                sums[cls] += grad.detach().cpu().numpy().sum(axis=0)
                counts[cls] += xs.shape[0]
            if counts.min() >= max_per_class:
                break
        if sums is None:
            return None
        denom = np.maximum(counts, 1.0).reshape((-1,) + (1,) * (sums.ndim - 1))
        return np.round(sums / denom, 5).tolist()
    except Exception:
        return None