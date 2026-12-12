import time

import numpy as np
import torch

from training.steps.constants import BATCH_EMIT_INTERVAL
from training.steps.errors import TrainingCancelled


def run_epoch(model, loss_fn, optimizer, loader, train, collect=False,
              batch_cb=None, epoch=None, cancel_check=None):
    """返回 (指标字典, y_true, y_pred)；collect=False 时后两项为 None。

    每个 batch 前检查 cancel_check（True 则抛 TrainingCancelled，实现立即中止）。
    训练时若给了 batch_cb，则按时间节流回调批内进度：
    {epoch, batch, n_batches, loss, grad_norm, lr}（节流间隔内多个 batch 取平均）。
    """
    model.train() if train else model.eval()
    is_cls = isinstance(loss_fn, torch.nn.CrossEntropyLoss)
    total, loss_sum, correct = 0, 0.0, 0
    trues, preds = [], []
    n_batches = len(loader)
    acc_loss = acc_grad = 0.0
    acc_n = 0
    last_emit = time.monotonic()
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for batch_idx, (X_batch, y_batch) in enumerate(loader, start=1):
            if cancel_check and cancel_check():
                raise TrainingCancelled()
            output = model(X_batch)
            loss = loss_fn(output, y_batch)
            loss_value = loss.item()
            grad_norm = None
            if train:
                optimizer.zero_grad()
                loss.backward()
                if batch_cb:
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float("inf")))
                optimizer.step()
            bs = len(y_batch)
            total += bs
            loss_sum += loss_value * bs
            if is_cls:
                pred = output.argmax(dim=-1)
                correct += (pred == y_batch).sum().item()
                if collect:
                    preds.append(pred.detach().cpu().numpy())
                    trues.append(y_batch.detach().cpu().numpy())
            elif collect:
                preds.append(output.detach().cpu().numpy().reshape(-1))
                trues.append(y_batch.detach().cpu().numpy().reshape(-1))
            if train and batch_cb:
                acc_loss += loss_value
                acc_grad += grad_norm
                acc_n += 1
                now = time.monotonic()
                if now - last_emit >= BATCH_EMIT_INTERVAL or batch_idx == n_batches:
                    batch_cb({
                        "epoch": epoch,
                        "batch": batch_idx,
                        "n_batches": n_batches,
                        "loss": acc_loss / acc_n,
                        "grad_norm": acc_grad / acc_n,
                        "lr": optimizer.param_groups[0]["lr"],
                    })
                    acc_loss = acc_grad = 0.0
                    acc_n = 0
                    last_emit = now
    result = {"loss": loss_sum / max(total, 1)}
    if is_cls:
        result["acc"] = correct / max(total, 1)
    y_true = np.concatenate(trues) if trues else None
    y_pred = np.concatenate(preds) if preds else None
    return result, y_true, y_pred