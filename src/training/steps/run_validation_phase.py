from training.evaluation import confusion_matrix
from training.steps.regression_extra import regression_extra
from training.steps.run_epoch import run_epoch


def run_validation_phase(ctx, record):
    """验证一轮，把 val_* 写进 record；返回 (验证混淆矩阵, 用于选最佳的监控损失)。"""
    if ctx.val_loader is None:
        return None, record["train_loss"]
    val_metrics, y_true, y_pred = run_epoch(
        ctx.model, ctx.loss_fn, None, ctx.val_loader, train=False,
        collect=True, cancel_check=ctx.cancel_check)
    record.update({f"val_{k}": v for k, v in val_metrics.items()})
    val_confusion = None
    if ctx.is_cls:
        val_confusion = confusion_matrix(
            y_true, y_pred, ctx.num_classes).tolist()
    else:
        record.update({
            f"val_{k}": v
            for k, v in regression_extra(y_true, y_pred).items()
            if f"val_{k}" not in record})
    return val_confusion, val_metrics["loss"]