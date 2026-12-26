from training.steps.constants import MAX_CLASSES_PER_EPOCH


def configure_loop(ctx):
    """确定总轮数、早停设置，以及是否逐轮保存混淆矩阵。"""
    ctx.epochs = ctx.training.get("epochs", 10)
    if ctx.resume.get("enabled"):
        ctx.epochs = ctx.start_epoch + int(ctx.resume.get("extra_epochs", 1))
    ctx.patience = ctx.ext.get("early_stopping_patience")
    ctx.restore_best = ctx.ext.get("early_stopping_restore_best", True)
    if ctx.val_loader is None:
        ctx.patience=None
        ctx.restore_best=False
    ctx.keep_per_epoch = ctx.is_cls and ctx.num_classes <= MAX_CLASSES_PER_EPOCH
    ctx.completed = ctx.start_epoch