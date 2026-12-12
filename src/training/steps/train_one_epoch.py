from training.steps.errors import TrainingCancelled
from training.steps.finish_epoch import finish_epoch
from training.steps.run_train_phase import run_train_phase
from training.steps.run_validation_phase import run_validation_phase
from training.steps.track_best import track_best


def train_one_epoch(ctx, epoch):
    """完整训练一轮；返回 True 表示触发早停。"""
    if ctx.cancel_check and ctx.cancel_check():
        raise TrainingCancelled()
    record = run_train_phase(ctx, epoch)
    val_confusion, monitor = run_validation_phase(ctx, record)
    track_best(ctx, epoch, monitor, val_confusion)
    return finish_epoch(ctx, epoch, record, val_confusion)