from training.steps.errors import TrainingCancelled
from training.steps.finish_epoch import finish_epoch
from training.steps.run_train_phase import run_train_phase
from training.steps.run_validation_phase import run_validation_phase
from training.steps.track_best import track_best


def train_one_epoch(ctx, epoch):
    """完整训练一轮；返回 True 表示触发早停。"""
    if ctx.cancel_check and ctx.cancel_check():
        raise TrainingCancelled()
    from time import perf_counter
    started=perf_counter()
    record = run_train_phase(ctx, epoch)
    validating=perf_counter()
    val_confusion, monitor = run_validation_phase(ctx, record)
    record["validation_s"]=perf_counter()-validating
    record["elapsed_s"]=sum(i.get("epoch_s",0) for i in ctx.prior_epochs+ctx.epoch_records)+perf_counter()-started
    record["epoch_s"]=perf_counter()-started
    track_best(ctx, epoch, monitor, val_confusion)
    return finish_epoch(ctx, epoch, record, val_confusion)