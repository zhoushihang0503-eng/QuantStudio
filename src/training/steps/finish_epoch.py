from training import artifacts
from training.steps.save_last_checkpoint import save_last_checkpoint
from training.steps.update_metrics_json import update_metrics_json


def finish_epoch(ctx, epoch, record, val_confusion):
    """一轮完整结束：记录、回调、日志、调度器、检查点；返回是否触发早停。"""
    from time import perf_counter
    start=perf_counter()
    ctx.epoch_records.append(record)
    if ctx.keep_per_epoch and val_confusion is not None:
        ctx.confusion_per_epoch.append(
            {"epoch": epoch, "matrix": val_confusion})

    if ctx.progress_cb:
        payload = dict(record)
        if val_confusion is not None and ctx.keep_per_epoch:
            payload["val_confusion"] = val_confusion
            payload["class_names"] = ctx.class_names
        ctx.progress_cb(epoch, payload)
    artifacts.append_log(ctx.run_dir, f"epoch {epoch}: {record}")

    if ctx.scheduler is not None:
        ctx.scheduler.step()

    # 本轮完整结束：权重快照 + 续训检查点（每轮覆盖写，中止时保留最后一轮）
    ctx.last_state = {
        k: v.detach().clone() for k, v in ctx.model.state_dict().items()}
    save_last_checkpoint(ctx,epoch)
    record["save_and_report_ms"]=(perf_counter()-start)*1000
    ctx.completed = epoch
    update_metrics_json(ctx.run_dir, ctx.prior_epochs + ctx.epoch_records)

    from training.artifacts import _save_json
    _save_json(ctx.run_dir,"commit.json",dict(epoch=epoch,run_id=ctx.run_dir.name,checkpoint="model_last.pt",metrics="metrics.json"))
    if ctx.patience is not None and ctx.epochs_since_best >= ctx.patience:
        artifacts.append_log(
            ctx.run_dir,
            f"early stopping at epoch {epoch} (best {ctx.best_epoch})")
        return True
    return False