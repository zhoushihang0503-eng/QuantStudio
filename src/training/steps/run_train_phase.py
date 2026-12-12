from training.steps.run_epoch import run_epoch


def run_train_phase(ctx, epoch):
    """训练一轮，返回本轮记录 {epoch, lr, train_*}。"""
    lr_now = ctx.optimizer.param_groups[0]["lr"]
    train_metrics, _, _ = run_epoch(
        ctx.model, ctx.loss_fn, ctx.optimizer, ctx.train_loader, train=True,
        batch_cb=ctx.batch_cb, epoch=epoch, cancel_check=ctx.cancel_check)
    record = {"epoch": epoch, "lr": lr_now}
    record.update({f"train_{k}": v for k, v in train_metrics.items()})
    return record