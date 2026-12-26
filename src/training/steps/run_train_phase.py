from training.steps.run_epoch import run_epoch


def run_train_phase(ctx, epoch):
    """训练一轮，返回本轮记录 {epoch, lr, train_*}。"""
    lr_now = ctx.optimizer.param_groups[0]["lr"]
    from training.performance import Profile
    profile=Profile()
    train_metrics, _, _ = run_epoch(
        ctx.model, ctx.loss_fn, ctx.optimizer, ctx.train_loader, train=True,
        profile=profile, grad_interval=ctx.plan.get("grad_interval",1), batch_cb=ctx.batch_cb, epoch=epoch, cancel_check=ctx.cancel_check)
    record = {"epoch": epoch, "lr": lr_now}
    record.update({f"train_{k}": v for k, v in train_metrics.items()})
    record.update(profile.summary(ctx.optimizer,len(ctx.train_loader.dataset)))
    old=ctx.prior_epochs + ctx.epoch_records
    record["global_step"]=sum(i.get("batches",len(ctx.train_loader)) for i in old)+record["batches"]
    record["samples_seen"]=sum(i.get("samples",record["samples"]) for i in old)+record["samples"]
    return record