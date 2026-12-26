from pathlib import Path
from training import artifacts
from training.history import load_run_history
from training.steps.apply_resume import apply_resume
from training.steps.make_optimizer import make_optimizer
from training.steps.make_scheduler import make_scheduler


def prepare_optimizer(ctx):
    """建优化器；续训时先载入权重/优化器状态，再设定学习率，最后建调度器。"""
    ctx.optimizer = make_optimizer(ctx.model, ctx.training, ctx.ext)
    if ctx.resume.get("enabled"):
        ctx.start_epoch = apply_resume(ctx.model, ctx.optimizer, ctx.resume)
        lr = float(ctx.training.get("learning_rate", 0.001))
        for group in ctx.optimizer.param_groups:
            group["lr"] = lr
        ctx.resumed_from = {
            "run_dir": Path(ctx.resume["run_dir"]).name,
            "checkpoint": ctx.resume.get("checkpoint"),
            "start_epoch": ctx.start_epoch,
        }
        artifacts.append_log(ctx.run_dir, f"resumed from {ctx.resumed_from}")
        history = load_run_history(
            ctx.resume["run_dir"], max_epoch=ctx.start_epoch)
        ctx.prior_epochs = history["epochs"]
        ctx.prior_confusion = history["confusion"]
    ctx.scheduler = make_scheduler(ctx.optimizer, ctx.ext)
    if ctx.resume.get("enabled"):
        from training.steps.save_last_checkpoint import restore
        restore(ctx)