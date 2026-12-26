from training import artifacts
from training.steps.errors import TrainingCancelled
from training.steps.train_one_epoch import train_one_epoch


def run_epochs(ctx):
    """轮次循环；用户中止时回到上一轮完整训练结束时的权重。"""
    try:
        for epoch in range(ctx.start_epoch + 1, ctx.epochs + 1):
            if train_one_epoch(ctx, epoch):
                break
    except TrainingCancelled:
        if ctx.completed == ctx.start_epoch:
            artifacts.append_log(
                ctx.run_dir, "aborted before first epoch finished")
            raise
        ctx.aborted = True
        ctx.model.load_state_dict(ctx.last_state)
        artifacts.append_log(
            ctx.run_dir,
            f"aborted by user; keep results after epoch {ctx.completed}")