from training import artifacts


def restore_best_weights(ctx):
    """训练结束后恢复最佳权重（仅当开启恢复，且最佳轮不是最后一轮）。"""
    if (
        ctx.restore_best
        and ctx.best_state is not None
        and ctx.best_epoch != ctx.completed
    ):
        ctx.model.load_state_dict(ctx.best_state)
        artifacts.append_log(
            ctx.run_dir,
            f"restored best weights from epoch {ctx.best_epoch}")