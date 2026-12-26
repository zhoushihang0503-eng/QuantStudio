from training.steps.save_best_weights import save_best_weights


def track_best(ctx, epoch, monitor, val_confusion):
    """监控损失刷新最佳时，记下最佳权重并落盘；否则累加未改善轮数。"""
    if ctx.val_loader is None:
        ctx.best_epoch=epoch
        save_best_weights(ctx.run_dir,ctx.model)
        return
    if monitor < ctx.best_val - 1e-9:
        ctx.best_val = monitor
        ctx.best_epoch = epoch
        ctx.epochs_since_best = 0
        ctx.best_val_confusion = val_confusion
        ctx.best_state = {
            k: v.detach().clone() for k, v in ctx.model.state_dict().items()}
        save_best_weights(ctx.run_dir, ctx.model)
    else:
        ctx.epochs_since_best += 1