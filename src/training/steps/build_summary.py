def build_summary(ctx):
    return {
        "run_dir": str(ctx.run_dir),
        "epochs_run": ctx.completed,
        "best_epoch": ctx.best_epoch,
        "best_val": ctx.metrics["best_val"],
        "stopped_early": ctx.metrics["stopped_early"],
        "aborted": ctx.aborted,
        "task_type": ctx.task_type,
        "class_names": ctx.class_names,
        "start_epoch": ctx.start_epoch,
        "resumed_from": ctx.resumed_from,
        "test": ctx.test_result,
    }