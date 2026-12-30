from training import artifacts
from training.steps.constants import CONFUSION_FILE, REGRESSION_FILE
from training.steps.scalar_part import scalar_part
from training.steps.write_json import write_json


def save_results(ctx):
    """写 metrics.json；分类任务另写 confusion.json。"""
    epoch = ctx.completed
    test_result = ctx.test_result
    ctx.metrics = {
        "task_type": ctx.task_type,
        "epochs": ctx.prior_epochs + ctx.epoch_records,
        "best_epoch": ctx.best_epoch,
        "best_val": ctx.best_val if ctx.best_val != float("inf") else None,
        "stopped_early": (not ctx.aborted) and epoch < ctx.epochs,
        "aborted": ctx.aborted,
        "test": scalar_part(test_result) if test_result else None,
        "resumed_from": ctx.resumed_from,
    }
    artifacts.save_metrics(ctx.run_dir, ctx.metrics)

    if ctx.is_cls:
        write_json(ctx.run_dir / CONFUSION_FILE, {
            "task_type": ctx.task_type,
            "num_classes": ctx.num_classes,
            "class_names": ctx.class_names,
            "rows": "true",
            "cols": "predicted",
            "val_best": (
                {"epoch": ctx.best_epoch, "matrix": ctx.best_val_confusion}
                if ctx.best_val_confusion is not None else None),
            "val_per_epoch": ctx.prior_confusion + ctx.confusion_per_epoch,
            "test": (
                {
                    "matrix": test_result["confusion"],
                    "mean_prob": test_result.get("mean_prob"),
                    "saliency": test_result.get("saliency"),
                    "saliency_counts": test_result.get("saliency_counts"),
                } if test_result else None),
        })

    elif test_result and test_result.get("regression_data"):
        write_json(ctx.run_dir / REGRESSION_FILE, test_result["regression_data"])