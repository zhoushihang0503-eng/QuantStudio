from training import artifacts
from training.evaluation import confusion_matrix
from training.steps.class_saliency import class_saliency
from training.steps.make_loader import make_loader
from training.steps.mean_probability_matrix import mean_probability_matrix
from training.steps.regression_extra import regression_extra
from training.steps.run_epoch import run_epoch
from training.steps.scalar_part import scalar_part
from training.steps.regression_diagnostics import regression_diagnostics


def evaluate_test_split(ctx):
    """用当前模型权重（默认即最佳权重）评估测试集，结果存入 ctx.test_result。"""
    if hasattr(ctx.loss_fn,"task"):
        from training.objectives import evaluate
        return evaluate(ctx)
    bundle = ctx.bundle
    test_X = getattr(bundle, "test_X", None)
    if test_X is None or len(test_X) == 0:
        ctx.test_result = None
        artifacts.append_log(ctx.run_dir, "no test split, skip test evaluation")
        return

    loader = make_loader(
        test_X, bundle.test_y, ctx.loss_fn, ctx.batch_size, shuffle=False)
    metrics, y_true, y_pred = run_epoch(
        ctx.model, ctx.loss_fn, None, loader, train=False, collect=True)
    result = dict(metrics)
    if ctx.is_cls:
        result["confusion"] = confusion_matrix(
            y_true, y_pred, ctx.num_classes).tolist()
        result["class_names"] = ctx.class_names
        result["mean_prob"] = mean_probability_matrix(
            ctx.model, loader, ctx.num_classes)
        result["saliency"] = class_saliency(
            ctx.model, loader, ctx.num_classes, info=result)

    else:
        for k, v in regression_extra(y_true, y_pred).items():
            result.setdefault(k, v)
        result["regression_data"] = regression_diagnostics(
            ctx.model, test_X, y_true, y_pred,
            getattr(bundle.meta, "feature_names", None))

    ctx.test_result = result
    artifacts.append_log(ctx.run_dir, f"test: {scalar_part(result)}")