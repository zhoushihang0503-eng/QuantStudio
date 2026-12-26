"""训练循环入口：读计划 → 载入数据 → 构建模型 → 训练 → 评估 → 保存产物。

入口 run_training(plan, run_dir, ...) 不依赖 Qt，可在 worker 线程中直接调用。
各步骤函数定义在 training/steps/ 下（一个文件一个函数），共享 TrainContext。

每轮进度字典（progress_cb 的第二个参数）：
    epoch, lr, train_loss, train_acc(分类),
    val_loss, val_acc(分类) / val_mae, val_mse, val_r2(回归),
    val_confusion(分类，类别数 <= 50), class_names
批内进度字典（batch_cb 的参数，按时间节流）：
    epoch, batch, n_batches, loss, grad_norm, lr
返回摘要字典：run_dir, epochs_run, best_epoch, best_val, stopped_early, aborted,
task_type, class_names, start_epoch, resumed_from, test（测试集结果，无测试集为 None）。
用户中止：已保存上一轮完整训练后的结果；一轮都没完成时抛 TrainingCancelled。
"""
from training.steps.build_loaders import build_loaders
from training.steps.build_model_and_loss import build_model_and_loss
from training.steps.build_summary import build_summary
from training.steps.configure_loop import configure_loop
from training.steps.create_context import create_context
from training.steps.errors import TrainingCancelled
from training.steps.evaluate_test_split import evaluate_test_split
from training.steps.load_data import load_data
from training.steps.prepare_optimizer import prepare_optimizer
from training.steps.restore_best_weights import restore_best_weights
from training.steps.run_epochs import run_epochs
from training.steps.save_results import save_results

__all__ = ["run_training", "TrainingCancelled"]


def run_training(plan, run_dir, progress_cb=None, cancel_check=None,
                 batch_cb=None):
    """执行一次完整训练并保存产物，返回摘要 dict。

    progress_cb(epoch, epoch_metrics)   每轮结束回调（用于 UI 进度）
    batch_cb(data)                      批内进度回调（按时间节流）
    cancel_check() -> bool              返回 True 时立即中止：已完成至少一轮则
                                        保存上一轮完整训练后的结果并返回
                                        （摘要 aborted=True），否则抛 TrainingCancelled
    """
    ctx = create_context(plan, run_dir, progress_cb, cancel_check, batch_cb)
    load_data(ctx)
    build_model_and_loss(ctx)
    prepare_optimizer(ctx)
    build_loaders(ctx)
    configure_loop(ctx)
    run_epochs(ctx)
    restore_best_weights(ctx)
    evaluate_test_split(ctx)
    save_results(ctx)
    return build_summary(ctx)