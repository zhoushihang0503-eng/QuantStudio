import torch

from core.model_builder import build_model
from core.training_plan import workflow_from_dict
from training import artifacts
from training.evaluation import task_type_from_loss
from training.steps.apply_class_weight import apply_class_weight
from training.steps.resolve_class_names import resolve_class_names
from training.steps.resolve_num_classes import resolve_num_classes


def build_model_and_loss(ctx):
    """构建模型与损失（损失在链尾单独构建，不进主链），并记下任务信息。"""
    workflow = workflow_from_dict(ctx.plan["workflow"])
    ctx.model, ctx.loss_fn = build_model(workflow)
    if ctx.plan.get("task","multiclass") not in ("multiclass","regression"):
        from training.objectives import Objective
        ctx.loss_fn=Objective(ctx.plan,ctx.bundle)
    apply_class_weight(ctx.loss_fn, ctx.ext.get("class_weight"), ctx.bundle)

    input_type = getattr(ctx.loss_fn, "input_type", None)
    if input_type:
        artifacts.append_log(
            ctx.run_dir, f"cross entropy input type: {input_type}")

    ctx.is_cls = isinstance(ctx.loss_fn, torch.nn.CrossEntropyLoss)
    ctx.task_type = task_type_from_loss(
        "CrossEntropyLoss" if ctx.is_cls else type(ctx.loss_fn).__name__)
    if ctx.plan.get("task"):
        ctx.task_type = "classification" if ctx.plan["task"]=="multiclass" else ctx.plan["task"]
    if ctx.is_cls:
        ctx.num_classes = resolve_num_classes(ctx.bundle)
        ctx.class_names = resolve_class_names(ctx.bundle, ctx.num_classes)
    ctx.batch_size = ctx.training.get("batch_size", 16)