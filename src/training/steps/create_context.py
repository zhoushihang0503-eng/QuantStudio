from pathlib import Path

from core.training_plan import get_typed_training
from training.steps.context import TrainContext
from training.steps.set_seed import set_seed


def create_context(plan, run_dir, progress_cb=None, cancel_check=None,
                   batch_cb=None):
    training = get_typed_training(plan)
    set_seed(training.get("seed"))
    return TrainContext(
        plan=plan,
        run_dir=Path(run_dir),
        progress_cb=progress_cb,
        cancel_check=cancel_check,
        batch_cb=batch_cb,
        training=training,
        ext=training.get("extended_params", {}),
        resume=plan.get("resume") or {},
    )