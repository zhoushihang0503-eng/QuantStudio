from pathlib import Path

from training.steps.atomic_torch_save import atomic_torch_save


def save_best_weights(run_dir, model):
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    atomic_torch_save(state, Path(run_dir) / "model_best.pt")