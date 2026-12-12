from pathlib import Path

from training.steps.atomic_torch_save import atomic_torch_save


def save_last_checkpoint(run_dir, model, optimizer, epoch):
    atomic_torch_save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "epoch": int(epoch),
        },
        Path(run_dir) / "model_last.pt",
    )