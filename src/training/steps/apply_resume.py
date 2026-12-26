from pathlib import Path

import torch


def apply_resume(model, optimizer, resume):
    """从既有运行载入权重（和优化器状态），返回已完成的轮数。"""
    path = Path(resume["run_dir"]) / (resume.get("checkpoint") or "model_last.pt")
    if not path.is_file():
        raise FileNotFoundError(f"找不到续训权重文件：{path}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
        start_epoch = int(state.get("epoch", resume.get("start_epoch", 0)))
        if resume.get("load_optimizer", True) and state.get("optimizer_state_dict"):
            optimizer.load_state_dict(state["optimizer_state_dict"])
        if "rng" in state: torch.set_rng_state(state["rng"])
        return start_epoch
    model.load_state_dict(state)
    return int(resume.get("start_epoch", 0))