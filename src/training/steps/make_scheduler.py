import torch


def make_scheduler(optimizer, ext):
    steps = ext.get("lr_decay_steps")
    rate = ext.get("lr_decay_rate")
    if steps and rate:
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=int(steps), gamma=float(rate))
    return None