"""FLUX.2 scheduler loading helpers."""
import torch


def set_train_timesteps(scheduler, num_timesteps, device):
    """Match EraseAnything's sigmoid-distributed training trajectory."""
    values = torch.sigmoid(torch.randn((num_timesteps,), device=device))
    timesteps = (1.0 - values) * 1000.0
    timesteps, _ = torch.sort(timesteps, descending=True)
    scheduler.timesteps = timesteps.to(device=device)
    if hasattr(scheduler, "_step_index"):
        scheduler._step_index = None
    return scheduler.timesteps
