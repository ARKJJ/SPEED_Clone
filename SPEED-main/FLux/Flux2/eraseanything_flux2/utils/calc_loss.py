"""Core EraseAnything losses adapted to FLUX.2 tensors."""
import torch


def esd_loss(edited_velocity, target_velocity, null_velocity, negative_guidance):
    desired = null_velocity - negative_guidance * (
        target_velocity - null_velocity
    )
    return torch.mean((edited_velocity - desired) ** 2)


def attention_deactivation_loss(selected_attention):
    return selected_attention.norm(dim=(0, 1)).sum()


def flow_matching_loss(predicted_velocity, target_velocity):
    return torch.mean(
        (predicted_velocity.float() - target_velocity.float()) ** 2
    )
