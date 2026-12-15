"""FLUX.2 flow-matching helpers for EraseAnything ESD probes."""
import torch

from scheduler_process import set_train_timesteps


def add_flow_noise(latents, noise, timestep_fraction):
    view_shape = (latents.shape[0],) + (1,) * (latents.ndim - 1)
    time = timestep_fraction.reshape(view_shape).to(latents)
    return (1.0 - time) * latents + time * noise


def make_flow_target(latents, noise):
    return noise - latents


def predict_velocity(
    transformer,
    latents,
    prompt_embeds,
    text_ids,
    image_ids,
    timestep,
    guidance=None,
):
    return transformer(
        hidden_states=latents,
        timestep=timestep,
        guidance=guidance,
        encoder_hidden_states=prompt_embeds,
        txt_ids=text_ids,
        img_ids=image_ids,
        return_dict=False,
    )[0]


@torch.no_grad()
def sample_esd_state(
    transformer,
    scheduler,
    latents,
    prompt_embeds,
    text_ids,
    image_ids,
    steps,
    guidance=None,
):
    set_train_timesteps(scheduler, steps, transformer.device)
    generated = latents
    for timestep in scheduler.timesteps:
        batch_timestep = timestep.expand(generated.shape[0])
        velocity = predict_velocity(
            transformer,
            generated,
            prompt_embeds,
            text_ids,
            image_ids,
            batch_timestep / 1000.0,
            guidance=guidance,
        )
        generated = scheduler.step(
            velocity,
            timestep,
            generated,
            return_dict=False,
        )[0]
    return generated
