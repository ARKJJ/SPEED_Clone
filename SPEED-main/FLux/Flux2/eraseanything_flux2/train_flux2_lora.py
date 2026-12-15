"""Train the EraseAnything objective on FLUX.2-Klein with LoRA."""
import argparse
import json
import random
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from flux2_attention import install_attention_recorder
from ir_concept import load_concept_cache
from lora_dataset import LoraDataset
from lora_dataset import collate_data_fn
from prompt_process import build_condition_bundle
from scheduler_process import set_train_timesteps
from utils.calc_loss import attention_deactivation_loss
from utils.calc_loss import esd_loss
from utils.calc_loss import flow_matching_loss
from utils.esd_utils import add_flow_noise
from utils.esd_utils import make_flow_target
from utils.esd_utils import predict_velocity
from utils.esd_utils import sample_esd_state
from utils.infoNCE import calculate_steer_loss


def build_lora_target_names(double_block_count: int) -> list[str]:
    return [
        f"transformer_blocks.{index}.attn.{module}"
        for index in range(double_block_count)
        for module in ("add_q_proj", "add_k_proj")
    ]


def resolve_lora_targets(transformer) -> list[str]:
    return build_lora_target_names(len(transformer.transformer_blocks))


def configure_lora(transformer, rank: int, alpha: int) -> list[str]:
    from peft import LoraConfig

    targets = resolve_lora_targets(transformer)
    module_names = dict(transformer.named_modules())
    missing = [name for name in targets if name not in module_names]
    if missing:
        raise ValueError(f"missing LoRA target modules: {missing}")
    transformer.add_adapter(
        LoraConfig(
            r=rank,
            lora_alpha=alpha,
            init_lora_weights="gaussian",
            target_modules=targets,
        )
    )
    return targets


def load_config(path):
    config_path = Path(path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    base_dir = config_path.resolve().parents[1]
    for key in (
        "pretrained_model_name_or_path",
        "instance_data_dir",
        "output_dir",
        "concept_cache",
    ):
        value = Path(str(config[key]))
        if not value.is_absolute():
            config[key] = str((base_dir / value).resolve())
    return config


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _dtype(name):
    mapping = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported mixed precision: {name}")
    return mapping[name]


def load_pipeline(config):
    from diffusers import Flux2KleinPipeline

    dtype = _dtype(config["mixed_precision"])
    device = torch.device(config["device"])
    model_path = str(config["pretrained_model_name_or_path"])
    local_only = Path(model_path).is_dir()
    pipe = Flux2KleinPipeline.from_pretrained(
        model_path,
        torch_dtype=dtype,
        local_files_only=local_only,
    ).to(device)
    pipe.vae.requires_grad_(False)
    pipe.text_encoder.requires_grad_(False)
    pipe.transformer.requires_grad_(False)
    pipe.vae.eval()
    pipe.text_encoder.eval()
    if config.get("gradient_checkpointing", False):
        pipe.transformer.enable_gradient_checkpointing()
    return pipe


def encode_vae_latents(pipe, pixel_values):
    from diffusers import Flux2KleinPipeline

    device = pipe._execution_device
    with torch.no_grad():
        latents = pipe.vae.encode(
            pixel_values.to(device=device, dtype=pipe.vae.dtype)
        ).latent_dist.mode()
        latents = Flux2KleinPipeline._patchify_latents(latents)
        mean = pipe.vae.bn.running_mean.view(1, -1, 1, 1).to(
            device=device,
            dtype=latents.dtype,
        )
        std = torch.sqrt(
            pipe.vae.bn.running_var.view(1, -1, 1, 1)
            + pipe.vae.config.batch_norm_eps
        ).to(device=device, dtype=latents.dtype)
        latents = (latents - mean) / std
        image_ids = Flux2KleinPipeline._prepare_latent_ids(latents).to(device)
    return latents, image_ids


def selected_attention_feature(selected_attention):
    if selected_attention is None:
        raise RuntimeError("attention recorder did not capture a tensor")
    return selected_attention[:, 0].permute(0, 2, 1).mean(dim=1)


@torch.no_grad()
def sample_attention_trajectory(
    transformer,
    scheduler,
    latents,
    prompt_embeds,
    text_ids,
    image_ids,
    recorder,
    target_token_indices,
    steps,
    guidance=None,
):
    recorder.target_token_indices = tuple(target_token_indices)
    set_train_timesteps(scheduler, steps, transformer.device)
    generated = latents
    attention_features = []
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
        attention_features.append(
            selected_attention_feature(recorder.last_selected_attention).clone()
        )
        generated = scheduler.step(
            velocity,
            timestep,
            generated,
            return_dict=False,
        )[0]
    return attention_features


def _guidance_for(
    transformer,
    config,
    batch_size,
    scale_key="guidance_scale",
):
    if not getattr(transformer.config, "guidance_embeds", False):
        return None
    value = torch.full(
        (batch_size,),
        float(config[scale_key]),
        device=transformer.device,
        dtype=transformer.dtype,
    )
    return value


def sample_esd_timestep(config, device):
    steps = int(config["ddim_steps"])
    time_slot = torch.randint(steps, (1,), device=device)
    lower = round((int(time_slot) / steps) * 1000)
    upper = round((int(time_slot + 1) / steps) * 1000)
    return torch.randint(lower, upper + 1, (1,), device=device)


def run_erase_step(
    pipe,
    scheduler,
    batch,
    config,
    recorder,
):
    prompt = batch["instance_prompt"][0]
    token_indices = batch["target_token_indices"][0]
    condition = build_condition_bundle(
        pipe,
        target_prompt=prompt,
        negative_prompt=config["prompt_b"],
        synonym_prompt=batch["synonym"][0],
        irrelevant_prompts=[],
        max_sequence_length=config["max_sequence_length"],
    )
    latents, image_ids = encode_vae_latents(pipe, batch["pixel_values"])
    from diffusers import Flux2KleinPipeline

    packed = Flux2KleinPipeline._pack_latents(latents)
    start_code = torch.randn_like(packed)
    guidance = _guidance_for(
        pipe.transformer,
        config,
        packed.shape[0],
        scale_key="esd_guidance_scale",
    )
    generated = sample_esd_state(
        pipe.transformer,
        scheduler,
        start_code,
        condition["target"][0],
        condition["target"][1],
        image_ids,
        config["ddim_steps"],
        guidance=guidance,
    )
    timestep = sample_esd_timestep(config, packed.device)
    with torch.no_grad():
        negative_velocity = predict_velocity(
            pipe.transformer,
            generated,
            condition["negative"][0],
            condition["negative"][1],
            image_ids,
            timestep / 1000.0,
            guidance=guidance,
        )
        target_velocity = predict_velocity(
            pipe.transformer,
            generated,
            condition["target"][0],
            condition["target"][1],
            image_ids,
            timestep / 1000.0,
            guidance=guidance,
        )
    recorder.target_token_indices = tuple(token_indices)
    edited_velocity = predict_velocity(
        pipe.transformer,
        generated,
        condition["target"][0],
        condition["target"][1],
        image_ids,
        timestep / 1000.0,
        guidance=guidance,
    )
    loss_esd = esd_loss(
        edited_velocity,
        target_velocity,
        negative_velocity,
        config["negative_guidance"],
    )
    loss_attention = attention_deactivation_loss(
        recorder.last_selected_attention
    )
    weights = config["loss_weights"]
    loss = weights["esd"] * loss_esd + weights["attention"] * loss_attention
    return (
        loss,
        {
            "esd": loss_esd.detach().item(),
            "attention": loss_attention.detach().item(),
        },
        timestep,
    )


def run_preserve_step(
    pipe,
    scheduler,
    batch,
    config,
    recorder,
    irrelevant_prompts,
    step,
    timestep,
):
    from diffusers import Flux2KleinPipeline

    condition = build_condition_bundle(
        pipe,
        target_prompt=batch["instance_prompt"][0],
        negative_prompt=config["prompt_b"],
        synonym_prompt=batch["synonym"][0],
        irrelevant_prompts=irrelevant_prompts,
        max_sequence_length=config["max_sequence_length"],
    )
    latents, image_ids = encode_vae_latents(pipe, batch["pixel_values"])
    packed = Flux2KleinPipeline._pack_latents(latents)
    noise = torch.randn_like(packed)
    timestep_fraction = timestep.expand(packed.shape[0]) / 1000.0
    noisy = add_flow_noise(packed, noise, timestep_fraction)
    guidance = _guidance_for(pipe.transformer, config, packed.shape[0])
    trajectory_guidance = _guidance_for(
        pipe.transformer,
        config,
        packed.shape[0],
        scale_key="esd_guidance_scale",
    )

    recorder.target_token_indices = tuple(batch["target_token_indices"][0])
    predicted_velocity = predict_velocity(
        pipe.transformer,
        noisy,
        condition["target"][0],
        condition["target"][1],
        image_ids,
        timestep_fraction,
        guidance=guidance,
    )
    loss_lora = flow_matching_loss(
        predicted_velocity,
        make_flow_target(packed, noise),
    )
    center_feature = selected_attention_feature(
        recorder.last_selected_attention
    )

    start_code = torch.randn_like(packed)
    target_indices = batch["target_token_indices"][0]
    synonym_features = sample_attention_trajectory(
        pipe.transformer,
        scheduler,
        start_code,
        condition["synonym"][0],
        condition["synonym"][1],
        image_ids,
        recorder,
        target_indices,
        config["ddim_steps"],
        guidance=trajectory_guidance,
    )
    irrelevant_features = []
    for index in range(int(config["irrelevant_concepts"])):
        irrelevant_features.append(
            sample_attention_trajectory(
                pipe.transformer,
                scheduler,
                start_code,
                condition[f"irrelevant_{index}"][0],
                condition[f"irrelevant_{index}"][1],
                image_ids,
                recorder,
                target_indices,
                config["ddim_steps"],
                guidance=trajectory_guidance,
            )
        )

    rng = random.Random(int(config["seed"]) + int(step))
    feature_index = rng.randrange(int(config["ddim_steps"]))
    loss_rsc = calculate_steer_loss(
        center_feature.unsqueeze(1),
        synonym_features[feature_index].unsqueeze(1),
        [
            features[feature_index].unsqueeze(1)
            for features in irrelevant_features
        ],
        temperature=float(config["temperature"]),
    )
    weights = config["loss_weights"]
    loss = weights["lora"] * loss_lora + weights["rsc"] * loss_rsc
    return loss, {
        "lora": loss_lora.detach().item(),
        "rsc": loss_rsc.detach().item(),
    }


def resolve_concepts(config):
    cache_path = Path(config["concept_cache"])
    if not cache_path.is_file():
        raise FileNotFoundError(
            f"concept cache does not exist: {cache_path}. "
            "Create it from data/concepts.example.json and record its provenance."
        )
    return load_concept_cache(
        cache_path,
        config["key_word"],
        int(config["irrelevant_concepts"]),
    )


def save_lora_checkpoint(pipe, output_dir, metadata):
    from diffusers import Flux2KleinPipeline
    from peft.utils import get_peft_model_state_dict

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lora_state = get_peft_model_state_dict(pipe.transformer)
    Flux2KleinPipeline.save_lora_weights(
        save_directory=str(output_dir),
        transformer_lora_layers=lora_state,
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def build_metadata(config, targets, irrelevant_prompts, capture_block):
    return {
        "method": "eraseanything_flux2_adaptation",
        "profile": config["profile"],
        "base_model": config["pretrained_model_name_or_path"],
        "source_commit": "67d8c0bd5b153ff0e394b45e893b6671bc40e30b",
        "prompt_b": config["prompt_b"],
        "target_blocks": list(range(len(targets) // 2)),
        "attention_capture_block": capture_block,
        "lora_target_modules": ["attn.add_q_proj", "attn.add_k_proj"],
        "rank": config["rank"],
        "negative_guidance": config["negative_guidance"],
        "temperature": config["temperature"],
        "irrelevant_concepts": config["irrelevant_concepts"],
        "irrelevant_prompts": irrelevant_prompts,
        "loss_weights": config["loss_weights"],
        "rsc_direction": config["rsc_direction"],
        "optimizer_learning_rate": config["learning_rate"],
        "max_train_steps": config["max_train_steps"],
        "max_sequence_length": config["max_sequence_length"],
        "ddim_steps": config["ddim_steps"],
        "guidance_scale": config.get("guidance_scale"),
        "esd_guidance_scale": config.get("esd_guidance_scale"),
    }


def run_training(config):
    seed_everything(int(config["seed"]))
    pipe = load_pipeline(config)
    targets = configure_lora(
        pipe.transformer,
        int(config["rank"]),
        int(config["lora_alpha"]),
    )
    synonyms, irrelevant_prompts = resolve_concepts(config)
    dataset = LoraDataset(
        instance_data_root=config["instance_data_dir"],
        instance_prompt=config["instance_prompt"],
        key_word=config["key_word"],
        tokenizer=pipe.tokenizer,
        size=int(config["resolution"]),
        repeats=int(config.get("repeats", 1)),
        center_crop=bool(config.get("center_crop", False)),
        seed=int(config["seed"]),
        synonyms=synonyms,
        max_sequence_length=int(config["max_sequence_length"]),
    )
    dataloader = DataLoader(
        dataset,
        batch_size=int(config["train_batch_size"]),
        shuffle=True,
        collate_fn=collate_data_fn,
        num_workers=int(config["dataloader_num_workers"]),
    )
    trainable = [p for p in pipe.transformer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(config["learning_rate"]),
        betas=(float(config["adam_beta1"]), float(config["adam_beta2"])),
        weight_decay=float(config["adam_weight_decay"]),
        eps=float(config["adam_epsilon"]),
    )
    capture_block = int(config["attention_capture_block"])
    if capture_block < 0:
        capture_block += len(pipe.transformer.transformer_blocks)
    pipe.transformer.train()
    recorder = None
    flow_timestep = None
    global_step = 0
    while global_step < int(config["max_train_steps"]):
        for batch in dataloader:
            token_indices = batch["target_token_indices"][0]
            if recorder is None:
                recorder = install_attention_recorder(
                    pipe.transformer,
                    capture_block,
                    token_indices,
                )
            optimizer.zero_grad(set_to_none=True)
            if global_step % 2 == 0:
                loss, logs, flow_timestep = run_erase_step(
                    pipe,
                    pipe.scheduler,
                    batch,
                    config,
                    recorder,
                )
            else:
                loss, logs = run_preserve_step(
                    pipe,
                    pipe.scheduler,
                    batch,
                    config,
                    recorder,
                    irrelevant_prompts,
                    global_step,
                    flow_timestep,
                )
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {global_step}: {logs}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            print(
                json.dumps(
                    {"step": global_step + 1, "loss": loss.item(), **logs}
                ),
                flush=True,
            )
            global_step += 1
            if global_step >= int(config["max_train_steps"]):
                break

    metadata = build_metadata(
        config,
        targets,
        irrelevant_prompts,
        capture_block,
    )
    save_lora_checkpoint(pipe, config["output_dir"], metadata)
    return Path(config["output_dir"])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-train-steps", type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.max_train_steps is not None:
        config["max_train_steps"] = args.max_train_steps
    output_dir = run_training(config)
    print(f"Saved EraseAnything FLUX.2 LoRA to {output_dir}")


if __name__ == "__main__":
    main()
