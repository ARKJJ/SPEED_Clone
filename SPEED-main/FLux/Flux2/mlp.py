import argparse
import json
import math
import os
import re
import time
from pathlib import Path

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import pandas as pd
import torch
from diffusers import Flux2KleinPipeline
from safetensors.torch import save_file


FLUX2_MLP_SUFFIX = ".ff_context.linear_out"


def parse_edit_steps(value, total):
    values = range(1, total + 1) if value == "all" else map(int, value.split(","))
    return sorted(set(values))


def parse_layers(value, block_count):
    if isinstance(value, str):
        bounds = [int(part) for part in value.split("-")]
        indices = list(range(bounds[0], bounds[-1] + 1))
    else:
        indices = sorted(set(value))
    if not indices or indices[0] < 0 or indices[-1] >= block_count:
        raise ValueError(f"Layer indices must be within 0..{block_count - 1}")
    if indices != list(range(indices[0], indices[-1] + 1)):
        raise ValueError("Selected layers must be contiguous")
    return indices


def token_positions(tokenizer, texts, max_length):
    positions = {}
    for text in dict.fromkeys(texts):
        if text == "":
            positions[text] = [0]
            continue
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        suffix = tokenizer(
            prompt.split(text, 1)[1], add_special_tokens=False, return_tensors="pt"
        ).attention_mask.sum().item()
        total = tokenizer(
            prompt, padding="max_length", max_length=max_length,
            truncation=True, return_tensors="pt",
        ).attention_mask.sum().item()
        positions[text] = [int(total - suffix - 1)]
    return positions


def _trace_concepts(pipeline, concepts, token_indices, names, args, device,
                    max_sequence_length, *, capture_output=False, capture_block_context=False):
    modules = dict(pipeline.transformer.named_modules())
    edit_steps = getattr(args, "edit_steps", None)
    selected = (set(edit_steps) if edit_steps is not None
                and len(edit_steps) < args.trace_num_steps else None)
    mode = "output" if capture_output else "block" if capture_block_context else "input"
    traced = {}

    for concept in dict.fromkeys(concepts):
        indices = token_indices.get(concept)
        if not indices:
            continue
        records = {
            name: {"inputs": [], "gates": [], "block_outputs": [], "outputs": []}
            for name in names
        }
        handles = []
        step = 1

        def end_step(_pipeline, index, _timestep, inputs):
            nonlocal step
            step = index + 2
            return inputs

        def active():
            return selected is None or step in selected

        for name in names:
            module = modules[name]
            block = modules[name.removesuffix(FLUX2_MLP_SUFFIX)]

            if mode in ("input", "block"):
                def capture_input(_module, inputs, name=name):
                    if active():
                        records[name]["inputs"].append(
                            inputs[0][:, indices, :].detach().float().cpu()
                        )

                handles.append(module.register_forward_pre_hook(capture_input))

            if mode in ("block", "output"):
                def capture_output(_module, _inputs, output, name=name):
                    if active():
                        text = output[0] if isinstance(output, tuple) else output
                        kind = "block_outputs" if mode == "block" else "outputs"
                        records[name][kind].append(
                            text[:, indices, :].detach().float().cpu()
                        )

                handles.append(block.register_forward_hook(capture_output))

            if mode == "block":
                def capture_gate(_module, inputs, kwargs, name=name):
                    if not active():
                        return
                    modulation = kwargs.get("temb_mod_txt")
                    if modulation is None:
                        modulation = inputs[3]
                    gate = modulation.chunk(6, dim=-1)[5]
                    if gate.ndim == 2:
                        gate = gate[:, None, :]
                    gate = (gate.expand(-1, len(indices), -1)
                            if gate.shape[1] == 1 else gate[:, indices, :])
                    records[name]["gates"].append(gate.detach().float().cpu())

                handles.append(block.register_forward_pre_hook(capture_gate, with_kwargs=True))

        try:
            with torch.no_grad():
                pipeline(
                    prompt=[concept],
                    generator=torch.Generator(device=device).manual_seed(args.trace_seed),
                    num_inference_steps=args.trace_num_steps,
                    height=args.trace_resolution,
                    width=args.trace_resolution,
                    max_sequence_length=max_sequence_length,
                    output_type="latent",
                    callback_on_step_end=end_step,
                    callback_on_step_end_tensor_inputs=[],
                )
        finally:
            for handle in handles:
                handle.remove()

        traced[concept] = {
            name: {
                kind: torch.stack(values).reshape(-1, values[0].shape[-1]).T.contiguous()
                for kind, values in record.items() if values
            }
            for name, record in records.items()
        }
    return traced


@torch.no_grad()
def _closed_form_update(weight, target_inputs, block_residuals, gates, update_lambda,
                        retain_inputs, retain_threshold=1e-1):
    retain_inputs = retain_inputs.to(device=weight.device, dtype=torch.float32)
    covariance = retain_inputs @ retain_inputs.T / retain_inputs.shape[1]
    U, S, _ = torch.linalg.svd(covariance, full_matrices=False)
    null_basis = U[:, S < retain_threshold].double()
    if null_basis.shape[1] == 0:
        raise RuntimeError("Retain constraints leave no editable directions")

    normalizer = math.sqrt(target_inputs.shape[1])
    keys = target_inputs.to(weight).double() / normalizer
    residuals = block_residuals.to(weight).double() / normalizer
    gates = gates.to(weight).double()
    projected = null_basis @ (null_basis.T @ keys)
    gram = projected.T @ projected
    delta = torch.empty_like(weight, dtype=torch.float64)
    batch_size = max(1, min(64, (128 * 1024**2) // (3 * 8 * target_inputs.shape[1]**2)))
    for start in range(0, weight.shape[0], batch_size):
        gate = gates[start:start + batch_size]
        system = gram.unsqueeze(0) * gate.unsqueeze(2) * gate.unsqueeze(1)
        system.diagonal(dim1=-2, dim2=-1).add_(update_lambda)
        coefficients = torch.cholesky_solve(
            residuals[start:start + batch_size, :, None],
            torch.linalg.cholesky(system),
        ).squeeze(-1)
        delta[start:start + batch_size] = (coefficients * gate) @ projected.T
    return delta.float()


@torch.no_grad()
def edit_model(args, pipeline, target_concepts, anchor_concepts, retain_texts,
               device="cuda", max_sequence_length=512):
    # region [Layers]
    block_count = len(pipeline.transformer.transformer_blocks)
    layer_indices = parse_layers(args.layers, block_count)
    module_names = [f"transformer_blocks.{layer}{FLUX2_MLP_SUFFIX}" for layer in layer_indices]
    modules = dict(pipeline.transformer.named_modules())
    edit_dict = {
        f"{name}.weight": modules[name].weight.detach().cpu().contiguous()
        for name in module_names
    }
    # endregion

    # region [Target and Anchor]
    token_indices = token_positions(
        pipeline.tokenizer, target_concepts + anchor_concepts + retain_texts,
        max_sequence_length,
    )
    print("Tracing anchor concepts...", flush=True)
    anchor_traces = _trace_concepts(
        pipeline, anchor_concepts, token_indices, module_names, args, device,
        max_sequence_length, capture_output=True,
    )
    # endregion

    # region [Retain]
    retain_inputs = {name: [] for name in module_names}
    print(f"Tracing {len(retain_texts)} retain concepts...", flush=True)
    for text in retain_texts:
        retain_trace = _trace_concepts(
            pipeline, [text], token_indices, module_names, args, device,
            max_sequence_length,
        )
        for name in module_names:
            retain_inputs[name].append(retain_trace[text][name]["inputs"])
    retain_inputs = {
        name: torch.cat(values, dim=1) for name, values in retain_inputs.items()
    }
    # endregion

    # region [Per-layer Editing]
    edit_stats = {}
    for layer_name in list(edit_dict):
        module_name = layer_name.removesuffix(".weight")
        module = modules[module_name]
        print(f"Editing {module_name}...", flush=True)

        target_traces = _trace_concepts(
            pipeline, target_concepts, token_indices, [module_name], args, device,
            max_sequence_length, capture_block_context=True,
        )
        target_inputs = torch.cat(
            [target_traces[text][module_name]["inputs"] for text in target_concepts], dim=1
        )
        block_residuals = torch.cat([
            anchor_traces[anchor][module_name]["outputs"]
            - target_traces[text][module_name]["block_outputs"]
            for text, anchor in zip(target_concepts, anchor_concepts)
        ], dim=1)
        gates = torch.cat(
            [target_traces[text][module_name]["gates"] for text in target_concepts], dim=1
        )

        layer_weight = edit_dict[layer_name].to(device=device, dtype=torch.float32)
        delta_weight = _closed_form_update(
            layer_weight, target_inputs, block_residuals, gates,
            args.update_lambda, retain_inputs[module_name], args.threshold,
        )
        module.weight.copy_((layer_weight + delta_weight).to(module.weight.dtype))
        stored_delta = module.weight.detach().float() - layer_weight
        edit_dict[layer_name] = module.weight.detach().cpu().contiguous()
        keys = target_inputs.to(layer_weight)
        residuals = block_residuals.to(layer_weight)
        gates = gates.to(layer_weight)
        retain = retain_inputs[module_name].to(layer_weight)
        edit_stats[module_name] = {
            "target_samples": keys.shape[1],
            "relative_update": (stored_delta.norm() / layer_weight.norm()).item(),
            "fit_mse": (gates * (stored_delta @ keys) - residuals).square().mean().item(),
            "retain_relative_change": (
                (stored_delta @ retain).norm() / (layer_weight @ retain).norm()
            ).item(),
        }
    # endregion

    print(f"Edited {target_concepts} into {anchor_concepts}")
    return edit_dict, layer_indices, edit_stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Base Config
    parser.add_argument("--sd_ckpt", default="model/FLUX.2-klein-4B")
    parser.add_argument("--save_path", default="logs/checkpoints")
    parser.add_argument("--file_name")
    parser.add_argument("--device", default="cuda")
    # Erase Config
    parser.add_argument("--target_concepts", required=True)
    parser.add_argument("--anchor_concepts", required=True)
    parser.add_argument("--retain_path")
    parser.add_argument("--heads", default="concept")
    parser.add_argument("--layers", default="0-4")
    # Hyperparameters
    parser.add_argument("--threshold", type=float, default=1e-2)
    parser.add_argument("--update_lambda", type=float, default=1.0)
    parser.add_argument("--trace_num_steps", type=int, default=4)
    parser.add_argument("--edit_steps", default="1")
    parser.add_argument("--trace_seed", type=int, default=0)
    parser.add_argument("--trace_resolution", type=int, default=512)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    args = parser.parse_args()

    target_concepts = [text.strip() for text in args.target_concepts.split(",")]
    anchor_concepts = [text.strip() for text in args.anchor_concepts.split(",")]
    if len(anchor_concepts) == 1:
        anchor_concepts *= len(target_concepts)
    if len(anchor_concepts) != len(target_concepts):
        parser.error("Supply one shared anchor or one anchor per target")
    args.edit_steps = parse_edit_steps(args.edit_steps, args.trace_num_steps)

    retain_texts = []
    if args.retain_path:
        frame = pd.read_csv(args.retain_path)
        for head in args.heads.split(","):
            retain_texts.extend(frame[head.strip()].dropna().astype(str))
        retain_texts = list(dict.fromkeys(
            text.strip() for text in retain_texts
            if not any(re.search(rf"\b{re.escape(target)}\b", text, re.I)
                       for target in target_concepts)
        ))
    retain_texts = retain_texts or [""]

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipeline = Flux2KleinPipeline.from_pretrained(
        args.sd_ckpt,
        torch_dtype=torch.bfloat16,
        local_files_only=Path(args.sd_ckpt).is_dir(),
    ).to(args.device)
    pipeline.set_progress_bar_config(disable=True)

    edit_dict, layer_indices, edit_stats = edit_model(
        args=args,
        pipeline=pipeline,
        target_concepts=target_concepts,
        anchor_concepts=anchor_concepts,
        retain_texts=retain_texts,
        device=args.device,
        max_sequence_length=args.max_sequence_length,
    )

    file_name = args.file_name or (
        f"{time.strftime('%Y%m%d-%H%M%S')}-{target_concepts[0]}_{len(target_concepts)}-mlp2"
    )
    save_path = Path(args.save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    save_file(edit_dict, str(save_path / f"{file_name}.safetensors"))
    (save_path / f"{file_name}.json").write_text(json.dumps({
        "method": "mlp_block",
        "targets": target_concepts,
        "anchors": anchor_concepts,
        "retain_texts": retain_texts,
        "selected_layers": layer_indices,
        "token_scope": "concept",
        "alignment_target": "block",
        "loss_reduction": "mean",
        "threshold": args.threshold,
        "update_lambda": args.update_lambda,
        "trace_num_steps": args.trace_num_steps,
        "trace_seed": args.trace_seed,
        "edit_steps": args.edit_steps,
        "trace_resolution": args.trace_resolution,
        "max_sequence_length": args.max_sequence_length,
        "edit_stats": edit_stats,
    }, indent=2) + "\n")
    print(f"Saved {save_path / file_name}.safetensors", flush=True)
