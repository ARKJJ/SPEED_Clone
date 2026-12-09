#!/usr/bin/env python3
"""Standalone Flux2 MLP editor restricted to dominant projected target directions."""
import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd
import torch
from diffusers import Flux2KleinPipeline
from safetensors.torch import save_file


SUFFIX = ".ff_context.linear_out"


def parse_edit_steps(value, total):
    values = range(1, total + 1) if value == "all" else map(int, value.split(","))
    return sorted(set(values))


def parse_layers(value):
    bounds = [int(part) for part in value.split("-")]
    return list(range(bounds[0], bounds[-1] + 1))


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


def trace_concepts(pipeline, concepts, positions, names, args, mode):
    modules = dict(pipeline.transformer.named_modules())
    selected = set(args.edit_steps) if len(args.edit_steps) < args.trace_num_steps else None
    result = {}

    for concept in dict.fromkeys(concepts):
        indices = positions[concept]
        records = {
            name: {"input": [], "gate": [], "output": []}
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
            block = modules[name.removesuffix(SUFFIX)]

            if mode in ("input", "block"):
                def capture_input(_module, inputs, name=name):
                    if active():
                        records[name]["input"].append(
                            inputs[0][:, indices, :].detach().float().cpu()
                        )

                handles.append(module.register_forward_pre_hook(capture_input))

            if mode in ("block", "output"):
                def capture_output(_module, _inputs, output, name=name):
                    if active():
                        text = output[0] if isinstance(output, tuple) else output
                        records[name]["output"].append(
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
                    records[name]["gate"].append(gate.detach().float().cpu())

                handles.append(block.register_forward_pre_hook(capture_gate, with_kwargs=True))

        try:
            with torch.no_grad():
                pipeline(
                    prompt=[concept],
                    generator=torch.Generator(device=args.device).manual_seed(args.trace_seed),
                    num_inference_steps=args.trace_num_steps,
                    height=args.trace_resolution,
                    width=args.trace_resolution,
                    max_sequence_length=args.max_sequence_length,
                    output_type="latent",
                    callback_on_step_end=end_step,
                    callback_on_step_end_tensor_inputs=[],
                )
        finally:
            for handle in handles:
                handle.remove()

        result[concept] = {}
        for name, record in records.items():
            result[concept][name] = {
                kind: torch.stack(values).reshape(-1, values[0].shape[-1]).T.contiguous()
                for kind, values in record.items() if values
            }
    return result


@torch.no_grad()
def target_svd_update(weight, target_inputs, residuals, gates, update_lambda,
                      retain_inputs, threshold, energy_fraction):
    retain = retain_inputs.to(weight)
    vectors, values, _ = torch.linalg.svd(
        retain @ retain.T / retain.shape[1], full_matrices=False
    )
    projector = vectors[:, values < threshold].double()
    projected = projector @ (projector.T @ target_inputs.to(weight).double())

    basis, singular, _ = torch.linalg.svd(projected, full_matrices=False)
    valid = singular > torch.finfo(singular.dtype).eps * max(projected.shape) * singular[0]
    basis, singular = basis[:, valid], singular[valid]
    energy = singular.square().cumsum(0) / singular.square().sum()
    rank = len(singular) if energy_fraction == 1 else int(torch.searchsorted(
        energy,
        torch.tensor(energy_fraction, device=weight.device, dtype=energy.dtype),
    ).item()) + 1
    basis = basis[:, :rank]

    samples = target_inputs.shape[1]
    reduced = basis.T @ projected / math.sqrt(samples)
    residuals = residuals.to(weight).double() / math.sqrt(samples)
    gates = gates.to(weight).double()
    gram = reduced.T @ reduced
    delta = torch.empty_like(weight)
    batch_size = max(1, min(32, (128 * 1024**2) // (3 * 8 * samples**2)))
    for start in range(0, weight.shape[0], batch_size):
        gate = gates[start:start + batch_size]
        system = gram.unsqueeze(0) * gate.unsqueeze(2) * gate.unsqueeze(1)
        system.diagonal(dim1=-2, dim2=-1).add_(update_lambda)
        coefficients = torch.cholesky_solve(
            residuals[start:start + batch_size, :, None],
            torch.linalg.cholesky(system),
        ).squeeze(-1)
        delta[start:start + batch_size] = (
            ((coefficients * gate) @ reduced.T) @ basis.T
        ).float()
    return delta, projector.shape[1], rank


def edit_model(args, pipeline):
    block_count = len(pipeline.transformer.transformer_blocks)
    layers = parse_layers(args.layers)
    if layers[-1] >= block_count:
        raise ValueError(f"Layer index exceeds {block_count - 1}")
    names = [f"transformer_blocks.{layer}{SUFFIX}" for layer in layers]
    modules = dict(pipeline.transformer.named_modules())
    positions = token_positions(
        pipeline.tokenizer, args.targets + args.anchors + args.retain,
        args.max_sequence_length,
    )

    print("Tracing anchors...", flush=True)
    anchor_trace = trace_concepts(pipeline, args.anchors, positions, names, args, "output")

    retain = {name: [] for name in names}
    print(f"Tracing {len(args.retain)} retain prompts...", flush=True)
    for text in args.retain:
        record = trace_concepts(pipeline, [text], positions, names, args, "input")
        for name in names:
            retain[name].append(record[text][name]["input"])
    retain = {name: torch.cat(values, dim=1) for name, values in retain.items()}

    output, stats = {}, {}
    for name in names:
        print(f"Editing {name}...", flush=True)
        target = trace_concepts(pipeline, args.targets, positions, [name], args, "block")
        keys = torch.cat([target[text][name]["input"] for text in args.targets], dim=1)
        residual = torch.cat([
            anchor_trace[anchor][name]["output"] - target[text][name]["output"]
            for text, anchor in zip(args.targets, args.anchors)
        ], dim=1)
        gates = torch.cat([target[text][name]["gate"] for text in args.targets], dim=1)
        weight = modules[name].weight.detach().float()
        delta, editable_dim, rank = target_svd_update(
            weight, keys, residual, gates, args.update_lambda,
            retain[name].to(weight.device), args.threshold, args.energy_fraction,
        )
        with torch.no_grad():
            modules[name].weight.copy_((weight + delta).to(modules[name].weight.dtype))
        stored = modules[name].weight.detach().float() - weight
        keys, residual, gates = keys.to(weight), residual.to(weight), gates.to(weight)
        output[name + ".weight"] = modules[name].weight.detach().cpu().contiguous()
        stats[name] = {
            "target_samples": keys.shape[1],
            "editable_dim": editable_dim,
            "selected_directions": rank,
            "relative_update": (stored.norm() / weight.norm()).item(),
            "fit_mse": (gates * (stored @ keys) - residual).square().mean().item(),
            "retain_relative_change": (
                (stored @ retain[name].to(weight)).norm()
                / (weight @ retain[name].to(weight)).norm()
            ).item(),
        }
    return output, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sd_ckpt", required=True)
    parser.add_argument("--target_concepts", required=True)
    parser.add_argument("--anchor_concepts", required=True)
    parser.add_argument("--retain_path")
    parser.add_argument("--heads", default="concept")
    parser.add_argument("--save_path", required=True)
    parser.add_argument("--file_name", required=True)
    parser.add_argument("--layers", default="0-4")
    parser.add_argument("--threshold", type=float, default=1e-5)
    parser.add_argument("--update_lambda", type=float, default=1.0)
    parser.add_argument("--energy_fraction", type=float, default=0.9)
    parser.add_argument("--trace_num_steps", type=int, default=4)
    parser.add_argument("--trace_seed", type=int, default=0)
    parser.add_argument("--edit_steps", default="1")
    parser.add_argument("--trace_resolution", type=int, default=512)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    args.targets = [text.strip() for text in args.target_concepts.split(",")]
    args.anchors = [text.strip() for text in args.anchor_concepts.split(",")]
    if len(args.anchors) == 1:
        args.anchors *= len(args.targets)
    if len(args.anchors) != len(args.targets):
        parser.error("Supply one shared anchor or one anchor per target")
    args.edit_steps = parse_edit_steps(args.edit_steps, args.trace_num_steps)

    retain = []
    if args.retain_path:
        frame = pd.read_csv(args.retain_path)
        for head in args.heads.split(","):
            retain.extend(frame[head.strip()].dropna().astype(str))
        retain = list(dict.fromkeys(
            text.strip() for text in retain
            if not any(re.search(rf"\b{re.escape(target)}\b", text, re.I)
                       for target in args.targets)
        ))
    args.retain = retain or [""]

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipeline = Flux2KleinPipeline.from_pretrained(
        args.sd_ckpt,
        torch_dtype=torch.bfloat16,
        local_files_only=Path(args.sd_ckpt).is_dir(),
    ).to(args.device)
    pipeline.set_progress_bar_config(disable=True)
    output, stats = edit_model(args, pipeline)

    path = Path(args.save_path)
    path.mkdir(parents=True, exist_ok=True)
    save_file(output, str(path / f"{args.file_name}.safetensors"))
    (path / f"{args.file_name}.json").write_text(json.dumps({
        "method": "mlp_target_svd",
        "sd_ckpt": args.sd_ckpt,
        "targets": args.targets,
        "anchors": args.anchors,
        "retain_texts": args.retain,
        "selected_layers": parse_layers(args.layers),
        "token_scope": "concept",
        "alignment_target": "block",
        "loss_reduction": "mean",
        "threshold": args.threshold,
        "update_lambda": args.update_lambda,
        "energy_fraction": args.energy_fraction,
        "trace_num_steps": args.trace_num_steps,
        "trace_seed": args.trace_seed,
        "edit_steps": args.edit_steps,
        "trace_resolution": args.trace_resolution,
        "max_sequence_length": args.max_sequence_length,
        "edit_stats": stats,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
