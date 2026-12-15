#!/usr/bin/env python3
"""Flux2 MLP-SVD editing with SPEED's IPF and DPA retain refinement."""
import argparse
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from diffusers import Flux2KleinPipeline
from safetensors.torch import save_file

try:
    from .mlp_svd import parse_edit_steps, parse_layers, token_positions
except ImportError:
    from mlp_svd import parse_edit_steps, parse_layers, token_positions


SUFFIX = ".ff_context.linear_out"
AUGMENT_CHUNK_SIZE = 128


def text_mlp_gate(inputs, kwargs):
    """Return c_gate_mlp across diffusers' packed and legacy block signatures."""
    modulation = next(
        (
            kwargs[name]
            for name in ("temb_mod_params_txt", "temb_mod_txt")
            if kwargs.get(name) is not None
        ),
        None,
    )
    if modulation is None and len(inputs) > 3:
        modulation = inputs[3]
    if isinstance(modulation, (tuple, list)) and len(modulation) == 2:
        modulation = modulation[1]
    if isinstance(modulation, (tuple, list)) and len(modulation) == 3:
        return modulation[2]
    if isinstance(modulation, torch.Tensor) and modulation.shape[-1] % 6 == 0:
        return modulation.chunk(6, dim=-1)[5]
    raise RuntimeError(
        "Cannot locate text MLP modulation; expected temb_mod_params_txt "
        "(legacy tuple) or temb_mod_txt (packed tensor)"
    )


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
                    gate = text_mlp_gate(inputs, kwargs)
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
def erase_only_update(weight, target_inputs, residuals, gates, update_lambda):
    """Fit target/anchor pairs without retain constraints for the IPF score."""
    keys = target_inputs.to(device=weight.device, dtype=torch.float32)
    residuals = residuals.to(device=weight.device, dtype=torch.float32)
    gates = gates.to(device=weight.device, dtype=torch.float32)
    if keys.shape[0] != weight.shape[1] or residuals.shape != gates.shape:
        raise ValueError("Incompatible erase-only update tensor shapes")
    if residuals.shape[1] != keys.shape[1]:
        raise ValueError("Target inputs, residuals and gates must share sample columns")
    if update_lambda <= 0 or not math.isfinite(update_lambda):
        raise ValueError("update_lambda must be finite and positive")

    sample_gram = keys.T @ keys
    sample_gram.diagonal().add_(update_lambda)
    factor, info = torch.linalg.cholesky_ex(sample_gram)
    if (info != 0).any():
        solution = torch.linalg.solve(sample_gram, keys.T)
    else:
        solution = torch.cholesky_solve(keys.T, factor)
    return (gates * residuals) @ solution


@torch.no_grad()
def least_changing_direction(weight):
    """Return the right-singular direction along which a linear layer changes least."""
    _, _, right = torch.linalg.svd(
        weight.to(dtype=torch.float32), full_matrices=False
    )
    return right[-1:].T.contiguous()


@torch.no_grad()
def refine_retain_inputs(weight, target_inputs, residuals, gates, retain_inputs,
                         args):
    """Apply SPEED IPF + DPA to traced retain features for one MLP layer."""
    retain_inputs = retain_inputs.to(device=weight.device, dtype=torch.float32)
    erase_weight = erase_only_update(
        weight, target_inputs, residuals, gates, args.update_lambda
    )
    influence = (erase_weight @ retain_inputs).square().sum(dim=0).sqrt()

    if args.disable_filter:
        filtered = retain_inputs
        ipf_kept = retain_inputs.shape[1]
    else:
        keep = influence > influence.mean()
        if not keep.any():
            keep.fill_(True)
        filtered = retain_inputs[:, keep]
        ipf_kept = filtered.shape[1]

    if args.aug_num == 0:
        return filtered, {
            "raw_retain_features": retain_inputs.shape[1],
            "ipf_kept_features": ipf_kept,
            "dpa_candidate_features": 0,
            "dpa_kept_features": 0,
            "refined_retain_features": filtered.shape[1],
        }

    direction = least_changing_direction(weight)
    augmented = []
    candidate_count = 0
    for start in range(0, filtered.shape[1], AUGMENT_CHUNK_SIZE):
        chunk = filtered[:, start:start + AUGMENT_CHUNK_SIZE]
        candidates, influence = [], []
        for _ in range(args.aug_num):
            noise = torch.randn(
                chunk.shape[0],
                chunk.shape[1],
                dtype=torch.float32,
                device=weight.device,
            )
            perturbed = chunk + direction @ (direction.T @ noise)
            candidates.append(perturbed)
            influence.append((erase_weight @ perturbed).norm(dim=0))
        candidates = torch.cat(candidates, dim=1)
        influence = torch.cat(influence)
        candidate_count += candidates.shape[1]
        keep = influence > influence.mean()
        if not keep.any():
            keep.fill_(True)
        augmented.append(candidates[:, keep])
    augmented = torch.cat(augmented, dim=1)
    refined = torch.cat([filtered, augmented], dim=1)
    return refined, {
        "raw_retain_features": retain_inputs.shape[1],
        "ipf_kept_features": ipf_kept,
        "dpa_candidate_features": candidate_count,
        "dpa_kept_features": augmented.shape[1],
        "refined_retain_features": refined.shape[1],
    }


@torch.no_grad()
def target_svd_update(weight, target_inputs, residuals, gates, update_lambda,
                      retain_inputs, threshold, energy_fraction):
    retain = retain_inputs.to(weight)
    vectors, values, _ = torch.linalg.svd(
        retain @ retain.T / retain.shape[1], full_matrices=False
    )
    projector = vectors[:, values < threshold].double()
    if projector.shape[1] == 0:
        raise RuntimeError("Retain constraints leave no editable directions")
    projected = projector @ (projector.T @ target_inputs.to(weight).double())

    basis, singular, _ = torch.linalg.svd(projected, full_matrices=False)
    valid = singular > torch.finfo(singular.dtype).eps * max(projected.shape) * singular[0]
    basis, singular = basis[:, valid], singular[valid]
    if singular.numel() == 0:
        raise RuntimeError("Projected target features have no nonzero directions")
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
    permutation = torch.randperm(next(iter(retain.values())).shape[1])
    retain = {name: values[:, permutation] for name, values in retain.items()}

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
        refined_retain, refinement_stats = refine_retain_inputs(
            weight, keys, residual, gates, retain[name], args
        )
        delta, editable_dim, rank = target_svd_update(
            weight, keys, residual, gates, args.update_lambda,
            refined_retain, args.threshold, args.energy_fraction,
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
            **refinement_stats,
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
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--edit_steps", default="all")
    parser.add_argument("--trace_resolution", type=int, default=512)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--aug_num", type=int, default=10)
    parser.add_argument("--disable_filter", action="store_true")
    args = parser.parse_args()

    args.targets = [text.strip() for text in args.target_concepts.split(",")]
    args.anchors = [text.strip() for text in args.anchor_concepts.split(",")]
    if len(args.anchors) == 1:
        args.anchors *= len(args.targets)
    if len(args.anchors) != len(args.targets):
        parser.error("Supply one shared anchor or one anchor per target")
    if args.aug_num < 0:
        parser.error("aug_num must be nonnegative")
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

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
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
        "variant": "mlp_svd_ipf_dpa",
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
        "prior_refinement": {
            "ipf_enabled": not args.disable_filter,
            "dpa_enabled": args.aug_num > 0,
            "aug_num": args.aug_num,
            "seed": args.seed,
            "dpa_rank": 1,
            "prior_unit": "traced linear_out input features",
            "ipf_threshold": "mean erase-only output shift",
            "dpa_threshold": "mean augmented erase-only output shift per 128-feature chunk",
            "dpa_basis": "smallest nonzero right-singular directions of rectangular linear_out",
            "formula_scope": "SPEED IPF/DPA mechanism adapted to MLP-SVD, not a term-by-term official equation match",
        },
        "edit_stats": stats,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
