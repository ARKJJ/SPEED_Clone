#!/usr/bin/env python3
"""Flux2 MLP-SVD editing with sequential Double-Proxy target updates."""
import json
import math
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from safetensors.torch import save_file

try:
    from .mlp_svd import SUFFIX, parse_edit_steps, parse_layers, trace_concepts
except ImportError:
    from mlp_svd import SUFFIX, parse_edit_steps, parse_layers, trace_concepts


DIRECTION_EPS = 1e-12


def parse_replace_indices(value, original_count, total_count):
    """Parse DP's per-concept token selector for original or expanded concepts."""
    parts = value.split(";")
    if len(parts) == 1 and parts[0].strip().lower() == "all":
        return [None] * total_count
    if len(parts) == 1 and parts[0].strip().lower() == "last":
        return ["last"] * total_count
    indices = [
        None if not part.strip() or part.strip().lower() == "all"
        else [int(index.strip()) for index in part.split(",")]
        for part in parts
    ]
    if len(indices) != original_count:
        raise ValueError("replace_indices length must match original edit concepts")
    if total_count != original_count:
        raise ValueError("Explicit replace_indices require expand_prompts=false")
    if any(index < 0 for part in indices if part for index in part):
        raise ValueError("replace_indices must be non-negative")
    return indices


def content_token_indices(tokenizer, concept, max_sequence_length):
    """Return chat-template positions occupied by the concept text."""
    if not concept.strip():
        raise ValueError("DP-MLP requires nonempty concepts and retain texts")
    marker = "__flux2_content_position__"
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    wrapped = tokenizer.apply_chat_template(
        [{"role": "user", "content": concept}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    start = template.index(marker)
    if wrapped[start:start + len(concept)] != concept:
        raise ValueError("Unexpected Qwen chat template: cannot locate user content")
    stop = start + len(concept)
    offsets = tokenizer(
        wrapped, padding="max_length", truncation=True,
        max_length=max_sequence_length, return_offsets_mapping=True,
    )["offset_mapping"]
    indices = [index for index, (a, b) in enumerate(offsets) if a < stop and b > start]
    if not indices or offsets[indices[-1]][1] < stop:
        raise ValueError(
            f"Concept {concept!r} is truncated at max_sequence_length="
            f"{max_sequence_length}"
        )
    return indices


def build_positions(tokenizer, texts, max_sequence_length, selectors=None,
                    last_only=False):
    selector_by_text = (
        dict(zip(texts, selectors)) if selectors is not None else {}
    )
    positions = {}
    for text in dict.fromkeys(texts):
        indices = content_token_indices(tokenizer, text, max_sequence_length)
        selector = selector_by_text.get(text)
        if selector == "last" or last_only:
            indices = indices[-1:]
        elif selector is not None:
            if any(token < 0 or token >= len(indices) for token in selector):
                raise ValueError(f"Invalid content-token index for {text!r}")
            indices = [indices[token] for token in selector]
        positions[text] = indices
    return positions


def token_major_steps(matrix, steps, tokens):
    """Reorder step-major flattened columns to token-major, step-minor order."""
    shape = matrix.shape[:-1]
    return (
        matrix.reshape(*shape, steps, tokens)
        .transpose(-1, -2)
        .reshape(*shape, steps * tokens)
    )


def guide_proxy(target, guides):
    """Project target samples into the guide subspace."""
    if guides.shape[-1] == 1:
        return (
            guides[:, 0]
            if target.ndim == 1
            else guides[:, :1].expand(-1, target.shape[-1])
        )
    return guides @ torch.linalg.pinv(guides.T @ guides) @ guides.T @ target


def layer_samples(target_trace, guide_trace, targets, guides,
                  target_positions, guide_positions, name, steps):
    """Build concept -> token -> step ordered DP samples for one MLP layer."""
    guide_by_step = torch.cat(
        [
            guide_trace[guide][name]["output"].reshape(
                guide_trace[guide][name]["output"].shape[0],
                steps,
                len(guide_positions[guide]),
            )
            for guide in dict.fromkeys(guides)
        ],
        dim=2,
    )

    keys, residuals, gates = [], [], []
    for target in targets:
        tokens = len(target_positions[target])
        trace = target_trace[target][name]
        key = token_major_steps(trace["input"], steps, tokens)
        gate = token_major_steps(trace["gate"], steps, tokens)
        output = token_major_steps(trace["output"], steps, tokens).reshape(
            trace["output"].shape[0], tokens, steps
        )
        residual = torch.empty_like(output)
        for step in range(steps):
            residual[:, :, step] = (
                guide_proxy(output[:, :, step], guide_by_step[:, step, :])
                - output[:, :, step]
            )
        keys.append(key)
        residuals.append(residual.reshape(output.shape[0], -1))
        gates.append(gate)
    return (
        torch.cat(keys, dim=1),
        torch.cat(residuals, dim=1),
        torch.cat(gates, dim=1),
    )


def reorder_samples(keys, residuals, gates, order="forward"):
    """Reorder DP samples without changing their numerical objective."""
    if order == "forward":
        return keys, residuals, gates
    if order == "reverse":
        return (
            keys.flip(1),
            residuals.flip(1),
            gates.flip(1),
        )
    raise ValueError(f"Unsupported DP sample order: {order}")


@torch.no_grad()
def target_svd_dp_update(weight, target_inputs, residuals, gates, retain_inputs,
                         threshold, energy_fraction, update_mode="sequential",
                         update_lambda=1.0):
    """Apply sequential DP or joint gated updates in Target-SVD coordinates."""
    targets = target_inputs.to(device=weight.device, dtype=torch.float32)
    residuals = residuals.to(device=weight.device, dtype=torch.float32)
    gates = gates.to(device=weight.device, dtype=torch.float32)
    if targets.ndim != 2 or targets.shape[0] != weight.shape[1]:
        raise ValueError("Target input dimension does not match weight")
    if residuals.shape != (weight.shape[0], targets.shape[1]):
        raise ValueError("Residual shape does not match weight and target samples")
    if gates.shape != residuals.shape:
        raise ValueError("Gate shape must match residual shape")

    if threshold <= 0 or not math.isfinite(threshold):
        raise ValueError("threshold must be finite and positive")
    if update_mode not in ("sequential", "joint"):
        raise ValueError(f"Unsupported DP update mode: {update_mode}")

    if retain_inputs is None:
        projected = targets
        editable_dim = weight.shape[1]
        retain_samples = 0
    else:
        retain = retain_inputs.to(device=weight.device, dtype=torch.float32)
        if retain.ndim != 2 or retain.shape[0] != weight.shape[1]:
            raise ValueError("Retain input dimension does not match weight")
        # Factor the small sample Gram instead of materializing d x d covariance.
        sample_gram = retain.T @ retain / retain.shape[1]
        values, vectors = torch.linalg.eigh(sample_gram)
        excluded = values >= threshold
        excluded_basis = retain @ vectors[:, excluded]
        excluded_basis /= torch.sqrt(
            values[excluded] * retain.shape[1]
        ).clamp_min(DIRECTION_EPS)
        projected = targets - excluded_basis @ (
            excluded_basis.T @ targets
        )
        editable_dim = weight.shape[1] - excluded_basis.shape[1]
        retain_samples = retain.shape[1]
    if editable_dim == 0:
        raise RuntimeError("Retain constraints leave no editable directions")

    basis, singular, _ = torch.linalg.svd(projected, full_matrices=False)
    valid = singular > (
        torch.finfo(singular.dtype).eps
        * max(projected.shape)
        * singular[0]
    )
    basis, singular = basis[:, valid], singular[valid]
    if singular.numel() == 0:
        raise RuntimeError("Projected target features have no nonzero directions")
    energy = singular.square().cumsum(0) / singular.square().sum()
    if energy_fraction == 1:
        rank = singular.numel()
    else:
        cutoff = torch.tensor(
            energy_fraction, device=weight.device, dtype=energy.dtype
        )
        rank = int(torch.searchsorted(energy, cutoff).item()) + 1
    basis = basis[:, :rank]
    coordinates = (basis.T @ projected).double()
    coefficients = torch.zeros(
        weight.shape[0], rank, device=weight.device, dtype=torch.float64
    )
    skipped = 0
    if update_mode == "sequential":
        for sample in range(coordinates.shape[1]):
            coordinate = coordinates[:, sample]
            norm_sq = coordinate.square().sum()
            if norm_sq <= DIRECTION_EPS:
                skipped += 1
                continue
            gate = gates[:, sample].double()
            active = gate.abs() > DIRECTION_EPS
            if not active.any():
                skipped += 1
                continue
            required = torch.zeros_like(gate)
            current = coefficients @ coordinate
            required[active] = (
                residuals[active, sample].double()
                - gate[active] * current[active]
            ) / gate[active]
            coefficients.add_(
                required[:, None] @ coordinate[None, :] / norm_sq
            )
    else:
        if update_lambda <= 0 or not math.isfinite(update_lambda):
            raise ValueError("Joint update requires a finite positive lambda")
        rhs_all = (gates.double() * residuals.double()) @ coordinates.T
        batch_size = 32
        for start in range(0, weight.shape[0], batch_size):
            gate = gates[start:start + batch_size].double()
            weighted = coordinates.unsqueeze(0) * gate.square().unsqueeze(1)
            system = weighted @ coordinates.T
            system.diagonal(dim1=-2, dim2=-1).add_(
                update_lambda * coordinates.shape[1]
            )
            coefficients[start:start + batch_size] = torch.linalg.solve(
                system, rhs_all[start:start + batch_size, :, None]
            ).squeeze(-1)

    delta = (coefficients @ basis.double().T).float()
    fit = gates * (delta @ targets) - residuals
    return delta, {
        "update_mode": update_mode,
        "update_lambda": update_lambda,
        "lambda_reduction": "mean over samples" if update_mode == "joint" else "n/a",
        "editable_dim": int(editable_dim),
        "selected_directions": rank,
        "sequential_updates": int(coordinates.shape[1] - skipped),
        "skipped_samples": skipped,
        "retain_samples": retain_samples,
        "fit_mse": fit.square().mean().item(),
    }


def edit_model(args, pipeline):
    block_count = len(pipeline.transformer.transformer_blocks)
    layers = parse_layers(args.layers)
    if layers[-1] >= block_count:
        raise ValueError(f"Layer index exceeds {block_count - 1}")
    names = [f"transformer_blocks.{layer}{SUFFIX}" for layer in layers]
    modules = dict(pipeline.transformer.named_modules())
    target_positions = build_positions(
        pipeline.tokenizer, args.targets, args.max_sequence_length,
        selectors=args.replace_indices,
    )
    guide_positions = build_positions(
        pipeline.tokenizer, args.anchors, args.max_sequence_length,
    )
    retain_positions = build_positions(
        pipeline.tokenizer, args.retain, args.max_sequence_length,
        last_only=args.retain_token_scope == "last",
    )

    print("Tracing guides...", flush=True)
    guide_trace = trace_concepts(
        pipeline, args.anchors, guide_positions, names, args, "output"
    )

    retain_inputs = {}
    if args.retain:
        print(f"Tracing {len(args.retain)} retain prompts...", flush=True)
        retain_trace = trace_concepts(
            pipeline, args.retain, retain_positions, names, args, "input"
        )
        for name in names:
            retain_inputs[name] = torch.cat(
                [retain_trace[text][name]["input"] for text in args.retain],
                dim=1,
            )

    output, stats = {}, {}
    for name in names:
        print(f"Editing {name}...", flush=True)
        target_trace = trace_concepts(
            pipeline, args.targets, target_positions, [name], args, "block"
        )
        keys, residual, gates = layer_samples(
            target_trace, guide_trace, args.targets, args.anchors,
            target_positions, guide_positions, name, len(args.edit_steps),
        )
        keys, residual, gates = reorder_samples(
            keys, residual, gates, args.sample_order
        )
        weight = modules[name].weight.detach().float()
        delta, update_stats = target_svd_dp_update(
            weight, keys, residual, gates, retain_inputs.get(name),
            args.threshold, args.energy_fraction,
            update_mode=args.update_mode,
            update_lambda=args.update_lambda,
        )
        with torch.no_grad():
            modules[name].weight.copy_(
                (weight + delta).to(modules[name].weight.dtype)
            )
        stored = modules[name].weight.detach().float() - weight
        target_keys = keys.to(weight)
        target_residual = residual.to(weight)
        target_gates = gates.to(weight)
        output[name + ".weight"] = (
            modules[name].weight.detach().cpu().contiguous()
        )
        retained = retain_inputs.get(name)
        retain_change = 0.0
        if retained is not None:
            retained = retained.to(weight)
            retain_change = (
                (stored @ retained).norm()
                / (weight @ retained).norm()
            ).item()
        stats[name] = {
            "target_samples": keys.shape[1],
            "relative_update": (stored.norm() / weight.norm()).item(),
            "fit_mse": (
                target_gates * (stored @ target_keys) - target_residual
            ).square().mean().item(),
            "retain_relative_change": retain_change,
            **update_stats,
        }
    return output, stats


def main():
    try:
        from .DP import concept_inputs, edit_parser
    except ImportError:
        from DP import concept_inputs, edit_parser

    parser = edit_parser("DP-MLP")
    parser.add_argument(
        "--replace_indices", default="all",
        help='Target content tokens: "all", "last", or "0,1;all;1"',
    )
    parser.add_argument(
        "--retain_token_scope", choices=["all", "last"], default="all",
        help="Use all content tokens or only the final token of each retain text",
    )
    parser.add_argument("--layers", default="0-4")
    parser.add_argument("--threshold", type=float, default=1e-5)
    parser.add_argument("--energy_fraction", type=float, default=0.9)
    parser.add_argument("--trace_num_steps", type=int, default=4)
    parser.add_argument("--trace_seed", type=int, default=0)
    parser.add_argument("--edit_steps", default="all")
    parser.add_argument(
        "--sample_order", choices=["forward", "reverse"], default="forward"
    )
    parser.add_argument(
        "--update_mode", choices=["sequential", "joint"], default="sequential"
    )
    parser.add_argument("--update_lambda", type=float, default=1.0)
    parser.add_argument("--trace_resolution", type=int, default=512)
    args = parser.parse_args()

    original_count = len(args.edit_concepts.replace(";", ",").split(","))
    args.targets, args.anchors, args.retain = concept_inputs(args, parser)
    try:
        args.replace_indices = parse_replace_indices(
            args.replace_indices, original_count, len(args.targets)
        )
    except ValueError as error:
        parser.error(str(error))
    args.edit_steps = parse_edit_steps(args.edit_steps, args.trace_num_steps)
    if not 0 < args.energy_fraction <= 1:
        parser.error("energy_fraction must be in (0, 1]")
    if args.update_mode == "joint" and args.update_lambda <= 0:
        parser.error("update_lambda must be positive for joint mode")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipeline = Flux2KleinPipeline.from_pretrained(
        args.model_id,
        torch_dtype=getattr(torch, args.torch_dtype),
        local_files_only=Path(args.model_id).is_dir(),
    ).to(args.device)
    pipeline.set_progress_bar_config(disable=True)
    output, stats = edit_model(args, pipeline)

    path = Path(args.save_dir)
    path.mkdir(parents=True, exist_ok=True)
    save_path = path / f"{args.exp_name}.safetensors"
    if not all(torch.isfinite(value).all() for value in output.values()):
        raise RuntimeError("Non-finite DP-MLP weights; checkpoint was not saved")
    save_file(output, str(save_path))
    save_path.with_suffix(".json").write_text(json.dumps({
        "method": "DP_MLP",
        "variant": "dp_minnorm_mlp_svd",
        "sd_ckpt": args.model_id,
        "targets": args.targets,
        "anchors": args.anchors,
        "retain_texts": args.retain,
        "selected_layers": parse_layers(args.layers),
        "checkpoint_kind": "mlp_linear_out",
        "target_token_scope": args.replace_indices,
        "retain_token_scope": args.retain_token_scope,
        "token_order": "concept -> content token -> diffusion step",
        "alignment_target": "block",
        "threshold": args.threshold,
        "energy_fraction": args.energy_fraction,
        "trace_num_steps": args.trace_num_steps,
        "trace_seed": args.trace_seed,
        "edit_steps": args.edit_steps,
        "sample_order": args.sample_order,
        "update_mode": args.update_mode,
        "update_lambda": args.update_lambda,
        "trace_resolution": args.trace_resolution,
        "max_sequence_length": args.max_sequence_length,
        "dp": {
            "update": args.update_mode,
            "guide_projection": (
                "single guide direct, multiple guides subspace projection"
            ),
            "retain_nullspace": "MLP-SVD covariance threshold",
            "retain_projection_solver": "sample-space Gram eigh",
            "retain_trace": "base model over all selected diffusion steps",
            "direction_basis": "Target-SVD of projected target inputs",
            "compute_dtype": (
                "SVD/projection=float32, sequential recurrence=float64"
            ),
        },
        "edit_stats": stats,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved DP-MLP weights to {save_path}", flush=True)


if __name__ == "__main__":
    main()
