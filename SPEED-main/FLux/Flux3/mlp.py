import os
import json
import math
import re
import time
import torch
import argparse
import numpy as np
import pandas as pd
import diffusers
from safetensors.torch import save_file
from diffusers import ModularPipeline
from diffusers.utils import logging as diffusers_logging

DEFAULT_MAX_SEQUENCE_LENGTH = 4096


def _require_flux3_diffusers():
    required = ("Flux3DistilledModularPipeline", "Flux3Transformer2DModel")
    missing = [name for name in required if not hasattr(diffusers, name)]
    if missing:
        raise RuntimeError(
            "The installed diffusers package does not include the Flux3 classes "
            f"{', '.join(missing)} (installed version: {diffusers.__version__}). "
            "Install the Flux3-compatible revision with:\n"
            "python -m pip install -r "
            f"{os.path.join(os.path.dirname(os.path.abspath(__file__)), 'requirements-diffusers.txt')}"
        )


def _last_semantic_token(processor, concept, max_sequence_length):
    """Select the last concept token using the text encoder's actual template."""
    if not concept:
        return 0
    wrapped = processor.apply_chat_template(
        [{"role": "user", "content": concept}],
        tokenize=False,
        add_generation_prompt=True,
    )
    start = wrapped.find(concept)
    if start < 0:
        raise RuntimeError(
            f"Concept {concept!r} is missing from the wrapped prompt {wrapped!r}"
        )
    end = start + len(concept)
    encoded = processor.tokenizer(
        wrapped, truncation=True, max_length=max_sequence_length,
        return_offsets_mapping=True,
    )
    overlapping = [
        index for index, (offset_start, offset_end) in enumerate(encoded["offset_mapping"])
        if offset_end > start and offset_start < end
    ]
    if not overlapping or encoded["offset_mapping"][overlapping[-1]][1] < end:
        raise RuntimeError(
            f"Concept {concept!r} is missing or truncated at max_sequence_length="
            f"{max_sequence_length}"
        )
    return overlapping[-1]


@torch.no_grad()
def _trace_concepts(
    pipeline,
    concepts,
    token_indices,
    module_names,
    *,
    capture_output=False,
    capture_block_context=False,
    forward,
):
    """Trace one token at each denoising step for the requested modules.

    The default captures a module's first input, which is the feature used as
    the key for the edited MLP projection.  ``capture_output`` instead records
    the module's output; the anchor path uses this for complete text-mode
    blocks, while target and retain paths continue to use MLP inputs.
    ``capture_block_context`` also records the target block's output and
    actual modulation gate during the same forward pass as its MLP keys.
    """
    if capture_output and capture_block_context:
        raise ValueError("Block context capture requires MLP input tracing")
    module_lookup = dict(pipeline.transformer.named_modules())
    traced_concepts = {}

    for concept in dict.fromkeys(concepts):
        selected_token_indices = token_indices[concept]
        traces = {name: [] for name in module_names}
        handles = []
        if capture_block_context:
            for name in module_names:
                traces[name + ".block_output"] = []
                traces[name + ".gate"] = []
        try:
            for name in module_names:
                if capture_output:
                    def hook(_module, _inputs, output, module_name=name):
                        selected = output[:, selected_token_indices, :]
                        traces[module_name].append(
                            selected.reshape(-1, selected.shape[-1]).float().cpu()
                        )
                else:
                    def hook(_module, inputs, module_name=name):
                        selected = inputs[0][:, selected_token_indices, :]
                        traces[module_name].append(
                            selected.reshape(-1, selected.shape[-1]).float().cpu()
                        )

                if capture_output:
                    handles.append(module_lookup[name].register_forward_hook(hook))
                else:
                    handles.append(module_lookup[name].register_forward_pre_hook(hook))
            if capture_block_context:
                for name in module_names:
                    block = module_lookup[name.rsplit(".ff.linear_out", 1)[0]]

                    def before_block(_module, inputs, kwargs, module_name=name):
                        modulation = kwargs.get("temb_mod")
                        if modulation is None:
                            modulation = inputs[1]
                        gate = modulation.chunk(3, dim=-1)[2]
                        if gate.ndim == 2:
                            gate = gate[:, None, :]
                        # Diffusers materializes modulation per sequence token;
                        # wrappers may keep a single broadcast position.
                        gate = (gate.expand(-1, len(selected_token_indices), -1)
                                if gate.shape[1] == 1 else gate[:, selected_token_indices, :])
                        traces[module_name + ".gate"].append(
                            gate.reshape(-1, gate.shape[-1]).float().cpu()
                        )

                    def after_block(_module, _inputs, output, module_name=name):
                        selected = output[:, selected_token_indices, :]
                        traces[module_name + ".block_output"].append(
                            selected.reshape(-1, selected.shape[-1]).float().cpu()
                        )

                    handles.append(block.register_forward_pre_hook(before_block, with_kwargs=True))
                    handles.append(block.register_forward_hook(after_block))
            forward(concept, module_names)
        finally:
            for handle in handles:
                handle.remove()
        traced_concepts[concept] = {
            name: torch.cat(samples, dim=0).T.contiguous()
            for name, samples in traces.items()
        }
    return traced_concepts


class _TextBranchTracer:
    """Cache each encoding once; replay only text blocks at the real flow-map times.

    Text-mode blocks self-attend without image inputs. Their modulation depends
    on target_timestep for flow-map models, so retain all scheduler time samples.
    No image latents, image blocks, joint blocks or VAE are needed here.
    """

    def __init__(self, pipeline, args, device, max_sequence_length):
        self.pipeline = pipeline
        self.transformer = pipeline.transformer
        self.device = device
        self.max_sequence_length = max_sequence_length
        self.encodings = {}
        scheduler = pipeline.scheduler
        scheduler.set_timesteps(sigmas=np.linspace(1., 1. / args.trace_num_steps, args.trace_num_steps), device=device)
        timesteps = scheduler.timesteps
        self.target_timesteps = torch.cat((timesteps[1:], torch.zeros_like(timesteps[:1]))) / 1000

    @torch.no_grad()
    def _encode(self, concept):
        from diffusers.modular_pipelines.flux3.encoders import Flux3DistilledTextEncoderStep
        from diffusers.modular_pipelines.flux3.before_denoise import Flux3TextRoPEInputsStep

        embeds = Flux3DistilledTextEncoderStep._get_qwen3_vl_prompt_embeds(
            self.pipeline.text_encoder, self.pipeline.tokenizer, concept,
            device=self.device, max_sequence_length=self.max_sequence_length,
        ).to(dtype=self.transformer.dtype)
        txt_ids = Flux3TextRoPEInputsStep._prepare_text_ids(embeds).to(self.device)
        hidden = self.transformer.context_embedder(embeds)
        rotary = self.transformer.pos_embed(txt_ids)
        return hidden, rotary

    @torch.no_grad()
    def __call__(self, concept, module_names):
        if concept not in self.encodings:
            self.encodings[concept] = self._encode(concept)
        hidden, rotary = self.encodings[concept]
        transformer = self.transformer
        # Stop at the last requested text block; never execute the image/joint path.
        end = max(int(name.split(".")[1]) for name in module_names) + 1
        zero = torch.zeros(1, device=self.device, dtype=hidden.dtype)
        zero_temb = transformer.timestep_embedder(transformer.time_proj(zero).to(hidden.dtype))[:, None, :]
        for next_time in self.target_timesteps:
            temb = zero_temb
            if transformer.config.flow_map:
                next_time = next_time.reshape(1).to(dtype=hidden.dtype)
                target = transformer.target_timestep_embedder(transformer.time_proj(next_time * 1000).to(hidden.dtype))
                temb = temb + target[:, None, :]
            modulation = transformer.early_stream_modulations["txt"](
                torch.nn.functional.silu(temb).expand(-1, hidden.shape[1], -1)
            )
            current = hidden
            for block in transformer.txt_mode_blocks[:end]:
                current = block(current, modulation, rotary)


@torch.no_grad()
def _mean_concept_block_update(weight, concept_keys, concept_residuals, concept_gates,
                               retain_inputs, update_lambda, retain_threshold, ignore_gate=False):
    """SPEED-style mean normal equations, with the original gated Block objective.

    For output row j and concept i: X_ij = projected_keys_i * gate_ij.
    Accumulate Sxx_j = mean_i(X_ij X_ij.T), Srx_j = mean_i(residual_ij X_ij.T).
    The mean is over concepts; timesteps are summed as before. Use an orthonormal
    feature-span basis to avoid allocating a 9216 x 9216 system per output row.
    Concatenation below builds only that basis, not the least-squares objective.
    """
    if not math.isfinite(update_lambda) or update_lambda <= 0:
        raise ValueError("update_lambda must be finite and positive")
    if not math.isfinite(retain_threshold) or retain_threshold < 0:
        raise ValueError("threshold must be finite and non-negative")
    count = len(concept_keys)
    if not count or len(concept_residuals) != count or len(concept_gates) != count or retain_inputs.shape[1] == 0:
        raise ValueError("Provide aligned, nonempty concept pairs and retain inputs")
    device = weight.device
    keys = [key.to(device=device, dtype=torch.float32) for key in concept_keys]
    residuals = [value.to(device=device, dtype=torch.float32) for value in concept_residuals]
    gates = [value.to(device=device, dtype=torch.float32) for value in concept_gates]
    for key, residual, gate in zip(keys, residuals, gates):
        if key.shape[0] != weight.shape[1] or key.shape[1] == 0 or residual.shape != gate.shape or residual.shape != (weight.shape[0], key.shape[1]):
            raise ValueError("Incompatible concept key, residual or gate shapes")
    if retain_threshold == 0:
        return torch.zeros_like(weight, dtype=torch.float32)
    retain = retain_inputs.to(device=device, dtype=torch.float32) / math.sqrt(retain_inputs.shape[1])
    vectors, singular, _ = torch.linalg.svd(retain, full_matrices=False)
    protected = vectors[:, singular.square() >= retain_threshold]
    if protected.shape[1] == weight.shape[1]:
        raise RuntimeError("Retain constraints leave no editable directions")
    projected = [key - protected @ (protected.T @ key) for key in keys]
    basis, _ = torch.linalg.qr(torch.cat(projected, dim=1), mode="reduced")
    coordinates = [basis.T @ key for key in projected]
    dimension = basis.shape[1]
    delta = torch.empty_like(weight, dtype=torch.float32)
    row_batch = max(1, min(64, (128 * 1024**2) // (3 * 4 * dimension**2)))
    for start in range(0, weight.shape[0], row_batch):
        stop = min(start + row_batch, weight.shape[0])
        sum_target_target = torch.zeros(stop - start, dimension, dimension, device=device)
        sum_residual_target = torch.zeros(stop - start, dimension, device=device)
        for key, residual, gate in zip(coordinates, residuals, gates):
            design = key.unsqueeze(0).expand(stop - start, -1, -1)
            if not ignore_gate:
                design = design * gate[start:stop, None, :]
            sum_target_target.add_(design @ design.transpose(1, 2))
            sum_residual_target.add_((design * residual[start:stop, None, :]).sum(dim=2))
        sum_target_target.div_(count)
        sum_residual_target.div_(count)
        sum_target_target.diagonal(dim1=-2, dim2=-1).add_(update_lambda)
        coefficients = torch.linalg.solve(sum_target_target, sum_residual_target.unsqueeze(-1)).squeeze(-1)
        delta[start:stop] = coefficients @ basis.T
    # Remove floating-point leakage into protected directions after basis solves.
    delta -= (delta @ protected) @ protected.T
    if not torch.isfinite(delta).all():
        raise RuntimeError("The mean-statistics update contains non-finite values")
    return delta


@torch.no_grad()
def _gated_block_update(weight, keys, block_residual, gates, retain_inputs,
                        update_lambda, retain_threshold, pair_count=1, ignore_gate=False):
    """Minimize ||G * (delta K) - (anchor_block - target_block)||² / pairs
    + lambda ||delta||², restricted to the retain covariance's low eigenspace.

    Each output row has a different gated design. Solve in sample space in
    batches, without dividing by gates or forming a 9216-square covariance.
    Timesteps are summed and concept pairs averaged, matching the old scale.
    With ignore_gate=True the experimental solve uses delta K directly.
    """
    if not math.isfinite(update_lambda) or update_lambda <= 0:
        raise ValueError("update_lambda must be finite and positive")
    if not math.isfinite(retain_threshold) or retain_threshold < 0:
        raise ValueError("threshold must be finite and non-negative")
    if pair_count < 1 or keys.shape[1] == 0 or retain_inputs.shape[1] == 0:
        raise ValueError("Target pairs, samples and retain inputs must be non-empty")
    device = weight.device
    keys = keys.to(device=device, dtype=torch.float32) / math.sqrt(pair_count)
    residual = block_residual.to(device=device, dtype=torch.float32) / math.sqrt(pair_count)
    gates = gates.to(device=device, dtype=torch.float32)
    retain = retain_inputs.to(device=device, dtype=torch.float32)
    retain = retain / math.sqrt(retain.shape[1])
    if keys.shape[0] != weight.shape[1] or residual.shape != gates.shape or residual.shape != (weight.shape[0], keys.shape[1]):
        raise ValueError(f"Incompatible shapes: weight={tuple(weight.shape)}, keys={tuple(keys.shape)}, "
                         f"residual={tuple(residual.shape)}, gates={tuple(gates.shape)}")
    if retain_threshold == 0:
        return torch.zeros_like(weight, dtype=torch.float32)
    basis, singular, _ = torch.linalg.svd(retain, full_matrices=False)
    protected = basis[:, singular.square() >= retain_threshold]
    if protected.shape[1] == weight.shape[1]:
        raise RuntimeError("Retain constraints leave no editable directions")
    projected = keys - protected @ (protected.T @ keys)
    gram = projected.T @ projected
    if ignore_gate:
        system = gram + update_lambda * torch.eye(gram.shape[0], device=device)
        delta = torch.linalg.solve(system, residual.T).T @ projected.T
    else:
        delta = torch.empty_like(weight, dtype=torch.float32)
        # Keep the batched N x N systems bounded as concepts x steps grows.
        row_batch = max(1, min(64, (128 * 1024**2) // (3 * 4 * gram.shape[0]**2)))
        for start in range(0, weight.shape[0], row_batch):
            gate = gates[start:start + row_batch]
            system = gram.unsqueeze(0) * gate.unsqueeze(2)
            system.mul_(gate.unsqueeze(1))
            system.diagonal(dim1=-2, dim2=-1).add_(update_lambda)
            coefficients = torch.linalg.solve(system, residual[start:start + row_batch].unsqueeze(-1)).squeeze(-1)
            delta[start:start + row_batch] = (coefficients * gate) @ projected.T
    if not torch.isfinite(delta).all():
        raise RuntimeError("The gated block update contains non-finite values")
    return delta


@torch.no_grad()
def edit_model(args, pipeline, target_concepts, anchor_concepts, retain_texts, device="cuda:0", max_sequence_length=DEFAULT_MAX_SEQUENCE_LENGTH):
    ignore_gate = getattr(args, "ignore_gate", False)
    nudity_branch = getattr(args, "nudity_branch", False)
    blocks = pipeline.transformer.txt_mode_blocks
    start = getattr(args, "layer_start", len(blocks) - 1)
    end = getattr(args, "layer_end", None)
    end = start + 1 if end is None else end
    if not 0 <= start < end <= len(blocks):
        raise ValueError(f"Expected 0 <= layer_start < layer_end <= {len(blocks)}")
    if not target_concepts or len(target_concepts) != len(anchor_concepts):
        raise ValueError("Provide one paired anchor per target")
    if any(not concept.strip() for concept in target_concepts) or len(set(target_concepts)) != len(target_concepts):
        raise ValueError("Target concepts must be non-empty and unique")
    if nudity_branch and (target_concepts != ["nudity"] or anchor_concepts != [""]):
        raise ValueError("--nudity_branch requires target 'nudity' and an empty anchor")
    retain_texts = list(dict.fromkeys(retain_texts))
    edit_modules = [
        (f"txt_mode_blocks.{index}.ff.linear_out", blocks[index].ff.linear_out)
        for index in range(start, end)
    ]
    module_names = [name for name, _ in edit_modules]
    block_names = [name.rsplit(".ff.linear_out", 1)[0] for name in module_names]
    concept_token_indices = {
        concept: [_last_semantic_token(pipeline.tokenizer, concept, max_sequence_length)]
        for concept in dict.fromkeys(target_concepts + anchor_concepts + retain_texts)
    }
    if nudity_branch:
        null_index = (
            concept_token_indices["nudity"][0]
            if args.null_anchor_position == "target" else 0
        )
        concept_token_indices[""] = [null_index]

    forward = _TextBranchTracer(pipeline, args, device, max_sequence_length)

    def trace(concepts, names, **kwargs):
        return _trace_concepts(pipeline, concepts, concept_token_indices, names,
                               forward=forward, **kwargs)

    print("Collecting original anchors/retain (text branch)...", flush=True)
    anchor_block_traces = trace(anchor_concepts, block_names, capture_output=True)
    retain_inputs_by_module = {name: [] for name in module_names}
    for concept in retain_texts:
        retained = trace([concept], module_names)[concept]
        for name in module_names:
            retain_inputs_by_module[name].append(retained[name])
    for name in module_names:
        if not retain_inputs_by_module[name]:
            raise RuntimeError(f"No retain trace for {name}")
        retain_inputs_by_module[name] = torch.cat(retain_inputs_by_module[name], dim=1)
    edit_dict = {}
    args.edit_stats = {}
    print(f"Editing {len(edit_modules)} layers: mean concept statistics...", flush=True)
    for module_name, module in edit_modules:
        target_traces = trace(target_concepts, [module_name], capture_block_context=True)
        block_name = module_name.rsplit(".ff.linear_out", 1)[0]
        keys = [target_traces[c][module_name] for c in target_concepts]
        current = [target_traces[c][module_name + ".block_output"] for c in target_concepts]
        gates = [target_traces[c][module_name + ".gate"] for c in target_concepts]
        desired = [anchor_block_traces[c][block_name] for c in anchor_concepts]
        residuals = [anchor - target for anchor, target in zip(desired, current)]
        weight_before = module.weight.detach().float().clone()
        retain_inputs = retain_inputs_by_module.pop(module_name)
        delta = _mean_concept_block_update(
            weight_before, keys, residuals, gates, retain_inputs,
            args.update_lambda, args.threshold, ignore_gate=ignore_gate,
        )
        module.weight.copy_((weight_before + delta).to(module.weight.dtype))
        edit_dict[module_name + ".weight"] = module.weight.detach().to(device="cpu", copy=True).contiguous()
        applied = module.weight.float() - weight_before
        changes = [(applied @ key.to(applied.device)).cpu() for key in keys]
        fitted = [change if ignore_gate else gate * change
                  for change, gate in zip(changes, gates)]
        fit_errors = [residual - change for residual, change in zip(residuals, fitted)]

        def mse(values):
            return sum(value.square().sum().item() for value in values) / sum(value.numel() for value in values)

        stats = {
            "ignore_gate": ignore_gate,
            "fit_mse_after": mse(fit_errors),
            "block_mse_before": mse(residuals),
            "relative_weight_update": (applied.norm() / weight_before.norm().clamp_min(1e-12)).item(),
            "target_samples": sum(key.shape[1] for key in keys),
            "retain_samples": retain_inputs.shape[1],
        }
        if nudity_branch:
            stats["null_anchor_position"] = args.null_anchor_position
        args.edit_stats[module_name] = stats
        print(json.dumps({"module": module_name, **stats}), flush=True)
        del delta, applied, weight_before, retain_inputs
    return edit_dict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sd_ckpt", "--model_id", dest="sd_ckpt", help="Diffusers model directory or Hub ID", type=str, default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights", "flux-3-image-klein-diffusers"))
    parser.add_argument("--save_path", type=str, default=None)
    parser.add_argument("--file_name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--target_concepts", type=str, required=True)
    parser.add_argument("--anchor_concepts", type=str, required=True)
    parser.add_argument("--retain_path", type=str, default=None)
    parser.add_argument("--heads", type=str, default="concept")
    parser.add_argument("--layer_start", type=int, default=4, help="First text block (zero-based); default edits only block 4")
    parser.add_argument("--layer_end", type=int, default=None, help="Exclusive; defaults to layer_start + 1")
    parser.add_argument("--threshold", type=float, default=1e-2)
    parser.add_argument("--trace_num_steps", type=int, default=16)
    parser.add_argument("--nudity_branch", action="store_true",
                        help="Use the nudity text-branch edit with a position-selectable empty anchor")
    parser.add_argument("--null_anchor_position", choices=["target", "zero"], default="target",
                        help="Position used for the empty nudity anchor; target aligns Flux3 positions, zero preserves the old convention")
    parser.add_argument("--update_lambda", type=float, default=1)
    parser.add_argument("--ignore_gate", action="store_true",
                        help="Experimental: ignore the gate only in the weight-update objective")
    parser.add_argument("--max_sequence_length", type=int, default=DEFAULT_MAX_SEQUENCE_LENGTH)
    args = parser.parse_args()
    diffusers_logging.set_verbosity_error()
    _require_flux3_diffusers()

    target_concepts = [con.strip() for con in args.target_concepts.split(",")]
    if any(not concept for concept in target_concepts) or len(set(target_concepts)) != len(target_concepts):
        raise ValueError("Provide non-empty, unique target concepts separated by commas")
    file_suffix = "_".join(target_concepts[:5]) + f"_{len(target_concepts)}-mlp3-blockdelta-l{args.layer_start}-{args.layer_end or args.layer_start + 1}"
    if args.ignore_gate:
        file_suffix += "-nogate"
    anchor_concepts = [x.strip() for x in args.anchor_concepts.split(",")]
    if len(anchor_concepts) == 1:
        anchor_concepts = anchor_concepts * len(target_concepts)
        if anchor_concepts[0] == "":
            file_suffix += "-to_null"
        else:
            file_suffix += f"-to_{anchor_concepts[0]}"
    else:
        if len(target_concepts) != len(anchor_concepts):
            raise ValueError("Provide one shared anchor or one anchor per target")
        file_suffix += f'-to_{anchor_concepts[0]}_etc'

    retain_texts = []
    if args.retain_path is not None:
        df = pd.read_csv(args.retain_path)
        for head in args.heads.split(','):
            retain_texts += df[head.strip()].dropna().astype(str).unique().tolist()
    else:
        retain_texts.append("")
    retain_texts = [
        text for text in retain_texts
        if not any(
            re.search(r"\b" + re.escape(concept.lower()) + r"\b", str(text).lower())
            for concept in target_concepts
        )
    ] or [""]

    pipeline = ModularPipeline.from_pretrained(args.sd_ckpt)
    blocks = pipeline.blocks
    # Activation collection needs neither prompt expansion nor VAE processing.
    for name in ("prompt_upsampler", "vae_encoder", "decode"):
        blocks.sub_blocks.pop(name, None)
    pipeline = type(pipeline)(blocks=blocks, pretrained_model_name_or_path=args.sd_ckpt)
    pipeline.load_components(names=["transformer", "text_encoder", "tokenizer"], dtype=torch.bfloat16)
    pipeline.to(args.device)
    pipeline.set_progress_bar_config(disable=True)
    edit_dict = edit_model(
        args=args,
        pipeline=pipeline,
        target_concepts=target_concepts,
        anchor_concepts=anchor_concepts,
        retain_texts=retain_texts,
        device=args.device,
        max_sequence_length=args.max_sequence_length,
    )

    save_path = args.save_path or "logs/checkpoints"
    file_name = args.file_name or f"{time.strftime('%Y%m%d-%H%M%S')}-{file_suffix}"
    os.makedirs(save_path, exist_ok=True)
    objective = ("delta_W * key = anchor_block - target_block; gate ignored in solve"
                 if args.ignore_gate else "gate * delta_W * key = anchor_block - target_block")
    save_file(edit_dict, os.path.join(save_path, f"{file_name}.safetensors"),
              metadata={"objective": objective, "ignore_gate": str(args.ignore_gate).lower()})

    with open(os.path.join(save_path, f"{file_name}.json"), "w", encoding="utf-8") as stream:
        json.dump({"objective": objective,
                   "args": vars(args), "targets": target_concepts, "anchors": anchor_concepts,
                   "retain_count": len(retain_texts)}, stream, ensure_ascii=False, indent=2)
