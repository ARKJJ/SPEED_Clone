#!/usr/bin/env python3
"""Measure edited-token MSE before/after an mlp_svd checkpoint.

For each requested text-block layer, the full sampling trajectory is run with
``--total_timesteps`` steps, but only the first denoising step is recorded.  The
measured feature is the output of the edited
``transformer_blocks.i.ff_context.linear_out`` projection at the selected
text token:

    y_i = linear_out_i(k_i)

The same token index, prompt, seed, resolution, total step count and first
timestep are used before and after loading the checkpoint.  Prompts can be
supplied as a CSV with ``id,text,concept`` columns, or as comma-separated bare
names via ``--target_concepts``.  ``--token_scope`` selects either the last
token of the prompt text inside the chat template (``content_last``) or the
last token of the full chat-templated sequence (``sequence_last``).
"""
import argparse
import csv
import json
import math
from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline
from safetensors.torch import load_file

# Keep this probe usable with checkpoints/scripts produced by older versions of
# ``mlp_svd.py``.  The module path used to expose (or omit) the layer suffix as
# a module-level constant, but the Flux.2 Klein module name is part of the
# pipeline architecture and does not need to be imported from the editor.
SUFFIX = ".ff_context.linear_out"
from mlp_svd import parse_layers, token_positions


@torch.no_grad()
def load_checkpoint(pipeline, checkpoint_path):
    modules = dict(pipeline.transformer.named_modules())
    state = load_file(checkpoint_path, device="cpu")
    loaded = 0
    for key, value in state.items():
        module_name, _, parameter = key.removeprefix("transformer.").rpartition(".")
        if module_name not in modules:
            raise KeyError(f"Checkpoint module {module_name!r} is missing from the pipeline")
        target = getattr(modules[module_name], parameter)
        target.copy_(value.to(device=target.device, dtype=target.dtype))
        loaded += 1
    return loaded


def selected_token_text(tokenizer, text, index, max_length):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False,
    )
    token_id = tokenizer(
        prompt, padding="max_length", max_length=max_length,
        truncation=True, return_tensors="pt",
    ).input_ids[0, index]
    return tokenizer.decode([int(token_id)], skip_special_tokens=False)


def prompt_csv_records(path):
    records = []
    with open(path, newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "text" not in reader.fieldnames:
            raise ValueError(f"{path} must contain a 'text' column")
        for row in reader:
            text = (row.get("text") or "").strip()
            if not text:
                continue
            records.append({
                "id": (row.get("id") or "").strip(),
                "text": text,
                "concept": (row.get("concept") or "").strip() or text,
            })
    if not records:
        raise ValueError(f"No prompts found in {path}")
    return records


def sequence_last_positions(tokenizer, texts, max_length):
    positions = {}
    for text in dict.fromkeys(texts):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        total = tokenizer(
            prompt, padding="max_length", max_length=max_length,
            truncation=True, return_tensors="pt",
        ).attention_mask.sum().item()
        if total <= 0:
            raise ValueError(f"Empty chat-templated prompt for {text!r}")
        positions[text] = [int(total) - 1]
    return positions


@torch.no_grad()
def trace_linear_outputs(pipeline, concepts, positions, layers, args):
    modules = dict(pipeline.transformer.named_modules())
    result = {}

    for concept in dict.fromkeys(concepts):
        indices = positions[concept]
        records = {layer: [] for layer in layers}
        handles = []
        step = 1

        def end_step(_pipeline, index, _timestep, inputs):
            nonlocal step
            step = index + 2
            return inputs

        for layer in layers:
            linear = modules[f"transformer_blocks.{layer}{SUFFIX}"]

            def capture_output(_module, _inputs, output, layer=layer):
                if step == 1:
                    text = output[0] if isinstance(output, tuple) else output
                    records[layer].append(
                        text[:, indices, :].detach().float().cpu()
                    )

            handles.append(linear.register_forward_hook(capture_output))

        try:
            pipeline(
                prompt=[concept],
                generator=torch.Generator(device=args.device).manual_seed(args.trace_seed),
                num_inference_steps=args.total_timesteps,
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
        for layer in layers:
            values = records[layer]
            if not values:
                raise RuntimeError(
                    f"No first-step linear_out trace for concept={concept!r}, "
                    f"layer={layer}"
                )
            result[concept][layer] = torch.cat(values, dim=0)
    return result


def matched_mse(before, after):
    if before.shape != after.shape:
        raise ValueError(f"Trace shape mismatch: {tuple(before.shape)} vs {tuple(after.shape)}")
    delta = after.float() - before.float()
    mse = delta.square().mean().item()
    reference = before.float().square().mean().item()
    return {
        "mse": mse,
        "rmse": math.sqrt(mse),
        "relative_mse": mse / reference if reference > 0 else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sd_ckpt", required=True)
    parser.add_argument("--edit_ckpt", required=True)
    parser.add_argument("--target_concepts", default="")
    parser.add_argument("--prompt_csv")
    parser.add_argument(
        "--token_scope", choices=["content_last", "sequence_last"],
        default="content_last",
    )
    parser.add_argument("--population", default="targets")
    parser.add_argument("--layers", default="0-4")
    parser.add_argument("--total_timesteps", type=int, default=4)
    parser.add_argument("--trace_seed", type=int, default=0)
    parser.add_argument("--trace_resolution", type=int, default=512)
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    if args.prompt_csv:
        records = prompt_csv_records(args.prompt_csv)
    else:
        texts = [
            text.strip()
            for text in args.target_concepts.split(",")
            if text.strip()
        ]
        if not texts:
            parser.error("Supply --prompt_csv or non-empty --target_concepts")
        records = [
            {"id": "", "text": text, "concept": text}
            for text in texts
        ]

    targets = list(dict.fromkeys(record["text"] for record in records))
    concepts = list(dict.fromkeys(record["concept"] for record in records))
    layers = parse_layers(args.layers)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    pipeline = Flux2KleinPipeline.from_pretrained(
        args.sd_ckpt,
        torch_dtype=torch.bfloat16,
        local_files_only=Path(args.sd_ckpt).is_dir(),
    ).to(args.device)
    pipeline.set_progress_bar_config(disable=True)

    if args.token_scope == "sequence_last":
        positions = sequence_last_positions(
            pipeline.tokenizer, targets, args.max_sequence_length
        )
    else:
        positions = token_positions(
            pipeline.tokenizer, targets, args.max_sequence_length
        )
    print(
        f"MSE layers: {layers} ({len(layers)} layers); "
        f"capturing step 1 of {args.total_timesteps}",
        flush=True,
    )
    print(
        f"Tracing {len(targets)} unique prompts / {len(concepts)} concepts "
        f"with token scope {args.token_scope} before edit...",
        flush=True,
    )
    before = trace_linear_outputs(pipeline, targets, positions, layers, args)

    print(f"Loading checkpoint {args.edit_ckpt}...", flush=True)
    loaded = load_checkpoint(pipeline, args.edit_ckpt)
    print(f"Loaded {loaded} checkpoint tensors; tracing after edit...", flush=True)
    after = trace_linear_outputs(pipeline, targets, positions, layers, args)

    selected_tokens = {
        text: {
            "index": positions[text][0],
            "text": selected_token_text(
                pipeline.tokenizer, text, positions[text][0],
                args.max_sequence_length,
            ),
        }
        for text in targets
    }

    per_prompt = []
    for record in records:
        text = record["text"]
        entry = {
            "id": record["id"],
            "text": text,
            "concept": record["concept"],
            "layers": {},
        }
        for layer in layers:
            entry["layers"][str(layer)] = matched_mse(
                before[text][layer],
                after[text][layer],
            )
        per_prompt.append(entry)

    per_concept = {}
    for concept in concepts:
        rows = [entry for entry in per_prompt if entry["concept"] == concept]
        per_concept[concept] = {}
        for layer in layers:
            values = [row["layers"][str(layer)]["mse"] for row in rows]
            relative = [
                row["layers"][str(layer)]["relative_mse"] for row in rows
                if row["layers"][str(layer)]["relative_mse"] is not None
            ]
            per_concept[concept][str(layer)] = {
                "mse": sum(values) / len(values),
                "relative_mse": sum(relative) / len(relative) if relative else None,
                "num_prompts": len(rows),
            }

    mean = {}
    for layer in layers:
        prompt_values = [
            entry["layers"][str(layer)]["mse"] for entry in per_prompt
        ]
        concept_values = [
            per_concept[concept][str(layer)]["mse"] for concept in concepts
        ]
        mean[str(layer)] = {
            "mse": sum(prompt_values) / len(prompt_values),
            "concept_mse": sum(concept_values) / len(concept_values),
            "num_prompts": len(prompt_values),
            "num_concepts": len(concept_values),
        }

    all_values = [
        entry["layers"][str(layer)]["mse"]
        for entry in per_prompt
        for layer in layers
    ]
    all_concept_values = [
        per_concept[concept][str(layer)]["mse"]
        for concept in concepts
        for layer in layers
    ]
    report = {
        "method": "linear_out_token_mse_before_after_edit",
        "population": args.population,
        "token_scope": args.token_scope,
        "prompt_csv": args.prompt_csv,
        "sd_ckpt": args.sd_ckpt,
        "edit_ckpt": args.edit_ckpt,
        "targets": targets,
        "num_prompts": len(records),
        "num_concepts": len(concepts),
        "layers": layers,
        "num_layers": len(layers),
        "captured_step": 1,
        "total_timesteps": args.total_timesteps,
        "trace_seed": args.trace_seed,
        "trace_resolution": args.trace_resolution,
        "max_sequence_length": args.max_sequence_length,
        "measured_feature": "transformer_blocks.i.ff_context.linear_out output y_i(k_i)",
        "selected_tokens": selected_tokens,
        "mean": mean,
        "overall_mse": sum(all_values) / len(all_values),
        "overall_concept_mse": sum(all_concept_values) / len(all_concept_values),
        "per_concept": per_concept,
        "per_prompt": per_prompt,
    }

    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote linear_out token MSE report to {output}")


if __name__ == "__main__":
    main()
