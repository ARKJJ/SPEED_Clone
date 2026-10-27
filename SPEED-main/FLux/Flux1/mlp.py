import json
import os, re
from functools import partial
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import time
import torch
import argparse
import pandas as pd
from safetensors.torch import save_file
from diffusers import DiffusionPipeline
FLUX1_MLP_SUFFIX = ".ff_context.net.2"

def _trace_concepts(pipeline, concepts, token_indices, module_names, args, device, max_sequence_length, on_concept_trace=None):
    module_lookup = dict(pipeline.transformer.named_modules())
    traced_concepts = {}
    for concept in dict.fromkeys(concepts):
        selected_token_indices = token_indices.get(concept)
        if not selected_token_indices:
            continue

        traces = {name: {"inputs": []} for name in module_names}
        handles = []
        for name in module_names:
            module = module_lookup[name]

            def pre_hook(_module, inputs, module_name=name):
                selected_inputs = inputs[0][:, selected_token_indices, :]
                traces[module_name]["inputs"].append(selected_inputs.detach().float())

            handles.append(module.register_forward_pre_hook(pre_hook))

        generator = torch.Generator(device=device).manual_seed(args.trace_seed)
        with torch.no_grad():
            pipeline(
                prompt=concept,
                generator=generator,
                num_inference_steps=args.trace_num_steps,
                guidance_scale=3.5,
                height=args.trace_resolution,
                width=args.trace_resolution,
                max_sequence_length=max_sequence_length,
                output_type="latent",
                )
        for handle in handles:
            handle.remove()

        compact = {}
        for name, record in traces.items():
            input_steps = torch.stack(record["inputs"], dim=0)
            compact[name] = {
                "inputs": input_steps[:, 0, :, :].reshape(-1, input_steps.shape[-1]).T,
            }
        if on_concept_trace is None:
            traced_concepts[concept] = compact
        else:
            on_concept_trace(concept, compact)
        for record in traces.values():
            record["inputs"].clear()
    return traced_concepts

def _closed_form_update(sum_target_anchor, sum_target_target, weight, update_lambda, retain_second_moment, retain_count, retain_threshold=1e-1):
    covariance = retain_second_moment.to(device=sum_target_target.device, dtype=sum_target_target.dtype) / retain_count
    U, S, _ = torch.linalg.svd(covariance, full_matrices=False)
    eye = torch.eye(sum_target_target.shape[0], device=sum_target_target.device, dtype=sum_target_target.dtype)
    null_basis = U[:, S < retain_threshold]
    if null_basis.shape[1] == 0:
        projector =eye
    else:
        projector = null_basis @ null_basis.T
    system = sum_target_target @ projector + update_lambda * eye
    residual_projection = weight @ (sum_target_anchor - sum_target_target) @ projector
    delta = torch.linalg.solve(system.T, residual_projection.T).T
    return delta


def _product_summary(product):
    return {
        "shape": list(product.shape),
        "product_norm": float(product.norm().item()),
        "max_abs": float(product.abs().max().item()),
    }


def edit_model(
    args,
    pipeline,
    target_concepts,
    anchor_concepts,
    retain_texts,
    device="cuda:0",
    max_sequence_length=512,
    return_diagnostics=False,
):
    edit_modules = []
    for layer_index, block in enumerate(pipeline.transformer.transformer_blocks):
        name = f"transformer_blocks.{layer_index}{FLUX1_MLP_SUFFIX}"
        module = block.ff_context.net[2]
        edit_modules.append((name, module))

    module_names = [name for name, _ in edit_modules]
    grouped_modules = {
        layer_index: [edit_module]
        for layer_index, edit_module in enumerate(edit_modules)
    }

    non_empty_concepts = [concept for concept in dict.fromkeys(target_concepts + anchor_concepts + retain_texts) if concept]
    concept_semantic_token_counts = {}
    concept_semantic_token_indices = {}
    for concept in non_empty_concepts:
        token_inputs = pipeline.tokenizer_2(
            concept,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_tensors="pt",
        )
        valid_token_count = int(token_inputs.attention_mask[0].sum().item())
        concept_semantic_token_counts[concept] = valid_token_count - 1
        concept_semantic_token_indices[concept] = list(range(valid_token_count - 1))

    target_token_indices = {}
    anchor_aligned_token_counts = {concept: 0 for concept in anchor_concepts}
    for target_concept, anchor_concept in zip(target_concepts, anchor_concepts):
        target_semantic_token_count = concept_semantic_token_counts.get(target_concept, 0)
        anchor_semantic_token_count = concept_semantic_token_counts.get(anchor_concept, 0)
        aligned_token_count = max(
            target_semantic_token_count,
            anchor_semantic_token_count,
        )
        aligned_token_indices = list(range(aligned_token_count))
        target_token_indices[target_concept] = aligned_token_indices
        anchor_aligned_token_counts[anchor_concept] = max(
            anchor_aligned_token_counts[anchor_concept],
            aligned_token_count,
        )

    anchor_token_indices = {
        concept: list(range(anchor_aligned_token_counts[concept]))
        for concept in anchor_concepts
    }
    retain_token_indices = {
        concept: (
            concept_semantic_token_indices[concept]
            if concept
            else list(range(1, max_sequence_length))
        )
        for concept in retain_texts
    }

    trace_concepts = partial(_trace_concepts, pipeline, args=args, device=device, max_sequence_length=max_sequence_length)
    anchor_base_traces = trace_concepts(anchor_concepts, anchor_token_indices, module_names)

    retain_second_moment_by_module = {module_name: None for module_name in module_names}
    retain_count_by_module = {module_name: 0 for module_name in module_names}

    def accumulate_retain_trace(_concept, concept_trace):
        for module_name in module_names:
            retain_inputs = concept_trace[module_name]["inputs"]
            retain_matrix = retain_inputs @ retain_inputs.T
            if retain_second_moment_by_module[module_name] is None:
                retain_second_moment_by_module[module_name] = retain_matrix
            else:
                retain_second_moment_by_module[module_name].add_(retain_matrix)
            retain_count_by_module[module_name] += 1
            del retain_inputs

    trace_concepts(retain_texts, retain_token_indices, module_names, on_concept_trace=accumulate_retain_trace)

    target_to_anchor = dict(zip(target_concepts, anchor_concepts))
    edit_dict = {}
    retain_update_products = {}
    retain_update_totals = {}
    for _layer_index, layer_modules in sorted(grouped_modules.items()):
        layer_module_names = [module_name for module_name, _module in layer_modules]
        target_second_moment_by_module = {module_name: None for module_name in layer_module_names}
        target_cross_moment_by_module = {module_name: None for module_name in layer_module_names}
        target_matrix_count_by_module = {module_name: 0 for module_name in layer_module_names}

        def accumulate_target_trace(concept, concept_trace):
            anchor_concept = target_to_anchor[concept]
            for module_name in layer_module_names:
                target_inputs = concept_trace[module_name]["inputs"]
                anchor_inputs = anchor_base_traces[anchor_concept][module_name]["inputs"][
                    :, :target_inputs.shape[1]
                ]

                target_matrix = target_inputs @ target_inputs.T
                cross_matrix = anchor_inputs @ target_inputs.T
                if target_second_moment_by_module[module_name] is None:
                    target_second_moment_by_module[module_name] = target_matrix
                    target_cross_moment_by_module[module_name] = cross_matrix
                else:
                    target_second_moment_by_module[module_name].add_(target_matrix)
                    target_cross_moment_by_module[module_name].add_(cross_matrix)
                target_matrix_count_by_module[module_name] += 1
                del target_inputs, anchor_inputs

        trace_concepts(target_concepts, target_token_indices, layer_module_names, on_concept_trace=accumulate_target_trace)
        for module_name, module in layer_modules:
            matrix_count = target_matrix_count_by_module[module_name]
            sum_target_target = target_second_moment_by_module[module_name] / matrix_count
            sum_target_anchor = target_cross_moment_by_module[module_name] / matrix_count

            weight_before = module.weight.float()
            delta = _closed_form_update(
                sum_target_anchor,
                sum_target_target,
                weight_before,
                args.update_lambda,
                retain_second_moment_by_module[module_name],
                retain_count_by_module[module_name],
                args.threshold,
            )

            retain_update_totals[module_name] = {
                "layer": _layer_index,
                "module": module_name,
                "delta_norm": float(delta.norm().item()),
                "weight_norm": float(weight_before.norm().item()),
                "relative_delta_norm": float(
                    (delta.norm() / weight_before.norm().clamp_min(torch.finfo(delta.dtype).eps)).item()
                ),
                "total_squared_norm": 0.0,
                "max_abs": 0.0,
                "total_token_count": 0,
                "output_dim": int(delta.shape[0]),
            }

            def accumulate_retain_update_product(concept, concept_trace):
                retain_inputs = concept_trace[module_name]["inputs"]
                product = delta @ retain_inputs
                retain_update_products.setdefault(concept, {})[module_name] = _product_summary(product)
                total = retain_update_totals[module_name]
                total["total_squared_norm"] += float(product.square().sum().item())
                total["max_abs"] = max(total["max_abs"], float(product.abs().max().item()))
                total["total_token_count"] += int(product.shape[1])
                del retain_inputs, product

            trace_concepts(
                retain_texts,
                retain_token_indices,
                layer_module_names,
                on_concept_trace=accumulate_retain_update_product,
            )
            module.weight = torch.nn.Parameter(weight_before.add(delta).to(module.weight.dtype))
            edit_dict[module_name + ".weight"] = module.weight.detach().clone()

    retain_update_diagnostics = {
        "per_retain_concept": retain_update_products,
        "all_retain_concepts": {},
    }
    for module_name, summary in retain_update_totals.items():
        summary = dict(summary)
        summary["product_norm"] = summary.pop("total_squared_norm") ** 0.5
        summary["product_shape"] = [
            summary["output_dim"],
            summary["total_token_count"],
        ]
        retain_update_diagnostics["all_retain_concepts"][module_name] = summary

    if return_diagnostics:
        return edit_dict, retain_update_diagnostics
    return edit_dict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sd_ckpt", help="base version for FLUX", type=str, default="black-forest-labs/FLUX.1-dev")
    parser.add_argument("--save_path", type=str, default=None)
    parser.add_argument("--file_name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--target_concepts", type=str, required=True)
    parser.add_argument("--anchor_concepts", type=str, required=True)
    parser.add_argument("--retain_path", type=str, default=None)
    parser.add_argument("--heads", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=1e-4)
    parser.add_argument("--trace_num_steps", type=int, default=10)
    parser.add_argument("--trace_seed", type=int, default=0)
    parser.add_argument("--trace_resolution", type=int, default=512)
    parser.add_argument("--update_lambda", type=float, default=0.1)
    args = parser.parse_args()

    target_concepts = [con.strip() for con in args.target_concepts.split(",")]
    if not target_concepts or any(concept == "" for concept in target_concepts):
        raise ValueError("--target_concepts must not contain empty concepts")
    anchor_concepts = args.anchor_concepts
    retain_path = args.retain_path

    file_suffix = "_".join(target_concepts[:5]) + f"_{len(target_concepts)}-mlp2"
    anchor_concepts = [x.strip() for x in anchor_concepts.split(",")]
    if len(anchor_concepts) == 1:
        anchor_concepts = anchor_concepts * len(target_concepts)
        if anchor_concepts[0] == "":
            file_suffix += "-to_null"
        else:
            file_suffix += f"-to_{anchor_concepts[0]}"
    else:
        assert len(target_concepts) == len(anchor_concepts)
        file_suffix += f'-to_{anchor_concepts[0]}_etc'

    retain_texts = []
    if retain_path is not None:
        assert retain_path.endswith('.csv')
        df = pd.read_csv(retain_path)
        for head in args.heads.split(','):
            retain_texts += df[head.strip()].unique().tolist()
    else:
        retain_texts.append("")
    retain_texts = [
        text for text in retain_texts
        if not any(re.search(r"\b" + re.escape(concept.lower()) + r"\b", text.lower()) for concept in target_concepts)
    ]

    pipeline = DiffusionPipeline.from_pretrained(args.sd_ckpt, torch_dtype=torch.bfloat16).to(args.device)
    pipeline.vae.enable_slicing()
    pipeline.vae.enable_tiling()

    save_path = args.save_path or "logs/checkpoints"
    file_name = args.file_name or f"{time.strftime('%Y%m%d-%H%M%S')}-{file_suffix}"
    os.makedirs(save_path, exist_ok=True)
    edit_dict, retain_update_diagnostics = edit_model(
        args,
        pipeline,
        target_concepts,
        anchor_concepts,
        retain_texts,
        args.device,
        512,
        return_diagnostics=True,
    )
    save_file(edit_dict, os.path.join(save_path, f"{file_name}.safetensors"))
    diagnostics_path = os.path.join(save_path, f"{file_name}-retain-update-diagnostics.json")
    with open(diagnostics_path, "w", encoding="utf-8") as handle:
        json.dump(retain_update_diagnostics, handle, indent=2)
    print(f"Saved retain update diagnostics to {diagnostics_path}")
