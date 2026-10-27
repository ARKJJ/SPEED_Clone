import os, re
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
import time
import torch
import argparse
import pandas as pd
from safetensors.torch import save_file
from diffusers.utils import logging as diffusers_logging
from diffusers import Flux2KleinPipeline

FLUX2_MLP_SUFFIX = ".ff_context.linear_out"

def _trace_concepts(pipeline, concepts, token_indices, module_names, args, device, max_sequence_length):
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

        with torch.no_grad():
            pipeline(
                prompt=[concept],
                generator=torch.Generator(device=device).manual_seed(args.trace_seed),
                num_inference_steps=args.trace_num_steps,
                height=args.trace_resolution,
                width=args.trace_resolution,
                max_sequence_length=max_sequence_length,
                output_type="latent",
            )
        for handle in handles:
            handle.remove()

        compact = {}
        for name, record in traces.items():
            inputs = torch.stack(record["inputs"], dim=0)
            compact[name] = {"inputs": inputs.reshape(-1, inputs.shape[-1]).T}
        traced_concepts[concept] = compact
    return traced_concepts


def _closed_form_update(sum_target_anchor, sum_target_target, weight, update_lambda, retain_inputs, retain_threshold=1e-1):
    retain_inputs = retain_inputs.to(device=sum_target_target.device, dtype=sum_target_target.dtype)
    covariance = retain_inputs @ retain_inputs.T / retain_inputs.shape[1]
    U, S, _ = torch.linalg.svd(covariance, full_matrices=False)
    null_basis = U[:, S < retain_threshold]
    eye = torch.eye(sum_target_target.shape[0], device=sum_target_target.device, dtype=sum_target_target.dtype)
    projector = null_basis @ null_basis.T
    system = sum_target_target @ projector + update_lambda * eye
    residual_projection = weight @ (sum_target_anchor - sum_target_target) @ projector
    delta = torch.linalg.solve(system.T, residual_projection.T).T
    return delta


def edit_model(args, pipeline, target_concepts, anchor_concepts, retain_texts, device="cuda:0", max_sequence_length=512,):
    edit_modules = [
        (name, module)
        for name, module in pipeline.transformer.named_modules()
        if name.endswith(FLUX2_MLP_SUFFIX)
    ]
    module_names = [name for name, _ in edit_modules]
    grouped_modules = {}
    for module_name, module in edit_modules:
        layer_index = int(module_name.split(".")[1])
        grouped_modules.setdefault(layer_index, []).append((module_name, module))

    non_empty_concepts = [
        concept
        for concept in dict.fromkeys(target_concepts + anchor_concepts + retain_texts)
        if concept != ""
    ]
    concept_token_indices = {}
    for concept in non_empty_concepts:
        text = pipeline.tokenizer.apply_chat_template(
            [{"role": "user", "content": concept}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        suffix_text = text.split(concept, 1)[1]
        suffix_length = int(pipeline.tokenizer(
            suffix_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).attention_mask[0].sum().item())
        token_index = int(pipeline.tokenizer(
            text,
            padding="max_length",
            max_length=max_sequence_length,
            truncation=True,
            return_tensors="pt",
        ).attention_mask[0].sum().item()) - suffix_length - 1
        concept_token_indices[concept] = [token_index]

    target_token_indices = {
        concept: concept_token_indices[concept]
        for concept in target_concepts
    }
    anchor_token_indices = {
        concept: [0] if concept == "" else concept_token_indices[concept]
        for concept in anchor_concepts
    }
    retain_token_indices = {
        concept: [0] if concept == "" else concept_token_indices[concept]
        for concept in retain_texts
    }

    trace_start = time.perf_counter()
    print("Tracing anchor concepts...", flush=True)
    anchor_base_traces = _trace_concepts(pipeline, anchor_concepts, anchor_token_indices, module_names, args, device, max_sequence_length)
    print(f"Tracing anchor concepts finished in {time.perf_counter() - trace_start:.1f}s", flush=True)

    retain_inputs_by_module = {module_name: [] for module_name in module_names}
    retain_start = time.perf_counter()
    print(f"Tracing {len(retain_texts)} retain concepts...", flush=True)
    for concept in retain_texts:
        retain_trace = _trace_concepts(pipeline, [concept], retain_token_indices, module_names, args, device, max_sequence_length).get(concept)
        if retain_trace is None:
            continue
        for module_name in module_names:
            retain_inputs_by_module[module_name].append(
                retain_trace[module_name]["inputs"]
            )
    for module_name in module_names:
        if not retain_inputs_by_module[module_name]:
            raise RuntimeError(f"No retain trace for {module_name}")
        retain_inputs_by_module[module_name] = torch.cat(retain_inputs_by_module[module_name], dim=1)
    print(f"Tracing retain concepts finished in {time.perf_counter() - retain_start:.1f}s", flush=True)

    edit_dict = {}
    edit_start = time.perf_counter()
    print(f"Editing {len(grouped_modules)} layers...", flush=True)
    for _layer_index, layer_modules in sorted(grouped_modules.items()):
        layer_module_names = [module_name for module_name, _module in layer_modules]
        print(f"  Tracing target concepts for layer {_layer_index}...", flush=True)
        layer_target_traces = _trace_concepts(pipeline, target_concepts, target_token_indices, layer_module_names, args, device, max_sequence_length)
        print(f"  Editing layer {_layer_index}...", flush=True)
        for module_name, module in layer_modules:
            target_inputs, anchor_inputs = [], []
            for concept, anchor_concept in zip(target_concepts, anchor_concepts):
                concept_trace = layer_target_traces.get(concept)
                target_inputs.append(concept_trace[module_name]["inputs"])
                anchor_inputs.append(anchor_base_traces[anchor_concept][module_name]["inputs"])

            sum_target_target = torch.stack([target @ target.T for target in target_inputs]).mean(0)
            sum_target_anchor = torch.stack([anchor @ target.T for target, anchor in zip(target_inputs, anchor_inputs)]).mean(0)
            retain_inputs = retain_inputs_by_module[module_name]

            weight_before = module.weight.float()
            delta = _closed_form_update(
                sum_target_anchor,
                sum_target_target,
                weight_before,
                args.update_lambda,
                retain_inputs.to(module.weight.device, torch.float32),
                args.threshold,
            )
            module.weight = torch.nn.Parameter(weight_before.add(delta).to(module.weight.dtype))
            edit_dict[module_name + ".weight"] = module.weight.detach().clone()

    print(f"Editing finished in {time.perf_counter() - edit_start:.1f}s", flush=True)
    return edit_dict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sd_ckpt", help="base version for FLUX", type=str, default="black-forest-labs/FLUX.2-klein-4B")
    parser.add_argument("--save_path", type=str, default=None)
    parser.add_argument("--file_name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--target_concepts", type=str, required=True)
    parser.add_argument("--anchor_concepts", type=str, required=True)
    parser.add_argument("--retain_path", type=str, default=None)
    parser.add_argument("--heads", type=str, default=None)
    parser.add_argument("--threshold", type=float, default=1e-2)
    parser.add_argument("--trace_num_steps", type=int, default=4)
    parser.add_argument("--trace_seed", type=int, default=0)
    parser.add_argument("--trace_resolution", type=int, default=512)
    parser.add_argument("--update_lambda", type=float, default=1)
    args = parser.parse_args()
    diffusers_logging.set_verbosity_error()

    target_concepts = [con.strip() for con in args.target_concepts.split(",")]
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

    pipeline = Flux2KleinPipeline.from_pretrained(args.sd_ckpt, torch_dtype=torch.bfloat16).to(args.device)
    pipeline.vae.enable_slicing()
    pipeline.vae.enable_tiling()
    pipeline.set_progress_bar_config(disable=True)
    edit_dict = edit_model(
        args=args,
        pipeline=pipeline,
        target_concepts=target_concepts,
        anchor_concepts=anchor_concepts,
        retain_texts=retain_texts,
        device=args.device,
        max_sequence_length=512,
    )

    save_path = args.save_path or "logs/checkpoints"
    file_name = args.file_name or f"{time.strftime('%Y%m%d-%H%M%S')}-{file_suffix}"
    os.makedirs(save_path, exist_ok=True)
    save_file(edit_dict, os.path.join(save_path, f"{file_name}.safetensors"))
