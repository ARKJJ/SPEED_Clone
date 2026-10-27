import argparse
import os
import re
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import pandas as pd
import torch
from diffusers import QwenImage21Pipeline
from diffusers.utils import logging as diffusers_logging
from safetensors.torch import save_file


MODEL_ID = "Qwen/Qwen-Image-2.1"
# Qwen21 text conditioning is step-independent and is present in the first
# cached prefill only.
DEFAULT_TRACE_NUM_STEPS = 1
TRANSFORMER_BLOCK_RE = re.compile(r"^transformer_blocks\.(\d+)\.img_mlp\.")


def _select_mlp_output_modules(transformer, layer_start=None, layer_end=None):
    modules = []
    for name, module in transformer.named_modules():
        match = TRANSFORMER_BLOCK_RE.match(name)
        if match is None or not name.endswith(".out"):
            continue
        if not hasattr(module, "weight") or module.weight is None:
            continue
        layer_index = int(match.group(1))
        if layer_start is not None and layer_index < layer_start:
            continue
        if layer_end is not None and layer_index >= layer_end:
            continue
        modules.append((layer_index, name, module))

    modules.sort(key=lambda item: (item[0], item[1]))
    if not modules:
        raise RuntimeError(
            "No Qwen-Image 2.1 image MLP output projections found. "
            "Expected names like transformer_blocks.<index>.img_mlp.out."
        )
    return modules


def _print_module_inventory(transformer):
    modules = _select_mlp_output_modules(transformer)
    print("Qwen-Image 2.1 candidate MLP output projections:")
    for layer_index, name, module in modules:
        print(f"  layer={layer_index:02d} name={name} weight={tuple(module.weight.shape)}")


def _as_int_list(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach().cpu().tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return [int(item) for item in value]


def _decode_token_sequence(tokenizer, token_ids):
    return [
        tokenizer.decode([int(token_id)], skip_special_tokens=False)
        for token_id in token_ids
    ]


def _find_last_semantic_index(
    tokenizer,
    pipeline,
    prompt,
    embedding_length,
    actual_input_ids,
    actual_attention_mask,
):
    if actual_input_ids is None:
        raise RuntimeError(
            "The actual Qwen tokenizer input was not captured; refusing to "
            f"guess a semantic token for {prompt!r}"
        )
    input_ids = list(actual_input_ids)
    attention_mask = (
        list(actual_attention_mask)
        if actual_attention_mask is not None
        else [1] * len(input_ids)
    )
    if len(input_ids) != len(attention_mask):
        raise RuntimeError("Qwen input_ids and attention_mask lengths differ")

    template = getattr(pipeline, "prompt_template_t2i", None)
    if template is None:
        raise RuntimeError(
            "Qwen pipeline has no prompt_template_t2i; refusing to "
            "reconstruct semantic-token positions"
        )
    template_text = template.format(str(prompt))
    if template_text.find(str(prompt)) < 0:
        raise RuntimeError(f"Prompt is absent from Qwen t2i template: {prompt!r}")

    prompt_start = template_text.find(str(prompt))
    suffix_text = template_text[prompt_start + len(str(prompt)) :]
    suffix_length = int(
        tokenizer(
            suffix_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).attention_mask[0].sum().item()
    )
    full_length = int(sum(attention_mask))
    full_prompt_index = full_length - suffix_length - 1
    if full_prompt_index < 0 or full_prompt_index >= full_length:
        raise RuntimeError(
            f"Could not identify the final semantic token for {prompt!r}: "
            f"full_length={full_length}, suffix_length={suffix_length}"
        )

    drop_idx = getattr(pipeline, "_drop_idx", None)
    if drop_idx is None:
        raise RuntimeError(
            "Qwen pipeline has no _drop_idx; refusing to map the "
            "post-encoder text position"
        )
    drop_idx = int(drop_idx)
    semantic_index = full_prompt_index - drop_idx
    if semantic_index < 0 or semantic_index >= embedding_length:
        raise RuntimeError(
            f"Mapped semantic index {semantic_index} is outside the "
            f"Transformer sequence length {embedding_length} for {prompt!r}; "
            f"full_prompt_index={full_prompt_index}, drop_idx={drop_idx}"
        )

    selected_token_id = input_ids[full_prompt_index]
    selected_token_text = tokenizer.decode(
        [selected_token_id],
        skip_special_tokens=False,
    )
    template_tokens = _decode_token_sequence(tokenizer, input_ids)
    post_drop_input_ids = input_ids[drop_idx:]
    post_drop_tokens = _decode_token_sequence(tokenizer, post_drop_input_ids)
    print(
        "[QwenImage21 token sequence] "
        f"prompt={prompt!r} "
        f"template_tokens={template_tokens}",
        flush=True,
    )
    print(
        "[QwenImage21 token sequence] "
        f"post_system_drop_text_tokens={post_drop_tokens}",
        flush=True,
    )
    print(
        "[QwenImage21 token trace] "
        f"prompt={prompt!r} "
        f"selected_token_index_in_template={full_prompt_index} "
        f"selected_token_index_after_system_drop={semantic_index} "
        f"selected_token_index_in_joint={semantic_index} "
        f"token_id={selected_token_id} "
        f"token_text={selected_token_text!r} "
        f"selected_text_token_after_system_drop="
        f"{post_drop_tokens[semantic_index]!r} "
        f"text_length={full_length} "
        f"joint_sequence_length={embedding_length} "
        f"system_drop_idx={drop_idx} "
        f"suffix_length={suffix_length}",
        flush=True,
    )
    return semantic_index


def _find_prompt_span_indices(
    tokenizer,
    pipeline,
    prompt,
    span_text,
    embedding_length,
    actual_input_ids,
    actual_attention_mask,
):
    if actual_input_ids is None:
        raise RuntimeError(
            "The actual Qwen tokenizer input was not captured; refusing to "
            f"guess token positions for {span_text!r} in {prompt!r}"
        )
    input_ids = list(actual_input_ids)
    attention_mask = (
        list(actual_attention_mask)
        if actual_attention_mask is not None
        else [1] * len(input_ids)
    )
    if len(input_ids) != len(attention_mask):
        raise RuntimeError("Qwen input_ids and attention_mask lengths differ")

    template = getattr(pipeline, "prompt_template_t2i", None)
    if template is None:
        raise RuntimeError("Qwen pipeline has no prompt_template_t2i")
    template_text = template.format(str(prompt))
    prompt_start = template_text.find(str(prompt))
    if prompt_start < 0:
        raise RuntimeError(f"Prompt is absent from Qwen t2i template: {prompt!r}")
    span_start = str(prompt).find(str(span_text))
    if span_start < 0:
        raise RuntimeError(
            f"Target span {span_text!r} is absent from prompt {prompt!r}"
        )

    before_text = template_text[: prompt_start + span_start]
    through_text = template_text[
        : prompt_start + span_start + len(str(span_text))
    ]
    start_full = int(
        tokenizer(
            before_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).attention_mask[0].sum().item()
    )
    end_full = int(
        tokenizer(
            through_text,
            add_special_tokens=False,
            return_tensors="pt",
        ).attention_mask[0].sum().item()
    )
    full_length = int(sum(attention_mask))
    drop_idx = getattr(pipeline, "_drop_idx", None)
    if drop_idx is None:
        raise RuntimeError("Qwen pipeline has no _drop_idx")
    drop_idx = int(drop_idx)

    # Prefix tokenization can merge across the character boundary, so use
    # the runtime sequence to find the longest matching target-token span.
    full_ids = [token_id for token_id, keep in zip(input_ids, attention_mask) if keep]
    span_ids = tokenizer(
        str(span_text),
        add_special_tokens=False,
        return_tensors="pt",
    ).input_ids[0].tolist()
    if not span_ids:
        raise RuntimeError(f"Target span {span_text!r} produced no tokens")

    candidates = []
    try:
        offset_result = tokenizer(
            template_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offsets = offset_result.offset_mapping[0].tolist()
        target_char_start = prompt_start + span_start
        target_char_end = target_char_start + len(str(span_text))
        offset_indices = [
            index
            for index, (offset_start, offset_end) in enumerate(offsets)
            if offset_end > target_char_start and offset_start < target_char_end
        ]
        if offset_indices:
            candidates.append((offset_indices[0], offset_indices[-1] + 1))
    except (AttributeError, KeyError, TypeError):
        pass
    for width in range(len(span_ids), 0, -1):
        needle = span_ids[:width]
        for index in range(max(0, start_full - 2), min(end_full, len(full_ids))):
            if full_ids[index : index + width] == needle:
                candidates.append((index, index + width))
        if candidates:
            break
    if not candidates:
        if 0 <= start_full < end_full <= len(full_ids):
            candidates.append((start_full, end_full))
        else:
            raise RuntimeError(
                f"Could not align target span {span_text!r} to runtime Qwen tokens "
                f"in {prompt!r}; span_ids={span_ids}, "
                f"start_full={start_full}, end_full={end_full}, "
                f"runtime_length={len(full_ids)}"
            )

    full_start_index, full_end_index = candidates[0]
    start_index = full_start_index - drop_idx
    end_index = full_end_index - drop_idx
    if start_index < 0 or end_index > embedding_length:
        raise RuntimeError(
            f"Mapped target span [{start_index}, {end_index}) is outside "
            f"Transformer sequence length {embedding_length}"
        )
    return start_index, end_index, full_start_index, full_end_index, full_ids


def _trace_prompt(pipeline, prompt, module_names, device, trace_num_steps):
    """Trace the final semantic text token from the cached prefill step."""
    module_lookup = dict(pipeline.transformer.named_modules())
    traces = {name: [] for name in module_names}
    captured = {name: False for name in module_names}
    handles = []
    semantic_index = None
    runtime_text_metadata = {}
    original_tokenizer = getattr(pipeline, "tokenizer", None)
    tokenizer_owner = pipeline
    if original_tokenizer is None:
        tokenizer_owner = getattr(pipeline, "processor", None)
        original_tokenizer = getattr(tokenizer_owner, "tokenizer", None)
    if original_tokenizer is None:
        raise RuntimeError("Qwen tokenizer is required for semantic-token tracing")

    class TokenizerCapture:
        def __call__(self, *args, **kwargs):
            kwargs = dict(kwargs)
            result = original_tokenizer(*args, **kwargs)
            if hasattr(result, "keys") and "input_ids" in result:
                runtime_text_metadata["input_ids"] = _as_int_list(
                    result["input_ids"]
                )
                runtime_text_metadata["attention_mask"] = _as_int_list(
                    result.get("attention_mask")
                )
            return result

        def __getattr__(self, name):
            return getattr(original_tokenizer, name)

    setattr(tokenizer_owner, "tokenizer", TokenizerCapture())

    for name in module_names:
        module = module_lookup[name]

        def pre_hook(_module, inputs, module_name=name):
            if not inputs:
                raise RuntimeError(f"Module {module_name} received no positional inputs")
            value = inputs[0]
            if value.ndim != 3:
                raise RuntimeError(
                    f"Expected {module_name} input with shape [batch, sequence, hidden], "
                    f"got {tuple(value.shape)}"
                )
            # With Qwen21 KV caching, only the first prefill contains text
            # positions. Later block calls contain target-image positions only.
            if captured[module_name]:
                return
            nonlocal semantic_index
            if semantic_index is None:
                actual_input_ids = runtime_text_metadata.get("input_ids")
                actual_attention_mask = runtime_text_metadata.get(
                    "attention_mask"
                )
                semantic_index = _find_last_semantic_index(
                    original_tokenizer,
                    pipeline,
                    prompt,
                    int(value.shape[1]),
                    actual_input_ids,
                    actual_attention_mask,
                )
            traces[module_name].append(
                value[:, semantic_index : semantic_index + 1, :]
                .detach()
                .to(device="cpu", dtype=torch.float32)
            )
            captured[module_name] = True

        handles.append(module.register_forward_pre_hook(pre_hook))

    try:
        generator = torch.Generator(device=device).manual_seed(0)
        with torch.no_grad():
            pipeline(
                prompt=prompt,
                generator=generator,
                num_inference_steps=trace_num_steps,
                height=512,
                width=512,
                use_kv_cache=True,
                output_type="latent",
            )
    finally:
        for handle in handles:
            handle.remove()
        setattr(tokenizer_owner, "tokenizer", original_tokenizer)

    compact = {}
    for name, values in traces.items():
        if not values:
            raise RuntimeError(f"No trace captured for {name}")
        stacked = torch.stack(values, dim=0)
        # The text prefix is step-independent under Qwen21's causal_condition,
        # so one prefill activation is sufficient.
        compact[name] = stacked.reshape(-1, stacked.shape[-1]).T.contiguous()
        del values, stacked
    del traces, module_lookup
    return compact


def _trace_prompt_span(
    pipeline,
    prompt,
    span_text,
    module_names,
    device,
    trace_num_steps,
):
    """Trace all text positions aligned to span_text during the prefill."""
    module_lookup = dict(pipeline.transformer.named_modules())
    traces = {name: [] for name in module_names}
    captured = {name: False for name in module_names}
    handles = []
    span_indices = None
    runtime_text_metadata = {}
    original_tokenizer = getattr(pipeline, "tokenizer", None)
    tokenizer_owner = pipeline
    if original_tokenizer is None:
        tokenizer_owner = getattr(pipeline, "processor", None)
        original_tokenizer = getattr(tokenizer_owner, "tokenizer", None)
    if original_tokenizer is None:
        raise RuntimeError("Qwen tokenizer is required for span tracing")

    class TokenizerCapture:
        def __call__(self, *args, **kwargs):
            result = original_tokenizer(*args, **kwargs)
            if hasattr(result, "keys") and "input_ids" in result:
                runtime_text_metadata["input_ids"] = _as_int_list(
                    result["input_ids"]
                )
                runtime_text_metadata["attention_mask"] = _as_int_list(
                    result.get("attention_mask")
                )
            return result

        def __getattr__(self, name):
            return getattr(original_tokenizer, name)

    setattr(tokenizer_owner, "tokenizer", TokenizerCapture())

    for name in module_names:
        module = module_lookup[name]

        def pre_hook(_module, inputs, module_name=name):
            if not inputs:
                raise RuntimeError(f"Module {module_name} received no inputs")
            value = inputs[0]
            if value.ndim != 3:
                raise RuntimeError(
                    f"Expected {module_name} input [batch, sequence, hidden], "
                    f"got {tuple(value.shape)}"
                )
            if captured[module_name]:
                return
            nonlocal span_indices
            if span_indices is None:
                runtime_ids = runtime_text_metadata.get("input_ids")
                runtime_mask = runtime_text_metadata.get("attention_mask")
                span_indices = _find_prompt_span_indices(
                    original_tokenizer,
                    pipeline,
                    prompt,
                    span_text,
                    int(value.shape[1]),
                    runtime_ids,
                    runtime_mask,
                )
                start_index, end_index, full_start, full_end, full_ids = span_indices
                drop_idx = int(getattr(pipeline, "_drop_idx"))
                selected_ids = full_ids[full_start:full_end]
                print(
                    "[QwenImage21 span trace] "
                    f"prompt={prompt!r} span={span_text!r} "
                    f"post_drop_indices=[{start_index}, {end_index}) "
                    f"token_ids={selected_ids} "
                    f"token_texts={_decode_token_sequence(original_tokenizer, selected_ids)} "
                    f"system_drop_idx={drop_idx}",
                    flush=True,
                )
            start_index, end_index, _full_start, _full_end, _full_ids = span_indices
            traces[module_name].append(
                value[:, start_index:end_index, :]
                .detach()
                .to(device="cpu", dtype=torch.float32)
            )
            captured[module_name] = True

        handles.append(module.register_forward_pre_hook(pre_hook))

    try:
        generator = torch.Generator(device=device).manual_seed(0)
        with torch.no_grad():
            pipeline(
                prompt=prompt,
                generator=generator,
                num_inference_steps=trace_num_steps,
                height=512,
                width=512,
                use_kv_cache=True,
                output_type="latent",
            )
    finally:
        for handle in handles:
            handle.remove()
        setattr(tokenizer_owner, "tokenizer", original_tokenizer)

    compact = {}
    for name, values in traces.items():
        if not values:
            raise RuntimeError(f"No span trace captured for {name}")
        stacked = torch.cat(values, dim=0)
        compact[name] = stacked.reshape(-1, stacked.shape[-1]).T.contiguous()
    del traces, module_lookup
    return compact


def _trace_base_concepts(
    pipeline,
    concepts,
    module_names,
    device,
    trace_num_steps,
):
    return {
        concept: _trace_prompt(
            pipeline,
            concept,
            module_names,
            device,
            trace_num_steps,
        )
        for concept in dict.fromkeys(concepts)
    }


def _accumulate_retain_second_moments(
    pipeline,
    retain_texts,
    module_names,
    device,
    trace_num_steps,
):
    second_moments = {name: None for name in module_names}
    counts = {name: 0 for name in module_names}

    for concept in dict.fromkeys(retain_texts):
        if not concept:
            continue
        traces = _trace_prompt(
            pipeline,
            concept,
            module_names,
            device,
            trace_num_steps,
        )
        for name in module_names:
            inputs = traces[name]
            product = inputs @ inputs.T
            if second_moments[name] is None:
                second_moments[name] = product
            else:
                second_moments[name].add_(product)
            counts[name] += 1
            del inputs, product
        del traces

    if any(value is None for value in second_moments.values()):
        raise RuntimeError(
            "At least one non-empty retain prompt is required for the "
            "projected MLP update."
        )
    return second_moments, counts


def _closed_form_update(
    target_target,
    target_anchor,
    weight,
    retain_second_moment,
    retain_count,
    update_lambda,
    retain_threshold,
):
    device = weight.device
    dtype = torch.float32
    target_target = target_target.to(device=device, dtype=dtype)
    target_anchor = target_anchor.to(device=device, dtype=dtype)
    retain_second_moment = retain_second_moment.to(device=device, dtype=dtype)
    weight = weight.float()

    if target_target.shape[0] != weight.shape[1]:
        raise RuntimeError(
            f"Trace dimension {target_target.shape[0]} does not match "
            f"{weight.shape[1]} input features"
        )
    if retain_count <= 0:
        raise RuntimeError("retain_count must be positive")

    covariance = retain_second_moment / retain_count
    basis, singular_values, _ = torch.linalg.svd(covariance, full_matrices=False)
    null_basis = basis[:, singular_values < retain_threshold]
    eye = torch.eye(weight.shape[1], device=device, dtype=dtype)
    projector = eye if null_basis.shape[1] == 0 else null_basis @ null_basis.T

    system = target_target @ projector + update_lambda * eye
    residual = weight @ (target_anchor - target_target) @ projector
    delta = torch.linalg.solve(system.T, residual.T).T
    del covariance, basis, singular_values, null_basis, projector, system, residual
    return delta


def edit_model(
    args,
    pipeline,
    target_concepts,
    anchor_concepts,
    retain_texts,
    device,
):
    selected = _select_mlp_output_modules(
        pipeline.transformer,
        layer_start=args.layer_start,
        layer_end=args.layer_end,
    )
    module_names = [name for _, name, _ in selected]
    print(f"Selected {len(module_names)} image MLP output projections")
    print(f"First module: {module_names[0]}")
    print(f"Last module:  {module_names[-1]}")
    print("Tracing anchor concepts on the base model...")
    anchor_base_traces = _trace_base_concepts(
        pipeline,
        anchor_concepts,
        module_names,
        device,
        args.trace_num_steps,
    )
    print("Tracing retain concepts on the base model...")
    retain_second_moments, retain_counts = _accumulate_retain_second_moments(
        pipeline,
        retain_texts,
        module_names,
        device,
        args.trace_num_steps,
    )

    target_to_anchor = dict(zip(target_concepts, anchor_concepts))
    edit_dict = {}

    for layer_index, module_name, module in selected:
        print(f"Tracing target concepts for layer {layer_index}...")
        target_traces = _trace_base_concepts(
            pipeline,
            target_concepts,
            [module_name],
            device,
            args.trace_num_steps,
        )

        target_target = None
        target_anchor = None
        for target_concept in dict.fromkeys(target_concepts):
            target_inputs = target_traces[target_concept][module_name]
            anchor_inputs = anchor_base_traces[
                target_to_anchor[target_concept]
            ][module_name]
            if anchor_inputs.shape[1] != target_inputs.shape[1]:
                raise RuntimeError(
                    f"Sequence trace mismatch for {target_concept} and "
                    f"{target_to_anchor[target_concept]} at {module_name}: "
                    f"{target_inputs.shape[1]} vs {anchor_inputs.shape[1]}"
                )
            target_product = target_inputs @ target_inputs.T
            cross_product = anchor_inputs @ target_inputs.T
            target_target = (
                target_product
                if target_target is None
                else target_target.add_(target_product)
            )
            target_anchor = (
                cross_product
                if target_anchor is None
                else target_anchor.add_(cross_product)
            )
            del target_inputs, anchor_inputs, target_product, cross_product
        target_target.div_(len(target_concepts))
        target_anchor.div_(len(target_concepts))
        del target_traces

        delta = _closed_form_update(
            target_target=target_target,
            target_anchor=target_anchor,
            weight=module.weight,
            retain_second_moment=retain_second_moments[module_name],
            retain_count=retain_counts[module_name],
            update_lambda=args.update_lambda,
            retain_threshold=args.threshold,
        )
        module.weight = torch.nn.Parameter(
            module.weight.float().add(delta).to(module.weight.dtype)
        )
        edit_dict[f"transformer.{module_name}.weight"] = module.weight.detach().cpu()
        del target_target, target_anchor, delta

    del anchor_base_traces, retain_second_moments, retain_counts
    return edit_dict


def _read_retain_texts(args, target_concepts):
    if args.retain_path is None:
        return ["a photograph of a landscape"]
    dataframe = pd.read_csv(args.retain_path)
    retain_texts = []
    for head in args.heads.split(","):
        retain_texts.extend(
            dataframe[head.strip()].dropna().astype(str).unique().tolist()
        )
    return [
        text
        for text in retain_texts
        if not any(
            re.search(r"\b" + re.escape(concept.lower()) + r"\b", text.lower())
            for concept in target_concepts
        )
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_id",
        type=str,
        default=os.environ.get("QWEN_MODEL_PATH", MODEL_ID),
    )
    parser.add_argument(
        "--local_files_only",
        action="store_true",
        help="Load the Qwen pipeline only from the local model path/cache.",
    )
    parser.add_argument("--save_path", type=str, default="logs/checkpoints")
    parser.add_argument("--file_name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--target_concepts", type=str, required=True)
    parser.add_argument("--anchor_concepts", type=str, required=True)
    parser.add_argument("--retain_path", type=str, default=None)
    parser.add_argument("--heads", type=str, default="prompt")
    parser.add_argument("--layer_start", type=int, default=None)
    parser.add_argument("--layer_end", type=int, default=None)
    parser.add_argument("--trace_num_steps", type=int, default=DEFAULT_TRACE_NUM_STEPS)
    parser.add_argument("--threshold", type=float, default=3e-2)
    parser.add_argument("--update_lambda", type=float, default=1.0)
    args = parser.parse_args()

    diffusers_logging.set_verbosity_error()
    target_concepts = [
        item.strip() for item in args.target_concepts.split(",") if item.strip()
    ]
    anchors = [item.strip() for item in args.anchor_concepts.split(",")]
    if len(anchors) == 1:
        anchors *= len(target_concepts)
    if len(anchors) != len(target_concepts):
        raise ValueError("The number of anchor concepts must equal the number of targets")

    pipeline_kwargs = {"torch_dtype": torch.bfloat16}
    if args.local_files_only:
        pipeline_kwargs["local_files_only"] = True
    pipeline = QwenImage21Pipeline.from_pretrained(
        args.model_id,
        **pipeline_kwargs,
    ).to(args.device)
    pipeline.set_progress_bar_config(disable=True)
    _print_module_inventory(pipeline.transformer)

    retain_texts = _read_retain_texts(args, target_concepts)
    print(f"Using {len(retain_texts)} retain prompts")

    start = time.perf_counter()
    edit_dict = edit_model(
        args=args,
        pipeline=pipeline,
        target_concepts=target_concepts,
        anchor_concepts=anchors,
        retain_texts=retain_texts,
        device=args.device,
    )
    print(f"Editing finished in {time.perf_counter() - start:.1f}s")

    os.makedirs(args.save_path, exist_ok=True)
    file_name = args.file_name or f"{time.strftime('%Y%m%d-%H%M%S')}-qwenimage21-mlp"
    output_path = os.path.join(args.save_path, f"{file_name}.safetensors")
    save_file(edit_dict, output_path)
    print(f"Saved {len(edit_dict)} tensors to {output_path}")


if __name__ == "__main__":
    main()
