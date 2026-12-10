import torch
torch.set_grad_enabled(False)
import argparse
import copy
import csv
import gc
import time
import json
import math
import re
from pathlib import Path

from safetensors.torch import save_file
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel


DEFAULT_MODEL = str(Path(__file__).resolve().parent / "model/FLUX.2-klein-4B")


def load_projection(model_id, torch_dtype, device):
    transformer = Flux2Transformer2DModel.from_pretrained(
        model_id, subfolder="transformer", torch_dtype=torch_dtype,
        local_files_only=Path(model_id).is_dir(),
    )
    projection = transformer.context_embedder.to(device)
    if not isinstance(projection, torch.nn.Linear) or projection.bias is not None:
        raise ValueError("Expected Flux2's bias-free Linear context_embedder")
    del transformer
    gc.collect()
    return projection


def content_token_indices(tokenizer, concept, max_sequence_length):
    if not concept.strip():
        raise ValueError("UCE requires nonempty concepts, including guide concepts")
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
    indices = [i for i, (a, b) in enumerate(offsets) if a < stop and b > start]
    if not indices or offsets[indices[-1]][1] < stop:
        raise ValueError(
            f"Concept {concept!r} is truncated at max_sequence_length="
            f"{max_sequence_length}"
        )
    return indices


@torch.no_grad()
def collect_embeddings(model_id, concepts, torch_dtype, device, max_sequence_length):
    pipe = Flux2KleinPipeline.from_pretrained(
        model_id, vae=None, transformer=None, torch_dtype=torch_dtype,
        local_files_only=Path(model_id).is_dir(),
    ).to(device)
    embeddings = {}
    for concept in dict.fromkeys(concepts):
        indices = content_token_indices(pipe.tokenizer, concept, max_sequence_length)[-1:]
        encoded, _ = pipe.encode_prompt(
            prompt=concept, device=device, max_sequence_length=max_sequence_length,
        )
        embeddings[concept] = encoded[0, indices].detach().float()
        print(
            f"  {concept!r}: content positions {indices}, "
            f"features={encoded.shape[-1]}",
            flush=True,
        )
    del pipe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return embeddings


def edit_parser(method):
    parser = argparse.ArgumentParser(
        description=f"{method} concept erasure for FLUX.2-klein"
    )
    parser.add_argument(
        "--edit_concepts", "--target_concepts", required=True,
        help="Concepts separated by ; or ,",
    )
    parser.add_argument("--guide_concepts", "--anchor_concepts")
    parser.add_argument("--preserve_concepts")
    parser.add_argument("--retain_path", type=Path)
    parser.add_argument("--heads", default="concept")
    parser.add_argument("--concept_type", choices=["art", "object"], default="object")
    parser.add_argument("--model_id", "--sd_ckpt", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--torch_dtype", choices=["bfloat16", "float32"], default="bfloat16"
    )
    parser.add_argument("--max_sequence_length", type=int, default=512)
    parser.add_argument("--save_dir", "--save_path", default="logs/checkpoints")
    parser.add_argument("--exp_name", "--file_name", default=f"flux2_{method}")
    parser.add_argument(
        "--expand_prompts", choices=["true", "false"], default="false"
    )
    return parser


def concept_inputs(args, parser):
    def split(value):
        return [part.strip() for part in re.split(r"[;,]", value)]

    edits = split(args.edit_concepts)
    guide_text = args.guide_concepts
    if guide_text is None and args.concept_type == "art":
        guide_text = "art"
    guides = split(guide_text or "")
    if any(not value for value in edits + guides):
        parser.error("Provide nonempty target and guide concepts")
    if args.max_sequence_length <= 0:
        parser.error("max_sequence_length must be positive")
    if len(guides) == 1:
        guides *= len(edits)
    if len(guides) != len(edits):
        parser.error("Provide one shared guide or one guide per edit concept")

    preserves = split(args.preserve_concepts) if args.preserve_concepts else []
    if args.retain_path:
        with args.retain_path.open(newline="", encoding="utf-8-sig") as stream:
            rows = csv.DictReader(stream)
            heads = [head.strip() for head in args.heads.split(",")]
            if not set(heads).issubset(rows.fieldnames or []):
                parser.error(f"Retain CSV is missing columns: {heads}")
            for row in rows:
                preserves.extend(
                    row[head].strip()
                    for head in heads
                    if (row.get(head) or "").strip()
                )
    preserves = list(dict.fromkeys(
        text for text in preserves
        if text and not any(
            re.search(r"\b" + re.escape(target) + r"\b", text, re.IGNORECASE)
            for target in edits
        )
    ))
    if args.expand_prompts == "true":
        templates = (
            ["painting by {}", "art by {}", "artwork by {}", "picture by {}", "style of {}"]
            if args.concept_type == "art"
            else ["image of {}", "photo of {}", "portrait of {}", "picture of {}", "painting of {}"]
        )
        edits += [template.format(text) for text in list(edits) for template in templates]
        guides += [template.format(text) for text in list(guides) for template in templates]
    print(f"Erasing: {edits}\nGuiding: {guides}\nPreserving: {preserves}", flush=True)
    return edits, guides, preserves


def validate_uce_scales(parser, args):
    values = (args.lamb, args.erase_scale, args.preserve_scale)
    if (
        not all(math.isfinite(value) for value in values)
        or args.lamb <= 0
        or args.erase_scale <= 0
        or args.preserve_scale < 0
    ):
        parser.error(
            "Require finite lamb > 0, erase_scale > 0 and preserve_scale >= 0"
        )


def UCE(model_id, edit_concepts, guide_concepts, preserve_concepts, erase_scale, preserve_scale, lamb, save_dir, exp_name, torch_dtype, device, max_sequence_length):
    """Fit UCE using the last content token of each supplied string."""
    # Flux2 uses Qwen's stacked hidden states and has no CLIP pooled path.
    start_time = time.time()
    projection = load_projection(model_id, torch_dtype, device)
    uce_module_names = ['context_embedder']
    original_modules = [projection]
    uce_modules = copy.deepcopy(original_modules)
    uce_erase_embeds = collect_embeddings(
        model_id, edit_concepts + guide_concepts + preserve_concepts,
        torch_dtype, device, max_sequence_length,
    )
    uce_guide_outputs = {
        text: [uce_erase_embeds[text].double() @ module.weight.double().T
               for module in original_modules]
        for text in dict.fromkeys(guide_concepts + preserve_concepts)
    }
    erase_inputs = torch.cat([uce_erase_embeds[text] for text in edit_concepts]).double().T
    preserve_inputs = (
        torch.cat([uce_erase_embeds[text] for text in preserve_concepts]).double().T
        if preserve_concepts else None
    )

    ###### UCE Algorithm (variables are named according to the paper: https://arxiv.org/abs/2308.14761)
    for module_idx, module in enumerate(original_modules):
        # get original weight of the model
        w_old = module.weight.double()
        
        mat1 = lamb * w_old
        mat2 = lamb * torch.eye(w_old.shape[1], device = device, dtype=torch.float64)  
    
        erase_outputs = torch.cat([uce_guide_outputs[text][module_idx] for text in guide_concepts]).T
        mat1 += erase_scale * (erase_outputs @ erase_inputs.T)
        mat2 += erase_scale * (erase_inputs @ erase_inputs.T)

        if preserve_inputs is not None:
            preserve_outputs = torch.cat([uce_guide_outputs[text][module_idx] for text in preserve_concepts]).T
            mat1 += preserve_scale * (preserve_outputs @ preserve_inputs.T)
            mat2 += preserve_scale * (preserve_inputs @ preserve_inputs.T)
    
    
        # Same UCE normal equations, solved in FP64 for 7680-dimensional Qwen inputs.
        edited = torch.linalg.solve(mat2.T, mat1.T).T.to(torch_dtype)
        if not torch.isfinite(edited).all():
            raise RuntimeError('Non-finite UCE weights; checkpoint was not saved')
        uce_modules[module_idx].weight = torch.nn.Parameter(edited)

    # save the weights
    uce_state_dict = {}
    for name, parameter in zip(uce_module_names, uce_modules):
        uce_state_dict[name+'.weight'] = parameter.weight.detach().cpu().contiguous()
    output = Path(save_dir)
    output.mkdir(parents=True, exist_ok=True)
    save_file(uce_state_dict, str(output / f'{exp_name}.safetensors'))
    metadata = dict(method='UCE', model_id=str(model_id), targets=edit_concepts,
                    anchors=guide_concepts, retain=preserve_concepts,
                    token_scope='last_content', layer='context_embedder',
                    erase_scale=erase_scale, preserve_scale=preserve_scale, lamb=lamb,
                    torch_dtype=str(torch_dtype).removeprefix('torch.'),
                    max_sequence_length=max_sequence_length)
    (output / f'{exp_name}.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    end_time = time.time()
    print(f'\n\nErased concepts using UCE\nModel edited in {end_time-start_time} seconds\n')
    
if __name__ == '__main__':
    parser = edit_parser('UCE')
    parser.add_argument('--erase_scale', type=float, default=10)
    parser.add_argument('--preserve_scale', type=float, default=1)
    parser.add_argument('--lamb', type=float, default=0.1)
    args = parser.parse_args()
    validate_uce_scales(parser, args)
    edit_concepts, guide_concepts, preserve_concepts = concept_inputs(args, parser)
    UCE(args.model_id, edit_concepts, guide_concepts, preserve_concepts,
        args.erase_scale, args.preserve_scale, args.lamb, args.save_dir,
        args.exp_name, getattr(torch, args.torch_dtype), args.device, args.max_sequence_length)
