import torch
torch.set_grad_enabled(False)
import argparse
import copy
import csv
import gc
import json
import re
import time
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
        raise ValueError("DP requires nonempty concepts, including guide concepts")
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
def collect_embeddings(model_id, concepts, torch_dtype, device, max_sequence_length,
                       all_tokens=False):
    pipe = Flux2KleinPipeline.from_pretrained(
        model_id, vae=None, transformer=None, torch_dtype=torch_dtype,
        local_files_only=Path(model_id).is_dir(),
    ).to(device)
    embeddings = {}
    for concept in dict.fromkeys(concepts):
        indices = content_token_indices(pipe.tokenizer, concept, max_sequence_length)
        if not all_tokens:
            indices = indices[-1:]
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


def UCE_double_proxy(model_id, edit_concepts, guide_concepts, preserve_concepts,
                     save_dir, exp_name, torch_dtype, device, max_sequence_length,
                     replace_indices=None, retain_token_scope='all'):
    """
    Sequential double-proxy concept erasure for the Flux2 text projection.

    For each target token, first build a guide-space proxy, then apply the minimum
    Frobenius-norm weight update that maps the current target output to the
    current guide output. Preserve outputs are constrained to remain unchanged.

    IMPORTANT - nn.Linear convention:
      PyTorch nn.Linear stores weight W with shape [out_features=p, in_features=n].
      The forward pass computes:  output = input @ W^T
      In matrix-math notation this is equivalent to  W @ input^T  (transposed).
      Therefore, for input token embedding c  (shape [n]):
          nn.Linear output = W @ c   (viewed as [p,1])  where W has shape [p,n]
      All operations below follow the [p,n] convention (same as SD Double_proxy.py).
    """

    if retain_token_scope not in ('all', 'last'):
        raise ValueError("retain_token_scope must be 'all' or 'last'")

    # Flux2 has a Qwen text projection, with no CLIP pooled projection.
    start_time = time.time()
    projection = load_projection(model_id, torch_dtype, device)
    uce_module_names = ['context_embedder']
    original_modules = [projection]
    uce_modules = copy.deepcopy(original_modules)
    uce_erase_embeds = collect_embeddings(
        model_id, edit_concepts + guide_concepts + preserve_concepts,
        torch_dtype, device, max_sequence_length, all_tokens=True,
    )

    # ── 3. Initialise replace_indices ──
    if replace_indices is None:
        replace_indices = [None] * len(edit_concepts)
    if len(replace_indices) != len(edit_concepts):
        raise ValueError("replace_indices length must match edit_concepts length")

    # ── 4. Double Proxy per module ──
    for module_idx, module in enumerate(original_modules):
        W_0 = module.weight.clone()  # [p, n]

        print(f"Module {uce_module_names[module_idx]} | shape {list(W_0.shape)} | Qwen content tokens | solve=float64")

        def get_vecs(concept, last_only=False):
            """Return float64 column vectors, one per Qwen content token."""
            embeddings = uce_erase_embeds[concept]
            if last_only:
                embeddings = embeddings[-1:]
            return [token.to(device=device, dtype=torch.float64).unsqueeze(-1)
                    for token in embeddings]

        # Guide and preserve spaces are fixed across all sequential updates.
        guide_vecs = [vector for text in guide_concepts for vector in get_vecs(text)]
        if not guide_vecs:
            raise ValueError("Provide at least one nonempty guide concept")
        if len(guide_vecs) > 1:
            V_g = torch.cat(guide_vecs, dim=1)
            VtV_pinv = torch.linalg.pinv(V_g.T @ V_g)
        preserve_vecs = [vector for text in preserve_concepts
                         for vector in get_vecs(text, last_only=retain_token_scope == 'last')]
        if preserve_vecs:
            V_p = torch.cat(preserve_vecs, dim=1)
            _, S_svd, Vh = torch.linalg.svd(V_p.T, full_matrices=True)
            rank_V = int((S_svd > 1e-6).sum().item())
            U_2 = Vh[rank_V:, :].T

        # Qwen causal prefixes can be identical across erase/preserve concepts.
        # FP64 resolves their zero null projection using the original 1e-10 cutoff.
        # Keep the source DP equations and sequential updates; cast only at export.
        W_current = W_0.double()  # [p, n]

        erase_vectors, erase_tokens = [], []
        for concept, indices in zip(edit_concepts, replace_indices):
            embeddings = uce_erase_embeds[concept]
            token_count = len(embeddings)
            if indices is None:
                indices = list(range(token_count))
            elif indices == 'last':
                indices = [token_count - 1]
            if any(index < 0 or index >= token_count for index in indices):
                raise ValueError(f"Invalid content-token index for {concept!r}: {indices}")
            erase_vectors.append(embeddings[indices])
            erase_tokens.extend((concept, index) for index in indices)
        V_e = torch.cat(erase_vectors, dim=0).to(device=device, dtype=torch.float64).T

        # DP applies its sequential update to each column of the erase matrix.
        for (erase_concept, token_idx), v_i in zip(erase_tokens, V_e.split(1, dim=1)):
            # Step 1: build the guide-space proxy.
            # S = matrix whose columns span the safe subspace (guide concepts).
            # c_i* = S (S^T S)^+ S^T c_i
            # Single guide (k=1): collapses to UCE — set c_i* = s_1 (the guide embedding).
            if len(guide_vecs) == 1:
                # UCE-equivalent: use guide embedding directly as proxy
                v_i_star = guide_vecs[0]  # [n,1] float64
            else:
                # General projection: c_i* = S (S^T S)^+ S^T c_i
                v_i_star = V_g @ VtV_pinv @ (V_g.T @ v_i)  # [n,1]

            # Step 2: constrain the update to the left null-space of C_pres.
            # Constraint: ΔW C_pres = 0  ⟹  ΔW = Z U_2^T
            # where U_2 ∈ R^{n x (n-r)} is orthonormal basis for left null-space of C_pres.
            # Left null-space of C_pres = right null-space of C_pres^T.
            # SVD of C_pres^T  [m,n]: Vh rows from rank onwards are the right null-space vectors.
            if not preserve_vecs:
                # Unconstrained update: Delta_W c_i = b = W_i(c_i* - c_i).
                b = W_current @ (v_i_star - v_i)  # [p,1]
                denom = (v_i.T @ v_i).item()
                if denom < 1e-10:
                    continue
                Delta_W = (b @ v_i.T) / denom  # [p, n]
                W_current = W_current + Delta_W
                print(f"  Unconstrained update for '{erase_concept}' token {token_idx}")
                continue

            # x = U_2^T c_i  ∈ R^{n-r}   (feasible direction on c_i)
            # b = W_i(c_i* - c_i)  ∈ R^p  (desired output shift)
            x = U_2.T @ v_i                          # [n-r, 1] float64
            b = W_current @ (v_i_star - v_i)           # [p, 1]   float64

            x_norm_sq = (x.T @ x).item()
            if x_norm_sq < 1e-10:
                print(f"  Warning: ||x||^2={x_norm_sq:.2e} too small, skipping token {token_idx}")
                continue

            # Constrained minimum-norm update: Delta_W = b x^T U_2^T / ||x||^2.
            Z = (b @ x.T) / x_norm_sq   # [p, n-r]
            Delta_W = Z @ U_2.T          # [p, n]
            W_current = W_current + Delta_W
            print(f"  Updated '{erase_concept}' token {token_idx} | "
                  f"||ΔW||={Delta_W.norm().item():.4f}  ||x||²={x_norm_sq:.4e}")

        # Cast back to the model's dtype
        W_0 = W_current.to(torch_dtype)

        uce_modules[module_idx].weight = torch.nn.Parameter(W_0)

    output = Path(save_dir)
    output.mkdir(parents=True, exist_ok=True)
    uce_state_dict = {
        name + '.weight': module.weight.detach().cpu().contiguous()
        for name, module in zip(uce_module_names, uce_modules)
    }
    save_path = output / f'{exp_name}.safetensors'
    if not all(torch.isfinite(value).all() for value in uce_state_dict.values()):
        raise RuntimeError('Non-finite DP weights; checkpoint was not saved')
    save_file(uce_state_dict, str(save_path))
    metadata = dict(method='DP', model_id=str(model_id), targets=edit_concepts,
                    anchors=guide_concepts, retain=preserve_concepts, layer='context_embedder',
                    retain_token_scope=retain_token_scope, replace_indices=replace_indices,
                    target_token_samples=V_e.shape[1], retain_token_samples=len(preserve_vecs),
                    torch_dtype=str(torch_dtype).removeprefix('torch.'),
                    max_sequence_length=max_sequence_length)
    save_path.with_suffix('.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    end_time = time.time()
    print(f'\n\nErased concepts using Double Proxy (FLUX)\n'
          f'Model edited in {end_time - start_time:.2f} seconds\n'
          f'Weights saved to {save_path}\n')


# ── CLI ─────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = edit_parser('DP')
    parser.add_argument('--replace_indices', default='all',
                        help='Content-token indices per concept: "all", "last", or "0,1;all;1"')
    parser.add_argument('--retain_token_scope', choices=['all', 'last'], default='all',
                        help='Use all content tokens or only the final content token of each retain prompt')
    args = parser.parse_args()
    original_count = len(args.edit_concepts.replace(';', ',').split(','))
    edit_concepts, guide_concepts, preserve_concepts = concept_inputs(args, parser)
    parts = args.replace_indices.split(';')
    # One "all" applies to every concept, including expanded prompts.
    if len(parts) == 1 and parts[0].strip().lower() == 'all':
        replace_indices = [None] * len(edit_concepts)
    elif len(parts) == 1 and parts[0].strip().lower() == 'last':
        replace_indices = ['last'] * len(edit_concepts)
    else:
        try:
            replace_indices = [None if part.strip().lower() in ('all', '') else
                               [int(index.strip()) for index in part.split(',')] for part in parts]
        except ValueError:
            parser.error('replace_indices must contain integer indices, all, or a single last')
        if len(replace_indices) != original_count:
            parser.error('replace_indices length must match the original edit concepts')
        if args.expand_prompts == 'true':
            parser.error('Use --replace_indices all with --expand_prompts true')
        if any(index < 0 for indices in replace_indices if indices is not None for index in indices):
            parser.error('replace_indices must be non-negative')
    UCE_double_proxy(
        model_id=args.model_id, edit_concepts=edit_concepts,
        guide_concepts=guide_concepts, preserve_concepts=preserve_concepts,
        save_dir=args.save_dir, exp_name=args.exp_name,
        torch_dtype=getattr(torch, args.torch_dtype), device=args.device,
        max_sequence_length=args.max_sequence_length, replace_indices=replace_indices,
        retain_token_scope=args.retain_token_scope,
    )
