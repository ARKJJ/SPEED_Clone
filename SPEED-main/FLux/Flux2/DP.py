import torch
torch.set_grad_enabled(False)
import copy
import json
import time
from pathlib import Path

from safetensors.torch import save_file
if __package__:
    from .flux2_edit_utils import load_projection, collect_embeddings, edit_parser, concept_inputs
else:
    from flux2_edit_utils import load_projection, collect_embeddings, edit_parser, concept_inputs


def UCE_double_proxy(model_id, edit_concepts, guide_concepts, preserve_concepts,
                     save_dir, exp_name, torch_dtype, device, max_sequence_length,
                     replace_indices=None, retain_token_scope='all'):
    """
    Double Proxy Solution for Concept Erasing in FLUX

    The Double Proxy algorithm:
      Step 1: Compute proxy vector v_i* as the projection of v_i onto the span of guide concepts
      Step 2: Find minimal weight update ΔW that maps v_i → v_i*, constrained so that
              preserve concept outputs are unchanged.

    IMPORTANT — nn.Linear convention:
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
            # ── Step 1: Proxy c_i* = proj_S(c_i) — Eq.(2) in paper ──
            # S = matrix whose columns span the safe subspace (guide concepts).
            # c_i* = S (S^T S)^+ S^T c_i
            # Single guide (k=1): collapses to UCE — set c_i* = s_1 (the guide embedding).
            if len(guide_vecs) == 1:
                # UCE-equivalent: use guide embedding directly as proxy
                v_i_star = guide_vecs[0]  # [n,1] float64
            else:
                # General projection: c_i* = S (S^T S)^+ S^T c_i
                v_i_star = V_g @ VtV_pinv @ (V_g.T @ v_i)  # [n,1]

            # ── Step 2: ΔW constrained to left null-space of C_pres ──
            # Constraint: ΔW C_pres = 0  ⟹  ΔW = Z U_2^T
            # where U_2 ∈ R^{n x (n-r)} is orthonormal basis for left null-space of C_pres.
            # Left null-space of C_pres = right null-space of C_pres^T.
            # SVD of C_pres^T  [m,n]: Vh rows from rank onwards are the right null-space vectors.
            if not preserve_vecs:
                # Unconstrained update: ΔW c_i = b = W_0(c_i* - c_i)
                b = W_current @ (v_i_star - v_i)  # [p,1]
                denom = (v_i.T @ v_i).item()
                if denom < 1e-10:
                    continue
                Delta_W = (b @ v_i.T) / denom  # [p, n]
                W_current = W_current + Delta_W
                print(f"  Unconstrained update for '{erase_concept}' token {token_idx}")
                continue

            # x = U_2^T c_i  ∈ R^{n-r}   (feasible direction on c_i)
            # b = W_0 (c_i* - c_i)  ∈ R^p  (desired output shift)
            x = U_2.T @ v_i                          # [n-r, 1] float64
            b = W_current @ (v_i_star - v_i)           # [p, 1]   float64

            x_norm_sq = (x.T @ x).item()
            if x_norm_sq < 1e-10:
                print(f"  Warning: ||x||^2={x_norm_sq:.2e} too small, skipping token {token_idx}")
                continue

            # Z* = b x^T / ||x||^2,  ΔW* = Z* U_2^T  — Eqs.(4,5) in paper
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
