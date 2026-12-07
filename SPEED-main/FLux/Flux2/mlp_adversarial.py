"""Adversarial follow-up for Flux2's gated, block-aligned MLP editor.

The attack intervenes at linear_out's input, holding the remaining block
state and gate fixed. It is an internal feature probe, not a text attack.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from diffusers import Flux2KleinPipeline

try:
    from .mlp import (
        FLUX2_MLP_SUFFIX, _closed_form_update, _trace_concepts,
        parse_edit_steps, parse_layers, token_positions,
    )
except ImportError:
    from mlp import (
        FLUX2_MLP_SUFFIX, _closed_form_update, _trace_concepts,
        parse_edit_steps, parse_layers, token_positions,
    )


def adversarial_probe(weight, inputs, gates, current, original, strength):
    """Solve per sample: min ||gate*W*delta - (original-current)||² + λ||delta||²."""
    if not math.isfinite(strength) or strength <= 0:
        raise ValueError('adversarial_lambda must be finite and positive')
    device = weight.device
    w = weight.to(dtype=torch.float64)
    k, g, now, base = [x.to(device=device, dtype=torch.float64) for x in (inputs, gates, current, original)]
    if k.ndim != 2 or w.ndim != 2 or k.shape[0] != w.shape[1] or g.shape != now.shape or now.shape != base.shape or now.shape != (w.shape[0], k.shape[1]):
        raise ValueError('Incompatible attack input, output, weight, or gate shapes')
    if not all(torch.isfinite(x).all() for x in (w, k, g, now, base)):
        raise ValueError('Attack inputs must be finite')
    # W W^T is shared by all samples, while the output-channel gate varies.
    gram = w @ w.T
    identity = torch.eye(w.shape[0], dtype=w.dtype, device=device)
    perturbations, reconstructed = [], []
    for i in range(k.shape[1]):
        gate = g[:, i]
        system = gram * gate[:, None] * gate[None, :] + strength * identity
        rhs = base[:, i] - now[:, i]
        solution = torch.cholesky_solve(rhs[:, None], torch.linalg.cholesky(system))[:, 0]
        delta = w.T @ (gate * solution)
        perturbations.append(delta)
        reconstructed.append(now[:, i] + gate * (w @ delta))
    delta = torch.stack(perturbations, dim=1)
    recovered = torch.stack(reconstructed, dim=1)
    return (k + delta).float(), recovered.float(), delta.float()


def run_edit(args, pipeline, metadata, edited_state):
    targets, anchors, retain = metadata['targets'], metadata['anchors'], metadata['retain_texts']
    if not targets or len(targets) != len(anchors) or not retain:
        raise ValueError('Checkpoint metadata must contain aligned targets, anchors and nonempty retain_texts')
    if metadata.get('token_scope') != 'concept' or metadata.get('alignment_target') != 'block' or metadata.get('loss_reduction') != 'mean':
        raise ValueError('This editor supports base checkpoints with concept token scope, block alignment and mean reduction only')
    block_count = len(pipeline.transformer.transformer_blocks)
    layers = parse_layers(args.layers if args.layers is not None else metadata['selected_layers'], block_count)
    saved_layers = metadata['selected_layers']
    if any(layer not in saved_layers for layer in layers):
        raise ValueError('Attack layers must already be present in the input checkpoint')
    names = [f'transformer_blocks.{i}{FLUX2_MLP_SUFFIX}' for i in layers]
    modules = dict(pipeline.transformer.named_modules())
    if any(name not in modules for name in names):
        raise ValueError('Checkpoint layers do not match model')
    expected = {name + '.weight' for name in names}
    if not expected.issubset(edited_state):
        raise ValueError('Input checkpoint is missing selected MLP weights')
    positions = token_positions(
        pipeline.tokenizer,
        list(dict.fromkeys(targets + anchors + retain)),
        args.max_sequence_length,
    )
    print('Tracing original target block outputs...', flush=True)
    original = _trace_concepts(pipeline, targets, positions, names, args, args.device,
                               args.max_sequence_length, capture_block_context=True)
    print('Tracing original anchor block outputs...', flush=True)
    anchors_base = _trace_concepts(pipeline, anchors, positions, names, args, args.device,
                                   args.max_sequence_length, capture_block_context=True)
    collected = {name: [] for name in names}
    print(f'Tracing {len(retain)} retain concepts...', flush=True)
    for index, text in enumerate(retain, 1):
        record = _trace_concepts(pipeline, [text], positions, names, args, args.device, args.max_sequence_length)
        for name in names:
            collected[name].append(record[text][name]['inputs'])
        print(f'  retain {index}/{len(retain)}: {text}', flush=True)
    retain_keys = {name: torch.cat(values, dim=1) for name, values in collected.items()}
    state = pipeline.transformer.state_dict()
    with torch.no_grad():
        for key, value in edited_state.items():
            if key not in state or state[key].shape != value.shape:
                raise ValueError(f'Checkpoint weight incompatible with base model: {key}')
            state[key].copy_(value.to(state[key]))
    output = {key: value.cpu().contiguous() for key, value in edited_state.items()}
    stats = {}
    for round_index in range(args.rounds):
        for name in names:
            print(f'Round {round_index+1}/{args.rounds}, {name}', flush=True)
            traces = _trace_concepts(pipeline, targets, positions, [name], args, args.device,
                                     args.max_sequence_length, capture_block_context=True)
            module = modules[name]
            weight = module.weight.detach().float()
            inputs, residuals, gates, measures = [], [], [], []
            for target, anchor in zip(targets, anchors):
                trace = traces[target][name]
                current = trace['block_outputs']
                reference = original[target][name]['block_outputs']
                desired = anchors_base[anchor][name]['block_outputs']
                probe, recovered, delta = adversarial_probe(weight, trace['inputs'], trace['gates'], current, reference, args.adversarial_lambda)
                residual = desired.to(recovered) - recovered
                inputs.append(probe); residuals.append(residual); gates.append(trace['gates'])
                before = (current - reference).float().norm().item()
                after = (recovered.cpu() - reference).float().norm().item()
                measures.append({'target': target, 'anchor': anchor, 'recovery_error_before': before,
                                 'recovery_error_after': after,
                                 'relative_input_perturbation': (delta.norm() / trace['inputs'].to(delta).norm().clamp_min(1e-12)).item()})
            keys = torch.cat(inputs, dim=1)
            residual = torch.cat(residuals, dim=1)
            gate = torch.cat(gates, dim=1)
            protected_keys = retain_keys[name].to(weight.device)
            update = _closed_form_update(weight, keys, residual, gate, args.update_lambda,
                                         protected_keys, args.threshold)
            with torch.no_grad():
                module.weight.copy_((weight + update).to(module.weight.dtype))
            actual = module.weight.detach().float() - weight
            r = retain_keys[name].to(weight)
            row = {'round': round_index + 1, 'relative_weight_update': (actual.norm()/weight.norm().clamp_min(1e-12)).item(),
                   'retain_mlp_relative_change': ((actual @ r).norm()/(weight @ r).norm().clamp_min(1e-12)).item(),
                   'target_probes': measures}
            stats.setdefault(name, []).append(row)
            output[name + '.weight'] = module.weight.detach().cpu().contiguous().clone()
    return output, layers, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sd_ckpt', default='model/FLUX.2-klein-4B')
    parser.add_argument('--edited_ckpt', required=True)
    parser.add_argument('--metadata', help='Base edit JSON; defaults to checkpoint path with .json suffix')
    parser.add_argument('--save_path', default='logs/checkpoints')
    parser.add_argument('--file_name', default=None)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--layers', default=None, help='Subset of checkpoint layers, e.g. 2 or 0-4')
    parser.add_argument('--adversarial_lambda', type=float, default=1.0)
    parser.add_argument('--update_lambda', type=float, default=None)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--max_sequence_length', type=int, default=None,
                        help='Override sequence length; legacy metadata defaults to 512')
    args = parser.parse_args()
    if args.rounds < 1 or not math.isfinite(args.adversarial_lambda) or args.adversarial_lambda <= 0:
        parser.error('rounds must be positive and adversarial_lambda must be finite and positive')
    path = Path(args.edited_ckpt)
    meta_path = Path(args.metadata) if args.metadata else path.with_suffix('.json')
    metadata = json.loads(meta_path.read_text())
    for field in ('trace_num_steps', 'trace_seed'):
        setattr(args, field, metadata[field])
    if 'edit_steps' in metadata:
        edit_steps = metadata['edit_steps']
        args.edit_steps = (parse_edit_steps(edit_steps, args.trace_num_steps)
                           if isinstance(edit_steps, str)
                           else sorted(set(int(step) for step in edit_steps)))
    args.max_sequence_length = args.max_sequence_length or metadata.get('max_sequence_length') or 512
    if args.max_sequence_length <= 0:
        parser.error('max_sequence_length must be positive')
    args.trace_resolution = metadata.get('trace_resolution', 512)
    args.threshold = metadata['threshold'] if args.threshold is None else args.threshold
    args.update_lambda = metadata['update_lambda'] if args.update_lambda is None else args.update_lambda
    if not math.isfinite(args.threshold) or args.threshold <= 0 or not math.isfinite(args.update_lambda) or args.update_lambda <= 0:
        parser.error('threshold and update_lambda must be finite and positive')
    out_dir = Path(args.save_path)
    name = args.file_name or f'{path.stem}_blockadv_r{args.rounds}_adv{args.adversarial_lambda:g}'
    dest = out_dir / (name + '.safetensors')
    if dest.resolve() == path.resolve() or dest.exists() or dest.with_suffix('.json').exists():
        raise FileExistsError(f'Output already exists or is the input checkpoint: {dest}')
    state = load_file(str(path), device='cpu')
    pipeline = Flux2KleinPipeline.from_pretrained(args.sd_ckpt, torch_dtype=torch.bfloat16,
                                                  local_files_only=Path(args.sd_ckpt).is_dir()).to(args.device)
    pipeline.set_progress_bar_config(disable=True)
    output, layers, stats = run_edit(args, pipeline, metadata, state)
    out_dir.mkdir(parents=True, exist_ok=True)
    result = dict(metadata, method='mlp_block_adversarial_v2', input_checkpoint=str(path.resolve()),
                  input_checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  model=args.sd_ckpt, adversarial_lambda=args.adversarial_lambda, rounds=args.rounds,
                  threshold=args.threshold, update_lambda=args.update_lambda, attacked_layers=layers,
                  trace_resolution=args.trace_resolution, adversarial_stats=stats,
                  attack_description='fixed other block state; intervene on linear_out input')
    save_file(output, str(dest))
    dest.with_suffix('.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(f'Saved {dest}', flush=True)


if __name__ == '__main__':
    main()
