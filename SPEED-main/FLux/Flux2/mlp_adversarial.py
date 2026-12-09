"""Adversarial follow-up for Flux2's gated, block-aligned MLP editor.

The attack intervenes at linear_out's input, holding the remaining block
state and gate fixed. It is an internal feature probe, not a text attack.

Weight corrections are measured from the initial MLP-SVD checkpoint. The
projected update follows AlphaEdit's closed-form objective, including an
explicit penalty on the initial-edit keys.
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
        FLUX2_MLP_SUFFIX, _trace_concepts, parse_edit_steps, parse_layers,
        token_positions,
    )
except ImportError:
    from mlp import (
        FLUX2_MLP_SUFFIX, _trace_concepts, parse_edit_steps, parse_layers,
        token_positions,
    )


def adversarial_probe(weight, inputs, gates, current, original, strength):
    """Solve per sample: min ||gate*W*delta - (original-current)||² + λ||delta||²."""
    if not math.isfinite(strength) or strength <= 0:
        raise ValueError('adversarial_lambda must be finite and positive')
    device = weight.device
    w = weight.to(device=device, dtype=torch.float32)
    k, g, now, base = [
        x.to(device=device, dtype=torch.float32)
        for x in (inputs, gates, current, original)
    ]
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


@torch.no_grad()
def _alphaedit_update(weight, target_inputs, block_residuals, gates, update_lambda,
                      retain_inputs, initial_inputs, threshold, protect_lambda):
    """Solve the projected AlphaEdit objective in the retain null-space basis."""
    if update_lambda <= 0 or not math.isfinite(update_lambda):
        raise ValueError('update_lambda must be finite and positive')
    if protect_lambda <= 0 or not math.isfinite(protect_lambda):
        raise ValueError('protect_lambda must be finite and positive')
    device = weight.device
    w = weight.to(device=device, dtype=torch.float32)
    retain = retain_inputs.to(device=device, dtype=torch.float32)
    targets = target_inputs.to(device=device, dtype=torch.float32)
    residuals = block_residuals.to(device=device, dtype=torch.float32)
    gates = gates.to(device=device, dtype=torch.float32)
    initial = initial_inputs.to(device=device, dtype=torch.float32)
    if (w.ndim != 2 or retain.ndim != 2 or targets.ndim != 2
            or retain.shape[0] != w.shape[1] or targets.shape[0] != w.shape[1]
            or initial.ndim != 2 or initial.shape[0] != w.shape[1]
            or residuals.shape != (w.shape[0], targets.shape[1])
            or gates.shape != residuals.shape):
        raise ValueError('Incompatible AlphaEdit update tensor shapes')
    if not all(torch.isfinite(x).all() for x in (w, retain, targets, residuals, gates, initial)):
        raise ValueError('AlphaEdit update inputs must be finite')

    covariance = retain @ retain.T / retain.shape[1]
    vectors, values, _ = torch.linalg.svd(covariance, full_matrices=False)
    projection_basis = vectors[:, values < threshold]
    if projection_basis.shape[1] == 0:
        raise RuntimeError('Retain constraints leave no editable directions')

    # P = U U^T. Eliminate C from the r-by-r normal equations and solve the
    # equivalent (M + N_p)-by-(M + N_p) system instead.
    samples = targets.shape[1]
    target_coordinates = projection_basis.T @ targets
    initial_coordinates = projection_basis.T @ initial
    key_blocks = [target_coordinates]
    if initial_coordinates.shape[1] > 0:
        key_blocks.append(initial_coordinates)
    key_matrix = torch.cat(key_blocks, dim=1)
    key_gram = key_matrix.T @ key_matrix
    target_gram = target_coordinates.T @ target_coordinates
    cross_gram = target_coordinates.T @ initial_coordinates
    system_dim = key_matrix.shape[1]
    identity = torch.eye(system_dim, dtype=torch.float32, device=device)

    delta = torch.empty_like(w)
    batch_size = max(1, min(64, (128 * 1024**2) // (3 * 4 * system_dim**2)))
    for start in range(0, w.shape[0], batch_size):
        gate = gates[start:start + batch_size]
        gate_weights = gate.square() / samples
        weighted_residual = gate_weights * residuals[start:start + batch_size]
        right_hand_side = torch.cat(
            [
                weighted_residual @ target_gram,
                weighted_residual @ cross_gram,
            ],
            dim=1,
        )
        diagonal = torch.cat(
            [
                gate_weights,
                torch.full(
                    (gate.shape[0], initial_coordinates.shape[1]),
                    protect_lambda,
                    dtype=torch.float32,
                    device=device,
                ),
            ],
            dim=1,
        )
        root_diagonal = diagonal.sqrt()
        system = identity.unsqueeze(0) + (
            key_gram.unsqueeze(0)
            * root_diagonal.unsqueeze(2)
            * root_diagonal.unsqueeze(1)
            / update_lambda
        )
        scaled_rhs = (
            right_hand_side * root_diagonal / update_lambda
        ).unsqueeze(-1)
        factor, info = torch.linalg.cholesky_ex(system)
        if (info != 0).any():
            dual = torch.linalg.solve(system, scaled_rhs).squeeze(-1)
        else:
            dual = torch.cholesky_solve(scaled_rhs, factor).squeeze(-1)
        target_value = weighted_residual @ target_coordinates.T
        projected_value = (dual * root_diagonal) @ key_matrix.T
        coefficients = (target_value - projected_value) / update_lambda
        delta[start:start + batch_size] = coefficients @ projection_basis.T
    return delta.float()


def _trace_args_from_metadata(args, metadata):
    trace_args = argparse.Namespace(**vars(args))
    trace_args.trace_num_steps = int(metadata['trace_num_steps'])
    trace_args.trace_seed = int(metadata['trace_seed'])
    edit_steps = metadata.get('edit_steps')
    if edit_steps is None:
        edit_steps = getattr(args, 'edit_steps', [1])
    trace_args.edit_steps = (
        parse_edit_steps(edit_steps, trace_args.trace_num_steps)
        if isinstance(edit_steps, str)
        else sorted(set(int(step) for step in edit_steps))
    )
    trace_args.trace_resolution = int(metadata.get('trace_resolution', args.trace_resolution))
    trace_args.max_sequence_length = int(
        metadata.get('max_sequence_length', args.max_sequence_length)
    )
    return trace_args


def _trace_initial_keys(pipeline, initial_targets, names, args, initial_metadata):
    trace_args = _trace_args_from_metadata(args, initial_metadata)
    positions = token_positions(
        pipeline.tokenizer, initial_targets, trace_args.max_sequence_length,
    )
    traces = _trace_concepts(
        pipeline, initial_targets, positions, names, trace_args, args.device,
        trace_args.max_sequence_length,
    )
    keys = {}
    for name in names:
        missing = [target for target in initial_targets if target not in traces]
        if missing:
            raise RuntimeError(f'Missing initial-edit traces for {name}: {missing}')
        keys[name] = torch.cat(
            [traces[target][name]['inputs'] for target in initial_targets], dim=1,
        )
    return keys


def run_edit(args, pipeline, metadata, edited_state, initial_metadata, initial_state):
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
    if not expected.issubset(initial_state):
        raise ValueError('Initial MLP-SVD checkpoint is missing selected MLP weights')
    initial_targets = initial_metadata.get('targets')
    if (not isinstance(initial_targets, list) or not initial_targets
            or any(not isinstance(target, str) or not target.strip()
                   for target in initial_targets)):
        raise ValueError('Initial MLP-SVD metadata must contain nonempty string targets')
    initial_targets = list(dict.fromkeys(initial_targets))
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
        for key, value in initial_state.items():
            if key not in state or state[key].shape != value.shape:
                raise ValueError(f'Initial checkpoint weight incompatible with base model: {key}')
            state[key].copy_(value.to(state[key]))
    initial_keys = _trace_initial_keys(
        pipeline, initial_targets, names, args, initial_metadata,
    )
    initial_weights = {
        name: initial_state[name + '.weight'].to(
            device=args.device, dtype=torch.float32,
        )
        for name in names
    }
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
            initial_weight = initial_weights[name].to(weight)
            total_residual = residual + (weight - initial_weight) @ keys
            update = _alphaedit_update(
                initial_weight, keys, total_residual, gate, args.update_lambda,
                retain_keys[name], initial_keys[name], args.threshold,
                args.protect_lambda,
            )
            with torch.no_grad():
                module.weight.copy_((initial_weight + update).to(module.weight.dtype))
            actual = module.weight.detach().float() - weight
            total = module.weight.detach().float() - initial_weight
            r = retain_keys[name].to(weight)
            p = initial_keys[name].to(weight)
            row = {'round': round_index + 1, 'relative_weight_update': (actual.norm()/weight.norm().clamp_min(1e-12)).item(),
                   'retain_mlp_relative_change': ((actual @ r).norm()/(weight @ r).norm().clamp_min(1e-12)).item(),
                   'initial_edit_key_samples': p.shape[1],
                   'initial_edit_relative_change': (
                       (total @ p).norm() / (initial_weight @ p).norm().clamp_min(1e-12)
                   ).item(),
                   'target_probes': measures}
            stats.setdefault(name, []).append(row)
            output[name + '.weight'] = module.weight.detach().cpu().contiguous().clone()
    return output, layers, stats, initial_targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sd_ckpt', default='model/FLUX.2-klein-4B')
    parser.add_argument('--edited_ckpt', required=True)
    parser.add_argument('--metadata', help='Base edit JSON; defaults to checkpoint path with .json suffix')
    parser.add_argument('--initial_ckpt', default=None,
                        help='MLP-SVD checkpoint defining the initial edit; defaults to edited_ckpt')
    parser.add_argument('--initial_metadata', default=None,
                        help='MLP-SVD JSON; defaults to initial checkpoint path with .json suffix')
    parser.add_argument('--save_path', default='logs/checkpoints')
    parser.add_argument('--file_name', default=None)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--layers', default=None, help='Subset of checkpoint layers, e.g. 2 or 0-4')
    parser.add_argument('--adversarial_lambda', type=float, default=1.0)
    parser.add_argument('--update_lambda', type=float, default=None)
    parser.add_argument('--protect_lambda', type=float, default=1.0)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--max_sequence_length', type=int, default=None,
                        help='Override sequence length; legacy metadata defaults to 512')
    args = parser.parse_args()
    if (args.rounds < 1 or not math.isfinite(args.adversarial_lambda)
            or args.adversarial_lambda <= 0 or not math.isfinite(args.protect_lambda)
            or args.protect_lambda <= 0):
        parser.error(
            'rounds, adversarial_lambda and protect_lambda must be positive; '
            'lambda values must be finite'
        )
    path = Path(args.edited_ckpt)
    meta_path = Path(args.metadata) if args.metadata else path.with_suffix('.json')
    metadata = json.loads(meta_path.read_text())
    initial_path = Path(args.initial_ckpt) if args.initial_ckpt else path
    initial_meta_path = (
        Path(args.initial_metadata)
        if args.initial_metadata
        else initial_path.with_suffix('.json')
    )
    initial_metadata = (
        metadata
        if initial_meta_path.resolve() == meta_path.resolve()
        else json.loads(initial_meta_path.read_text())
    )
    if initial_metadata.get('method') != 'mlp_target_svd':
        raise ValueError('Initial checkpoint metadata must come from mlp_svd.py')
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
    initial_state = (
        state
        if initial_path.resolve() == path.resolve()
        else load_file(str(initial_path), device='cpu')
    )
    pipeline = Flux2KleinPipeline.from_pretrained(args.sd_ckpt, torch_dtype=torch.bfloat16,
                                                  local_files_only=Path(args.sd_ckpt).is_dir()).to(args.device)
    pipeline.set_progress_bar_config(disable=True)
    output, layers, stats, initial_targets = run_edit(
        args, pipeline, metadata, state, initial_metadata, initial_state,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    result = dict(metadata, method='mlp_block_adversarial_v3', input_checkpoint=str(path.resolve()),
                  input_checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  initial_checkpoint=str(initial_path.resolve()),
                  initial_checkpoint_sha256=hashlib.sha256(initial_path.read_bytes()).hexdigest(),
                  initial_metadata=str(initial_meta_path.resolve()),
                  initial_targets=initial_targets,
                  model=args.sd_ckpt, adversarial_lambda=args.adversarial_lambda, rounds=args.rounds,
                  threshold=args.threshold, update_lambda=args.update_lambda,
                  protect_lambda=args.protect_lambda, attacked_layers=layers,
                  trace_resolution=args.trace_resolution, adversarial_stats=stats,
                  attack_description=(
                      'fixed other block state; AlphaEdit-style cumulative update '
                      'from the initial MLP-SVD weight'
                  ))
    save_file(output, str(dest))
    dest.with_suffix('.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(f'Saved {dest}', flush=True)


if __name__ == '__main__':
    main()
