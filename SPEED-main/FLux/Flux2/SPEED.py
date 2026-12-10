"""SPEED's original editing procedure adapted to FLUX.2 context_embedder."""
import json
import argparse
import gc
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
from kmeans_pytorch import kmeans
from safetensors.torch import save_file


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
        raise ValueError("SPEED requires nonempty concepts, including anchors")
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


def generate_perturbed_embs(ret_embs, P, erase_weight, num_per_sample, mini_batch=8):
    ret_embs = ret_embs.squeeze(1)
    out_embs, norm_list = [], []
    for i in range(0, ret_embs.size(0), mini_batch):
        mini_ret_embs = ret_embs[i:i + mini_batch]
        for _ in range(num_per_sample):
            noise = torch.randn_like(mini_ret_embs)
            perturbed_embs = mini_ret_embs + noise @ P
            out_embs.append(perturbed_embs)
            norm_list.append(torch.matmul(perturbed_embs, erase_weight.T).norm(dim=1))
    out_embs = torch.cat(out_embs, dim=0)
    norm_list = torch.cat(norm_list, dim=0)
    return out_embs[norm_list > norm_list.mean()].unsqueeze(1)


def speed_update(layer_weight, target_emb_list, anchor_emb_list, last_ret_embs, K2, args, chunk_size=128):
    """Original SPEED matrix updates using Flux2 embeddings and projection."""
    emb_size = layer_weight.shape[1]
    I = torch.eye(emb_size, device=layer_weight.device)
    I2 = torch.eye(len(K2.T), device=layer_weight.device)
    target_matrix = torch.cat(target_emb_list, dim=0).T
    anchor_matrix = torch.cat(anchor_emb_list, dim=0).T
    num_targets = len(target_emb_list)
    sum_target_target = (target_matrix @ target_matrix.T).div_(num_targets)
    sum_anchor_target = (anchor_matrix @ target_matrix.T).div_(num_targets)
    last_ret_embs = last_ret_embs[torch.randperm(last_ret_embs.size(0))]

    erase_weight = layer_weight @ (sum_anchor_target - sum_target_target) @ (I + sum_target_target).inverse()
    (U0, S0, V0) = torch.svd(layer_weight)
    P0_min = V0[:, -1:] @ V0[:, -1:].T
    if args.aug_num > 0 and not args.disable_filter:
        weight_norm_init = torch.matmul(last_ret_embs.squeeze(1), erase_weight.T).norm(dim=1)
        layer_ret_embs = last_ret_embs[weight_norm_init > weight_norm_init.mean()]
    else:
        layer_ret_embs = last_ret_embs

    sum_ret_ret, valid_num = [], 0
    for j in range(0, len(layer_ret_embs), chunk_size):
        chunk_ret_embs = layer_ret_embs[j:j + chunk_size]
        if args.aug_num > 0:
            chunk_ret_embs = torch.cat(
                [chunk_ret_embs, generate_perturbed_embs(chunk_ret_embs, P0_min, erase_weight, num_per_sample=args.aug_num)], dim=0
            )
        valid_num += chunk_ret_embs.shape[0]
        # A 7680×7680 outer product per sample exceeds GPU memory when
        # materialized for an entire original SPEED chunk. Accumulate the
        # same uncentered second moment in batches; DPA chunking is unchanged.
        chunk_sum = torch.zeros_like(sum_target_target)
        for start in range(0, len(chunk_ret_embs), 8):
            batch = chunk_ret_embs[start:start + 8]
            chunk_sum += (batch.transpose(1, 2) @ batch).sum(0)
        sum_ret_ret.append(chunk_sum)
    sum_ret_ret = torch.stack(sum_ret_ret, dim=0).sum(0) / valid_num
    U, S, V = torch.svd(sum_ret_ret)
    P = U[:, S < args.threshold] @ U[:, S < args.threshold].T
    M = (sum_target_target @ P + args.retain_scale * I).inverse()
    delta_weight = layer_weight @ (sum_anchor_target - sum_target_target) @ P @ (I - M @ K2 @ (K2.T @ P @ M @ K2 + args.lamb * I2).inverse() @ K2.T @ P) @ M
    stats = {'retain_samples': valid_num, 'protected_dimensions': int((S >= args.threshold).sum()),
             'editable_dimensions': int((S < args.threshold).sum())}
    return delta_weight, stats


@torch.no_grad()
def edit_model(args, target_concepts, anchor_concepts, retain_texts, chunk_size=128, device="cuda"):
    pipeline = Flux2KleinPipeline.from_pretrained(
        args.model_id, vae=None, transformer=None, torch_dtype=torch.bfloat16,
        local_files_only=Path(args.model_id).is_dir()).to(device)
    null_hidden = pipeline.encode_prompt(prompt='', device=device, max_sequence_length=args.max_sequence_length)[0][0].float()
    cluster_ids, cluster_centers = kmeans(X=null_hidden[1:], num_clusters=3, distance='euclidean', device=device)
    K2 = torch.cat([null_hidden[[0], :], cluster_centers.to(device)], dim=0).T

    target_emb_list, anchor_emb_list = [], []
    for concept, anchor in zip(target_concepts, anchor_concepts):
        target_embs = pipeline.encode_prompt(prompt=concept, device=device, max_sequence_length=args.max_sequence_length)[0][0]
        anchor_embs = pipeline.encode_prompt(prompt=anchor, device=device, max_sequence_length=args.max_sequence_length)[0][0]
        if args.target_token_scope == 'all':
            target_embs = target_embs.float()
            anchor_embs = anchor_embs.float()
        elif args.target_token_scope == 'original_all':
            target_embs = target_embs[1:, :].float()
            anchor_embs = anchor_embs[1:, :].float()
        else:
            target_index = content_token_indices(pipeline.tokenizer, concept, args.max_sequence_length)[-1]
            anchor_index = content_token_indices(pipeline.tokenizer, anchor, args.max_sequence_length)[-1] if anchor else 0
            target_embs = target_embs[[target_index], :].float()
            anchor_embs = anchor_embs[[anchor_index], :].float()
        target_emb_list.append(target_embs)
        anchor_emb_list.append(anchor_embs)

    retain_texts = [text for text in retain_texts if not any(
        re.search(r'\b' + re.escape(concept.lower()) + r'\b', text.lower()) for concept in target_concepts)]
    assert len(retain_texts) + len(target_concepts) == len(set(retain_texts + target_concepts))
    last_ret_embs = []
    for text in retain_texts:
        ret_embs = pipeline.encode_prompt(prompt=text, device=device, max_sequence_length=args.max_sequence_length)[0]
        if retain_texts == ['']:
            last_ret_embs.append(ret_embs[:, 1:, :].permute(1, 0, 2).float())
        else:
            index = content_token_indices(pipeline.tokenizer, text, args.max_sequence_length)[-1]
            last_ret_embs.append(ret_embs[:, index, :].unsqueeze(1).float())
    last_ret_embs = torch.cat(last_ret_embs)
    del pipeline
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    projection = load_projection(args.model_id, torch.float32, device)
    layer_weight = projection.weight.detach()
    delta_weight, stats = speed_update(layer_weight, target_emb_list, anchor_emb_list,
                                       last_ret_embs, K2, args, chunk_size)
    stats['retain_token_samples'] = len(last_ret_embs)
    edit_dict = {'context_embedder.weight': layer_weight + delta_weight}
    return edit_dict, stats


def main():
    parser = argparse.ArgumentParser(description='SPEED for FLUX.2-klein')
    parser.add_argument('--sd_ckpt', '--model_id', dest='model_id', default=DEFAULT_MODEL)
    parser.add_argument('--save_path', '--save_dir', dest='save_dir', default='logs/checkpoints')
    parser.add_argument('--file_name', '--exp_name', dest='exp_name', default='flux2_SPEED')
    parser.add_argument('--target_concepts', '--edit_concepts', dest='target_concepts', required=True)
    parser.add_argument('--anchor_concepts', '--guide_concepts', dest='anchor_concepts', required=True)
    parser.add_argument('--retain_path', type=Path)
    parser.add_argument('--heads', default='concept')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--torch_dtype', choices=['float32'], default='float32')
    parser.add_argument('--max_sequence_length', type=int, default=512)
    parser.add_argument('--target_token_scope', choices=['last', 'original_all', 'all'], default='last')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--aug_num', type=int, default=10)
    parser.add_argument('--disable_filter', action='store_true')
    parser.add_argument('--threshold', type=float, default=0.1)
    parser.add_argument('--retain_scale', type=float, default=1.0)
    parser.add_argument('--lamb', type=float, default=0.0)
    parser.add_argument('--chunk_size', type=int, default=128)
    args = parser.parse_args()
    target_concepts = [con.strip() for con in args.target_concepts.split(',')]
    anchor_concepts = [con.strip() for con in args.anchor_concepts.split(',')]
    if len(anchor_concepts) == 1:
        anchor_concepts = anchor_concepts * len(target_concepts)
    else:
        assert len(target_concepts) == len(anchor_concepts)
    retain_texts = []
    if args.retain_path is not None:
        df = pd.read_csv(args.retain_path)
        for head in args.heads.split(','):
            retain_texts += df[head.strip()].unique().tolist()
    else:
        retain_texts.append('')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    edit_dict, stats = edit_model(args, target_concepts, anchor_concepts, retain_texts,
                                  chunk_size=args.chunk_size, device=args.device)
    save_path = Path(args.save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    save_file({name: value.cpu().contiguous() for name, value in edit_dict.items()},
              str(save_path / (args.exp_name + '.safetensors')))
    metadata = {'method': 'SPEED', 'layer': 'context_embedder.weight', 'targets': target_concepts,
                'anchors': anchor_concepts, 'retain': retain_texts, 'parameters': vars(args),
                'retain_token_scope': 'last' if retain_texts != [''] else 'null_content',
                'statistics': stats, 'text_encoding_dtype': 'bfloat16', 'edit_dtype': 'float32',
                'retain_projection': 'original FP32 per-sample outer-product accumulation and SVD'}
    (save_path / (args.exp_name + '.json')).write_text(json.dumps(metadata, indent=2, ensure_ascii=False, default=str) + '\n')
    print(json.dumps(metadata, indent=2, ensure_ascii=False, default=str), flush=True)


if __name__ == '__main__':
    main()
