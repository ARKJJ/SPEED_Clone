"""Selected-column attention capture for FLUX.2 double-stream blocks."""
import math

import torch


def manual_scaled_dot_product_attention(
    query,
    key,
    value,
    attention_mask=None,
):
    scale = 1.0 / math.sqrt(query.shape[-1])
    scores = query @ key.transpose(-2, -1) * scale
    if attention_mask is not None:
        if attention_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attention_mask, float("-inf"))
        else:
            scores = scores + attention_mask
    weights = torch.softmax(scores, dim=-1)
    return weights @ value, weights


class Flux2AttentionRecorder:
    """Mirror Flux2AttnProcessor while retaining selected key columns."""

    _attention_backend = None
    _parallel_config = None

    def __init__(self, target_token_indices):
        target_token_indices = tuple(int(index) for index in target_token_indices)
        if not target_token_indices:
            raise ValueError("target_token_indices must be nonempty")
        self.target_token_indices = target_token_indices
        self.last_selected_attention = None

    def clear(self):
        self.last_selected_attention = None

    def __call__(
        self,
        attn,
        hidden_states,
        encoder_hidden_states=None,
        attention_mask=None,
        image_rotary_emb=None,
        **_kwargs,
    ):
        from diffusers.models.transformers.transformer_flux2 import (
            _get_qkv_projections,
            apply_rotary_emb,
        )

        (
            query,
            key,
            value,
            encoder_query,
            encoder_key,
            encoder_value,
        ) = _get_qkv_projections(attn, hidden_states, encoder_hidden_states)

        query = attn.norm_q(query.unflatten(-1, (attn.heads, -1)))
        key = attn.norm_k(key.unflatten(-1, (attn.heads, -1)))
        value = value.unflatten(-1, (attn.heads, -1))

        if attn.added_kv_proj_dim is not None:
            encoder_query = attn.norm_added_q(
                encoder_query.unflatten(-1, (attn.heads, -1))
            )
            encoder_key = attn.norm_added_k(
                encoder_key.unflatten(-1, (attn.heads, -1))
            )
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))
            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)

        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        # Diffusers FLUX.2 processors use [batch, sequence, heads, head_dim].
        # The explicit softmax helper uses [batch, heads, query, key].
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)
        output, weights = manual_scaled_dot_product_attention(
            query,
            key,
            value,
            attention_mask=attention_mask,
        )
        if max(self.target_token_indices) >= weights.shape[-1]:
            raise ValueError("target token index exceeds attention key length")
        self.last_selected_attention = weights[:, :, :, self.target_token_indices]
        output = output.transpose(1, 2).flatten(2, 3).to(query.dtype)

        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = output.split_with_sizes(
                [
                    encoder_hidden_states.shape[1],
                    output.shape[1] - encoder_hidden_states.shape[1],
                ],
                dim=1,
            )
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
        else:
            hidden_states = output

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        if encoder_hidden_states is not None:
            return hidden_states, encoder_hidden_states
        return hidden_states


def install_attention_recorder(
    transformer,
    capture_block,
    target_token_indices,
):
    block_count = len(transformer.transformer_blocks)
    if not -block_count <= capture_block < block_count:
        raise ValueError(
            f"capture_block={capture_block} outside "
            f"[{-block_count}, {block_count - 1}]"
        )
    if capture_block < 0:
        capture_block += block_count
    recorder = Flux2AttentionRecorder(target_token_indices)
    transformer.transformer_blocks[capture_block].attn.set_processor(recorder)
    return recorder
