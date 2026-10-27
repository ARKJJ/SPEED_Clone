# Qwen-Image 2.1 MLP editing

This directory contains a separate first-pass editor for the official
Diffusers `QwenImage21Pipeline`.

Qwen-Image 2.1 stores its image MLPs under
`transformer_blocks.<index>.img_mlp`. The editor selects the image MLP output
projection `transformer_blocks.<index>.img_mlp.out`, traces the final semantic
text token at every denoising step (20 by default), and applies the projected
closed-form MLP update to `img_mlp.out.weight`.

The edit order matches the Flux MLP workflow: anchor traces are collected
once from the base model, retain second moments are accumulated once from the
base model, and target traces are recomputed immediately before each layer
update. Traces are moved to CPU as soon as the hook captures them; only the
current layer's target statistics and retain covariance are moved to the GPU
for the solve.

The editor modifies only `img_mlp.out`, not the MLP input or gate projections.

Example:

```bash
CUDA_VISIBLE_DEVICES=0 python SPEED-main/Flux/QwenImage21/mlp.py \
  --model_id Qwen/Qwen-Image-2.1 \
  --device cuda:0 \
  --target_concepts "Snoopy" \
  --anchor_concepts "cat" \
  --retain_path SPEED-main/Flux/data/instance.csv \
  --heads concept \
  --layer_start 16 \
  --layer_end 32 \
  --update_lambda 1 \
  --threshold 3e-2 \
  --save_path logs/checkpoints \
  --file_name qwenimage21_Snoopy_to_cat
```

The exact installed Diffusers version must provide `QwenImage21Pipeline` and
an accessible `tokenizer` (or `processor.tokenizer`). The script prints every
matched `transformer_blocks.*.img_mlp.out` module and its weight shape before
tracing.
This is a source/runtime compatibility check, not proof that the edit
semantically erases a concept.

The traced position follows the actual Qwen-Image 2.1 `prompt_template_t2i`
path. The final prompt subtoken is first located in the full template-token
sequence, then shifted by the pipeline's `_drop_idx`, which removes the system
hidden-state rows before the text embeddings enter the Transformer. The
resulting post-system-drop index is used at the hooked MLP input and is
validated against the observed sequence length.
For each prompt, the first trace also prints the full template token list, the
post-system-drop text-token sequence, and the selected text token. It does not
print image latent positions as if they were tokenizer tokens.
Target, anchor, and retain prompts all use this same final-semantic-token
policy.
The trace explicitly disables KV cache so every selected position is captured
at every requested denoising step. The selected image MLP projection is shared
across image tokens, so the resulting weight update also affects image-token
computation. Anchor activations remain in CPU memory between layer updates so
they are not recomputed after the model changes.

Sampling:

```bash
CUDA_VISIBLE_DEVICES=0 python QwenImage21/sample.py \
  --model_id /SPEED/models/Qwen-Image-2.1 \
  --edit_ckpt logs/checkpoints/qwenimage21_Snoopy_to_dog_retain_Pikachu_Mickey.safetensors \
  --mode original,edit \
  --prompts "a photo of Snoopy;Snoopy standing in a park" \
  --seed 0 \
  --num_samples 2 \
  --num_inference_steps 20 \
  --height 512 \
  --width 512 \
  --device cuda:0 \
  --save_root logs/samples/qwenimage21_Snoopy
```

The sampler writes original images to `original/`, edited images to `edit/`,
and side-by-side comparisons to `combine/`. The original and edited calls use
the same prompt and seed; this controls the random initialization but does not
by itself prove semantic erasure.

CUDA_VISIBLE_DEVICES=0 python QwenImage21/mlp.py \
  --model_id /SPEED/models/Qwen-Image-2.1 \
  --device cuda:0 \
  --target_concepts "Snoopy" \
  --anchor_concepts "dog" \
  --retain_path data/retain_pikachu_mickey.csv \
  --heads concept \
  --trace_num_steps 20 \
  --update_lambda 0.1 \
  --threshold 1e-2 \
  --save_path logs/checkpoints \
  --file_name qwenimage21_Snoopy_to_dog_retain_Pikachu_Mickey

  CUDA_VISIBLE_DEVICES=0 python QwenImage21/sample.py \
  --model_id /SPEED/models/Qwen-Image-2.1 \
  --edit_ckpt logs/checkpoints/qwenimage21_Snoopy_to_dog_retain_Pikachu_Mickey.safetensors \
  --mode original,edit \
  --prompts "a photo of Mickey;Mickey standing in a park" \
  --seed 0 \
  --num_samples 2 \
  --num_inference_steps 20 \
  --height 512 \
  --width 512 \
  --device cuda:0 \
  --save_root QwenImage21/logs/samples/qwenimage21_Snoopy
