#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLUX2_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${FLUX2_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
SD_CKPT="${SD_CKPT:-model/FLUX.2-klein-4B}"
GPU_ID="${GPU_ID:-0}"

TARGET_CONCEPT="${TARGET_CONCEPT:-Katsushika Hokusai}"
ANCHOR_CONCEPT="${ANCHOR_CONCEPT:-painting}"
CONTENTS="${CONTENTS:-Van Gogh,Pixar,Wolf Kahn,Qian Xuan}"
PROMPT="${PROMPT:-}"
if [[ -z "${PROMPT}" ]]; then
  PROMPT='A painting by {}, featuring bold strokes, heavy paint texture, and expressive brushwork.'
fi

LAYERS="${LAYERS:-2}"
THRESHOLD="${THRESHOLD:-1e-5}"
ENERGY_FRACTION="${ENERGY_FRACTION:-0.9}"
REPLACE_INDICES="${REPLACE_INDICES:-all}"
RETAIN_TOKEN_SCOPE="${RETAIN_TOKEN_SCOPE:-all}"
TRACE_NUM_STEPS="${TRACE_NUM_STEPS:-4}"
TRACE_SEED="${TRACE_SEED:-0}"
EDIT_STEPS="${EDIT_STEPS:-all}"
UPDATE_MODE="${UPDATE_MODE:-joint}"
UPDATE_LAMBDA="${UPDATE_LAMBDA:-1.0}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-4}"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"

CHECKPOINT_DIR="${CHECKPOINT_DIR:-logs/checkpoints_dp_mlp_qualitative}"
SAVE_ROOT="${SAVE_ROOT:-logs/DP_MLP_qualitative}"
RUN_NAME="${RUN_NAME:-Katsushika_Hokusai_to_painting_dp_mlp_l${LAYERS}_${UPDATE_MODE}_lam${UPDATE_LAMBDA}}"
EDIT_CKPT="${EDIT_CKPT:-${CHECKPOINT_DIR}/${RUN_NAME}.safetensors}"

mkdir -p "${CHECKPOINT_DIR}" "${SAVE_ROOT}"

edit_args=(
  "${PYTHON_BIN}" mlp_svd_dp.py
  --sd_ckpt "${SD_CKPT}"
  --device cuda:0
  --target_concepts "${TARGET_CONCEPT}"
  --anchor_concepts "${ANCHOR_CONCEPT}"
  --retain_path data/style.csv
  --heads concept
  --save_path "${CHECKPOINT_DIR}"
  --file_name "${RUN_NAME}"
  --replace_indices "${REPLACE_INDICES}"
  --retain_token_scope "${RETAIN_TOKEN_SCOPE}"
  --layers "${LAYERS}"
  --threshold "${THRESHOLD}"
  --energy_fraction "${ENERGY_FRACTION}"
  --trace_num_steps "${TRACE_NUM_STEPS}"
  --trace_seed "${TRACE_SEED}"
  --edit_steps "${EDIT_STEPS}"
  --update_mode "${UPDATE_MODE}"
  --update_lambda "${UPDATE_LAMBDA}"
  --max_sequence_length "${MAX_SEQUENCE_LENGTH}"
)

echo "Generating DP-MLP checkpoint: ${EDIT_CKPT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${edit_args[@]}"

sample_args=(
  "${PYTHON_BIN}" sample.py
  --sd_ckpt "${SD_CKPT}"
  --device cuda:0
  --erase_type style
  --target_concept "${TARGET_CONCEPT}"
  --contents "${CONTENTS}"
  --prompts "${PROMPT}"
  --num_samples 1
  --batch_size 1
  --save_root "${SAVE_ROOT}"
  --total_timesteps "${TOTAL_TIMESTEPS}"
  --height 512
  --width 512
  --max_sequence_length "${MAX_SEQUENCE_LENGTH}"
  --overwrite
)

echo "Generating original images"
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${sample_args[@]}" --mode original

echo "Generating edited images"
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${sample_args[@]}" \
  --mode edit --edit_ckpt "${EDIT_CKPT}"

echo "Original images: ${SAVE_ROOT}"
echo "Edited images:   ${SAVE_ROOT}"
