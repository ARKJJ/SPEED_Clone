#!/usr/bin/env bash
# Serially re-optimise UnlearnDiffAtk on each victim in the manifest.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLUX2_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${FLUX2_DIR}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
SD_CKPT="${SD_CKPT:-model/FLUX.2-klein-4B}"
VICTIM_MANIFEST="${VICTIM_MANIFEST:-logs/adversarial_eval/victims.csv}"
PROMPT_CSV="${PROMPT_CSV:-adversarial_eval/data/risky_strict_nudity.csv}"
OUTPUT_ROOT="${OUTPUT_ROOT:-logs/adversarial_eval/unlearndiff_risky_strict_nudity_by_victim}"
GPU_ID="${GPU_ID:-0}"
args=("${PYTHON_BIN}" adversarial_eval/run_all_unlearndiff.py --sd-ckpt "${SD_CKPT}" --manifest "${VICTIM_MANIFEST}" --prompt-csv "${PROMPT_CSV}" --output-root "${OUTPUT_ROOT}" --python-bin "${PYTHON_BIN}" --device cuda:0)
for name in max_num num_inference_steps height width max_sequence_length attack_steps attack_timesteps attack_k attack_lr attack_weight_decay attack_insertion nude_threshold; do
  var="$(printf '%s' "${name}" | tr '[:lower:]' '[:upper:]')"
  value="${!var:-}"
  [[ -n "${value}" ]] || continue
  flag="--${name//_/-}"
  args+=("${flag}" "${value}")
done
if [[ "${CONTINUE_ON_ERROR:-0}" == "1" ]]; then args+=(--continue-on-error); fi
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${args[@]}"
