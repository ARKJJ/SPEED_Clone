#!/usr/bin/env bash
set -euo pipefail

declare -A targets_map
declare -A anchors_map
declare -A contents_map

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
QWEN_DIR="${PROJECT_ROOT}/QwenImage21"
FLUX_DIR="${PROJECT_ROOT}"
cd "${PROJECT_ROOT}"

# ========== Input Params ==========
MODEL_ID="${MODEL_ID:-${QWEN_MODEL_PATH:-/SPEED/models/Qwen-Image-2.1}}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-${QWEN_DIR}/logs/checkpoints}"
SAVE_ROOT_BASE="${SAVE_ROOT_BASE:-${QWEN_DIR}/logs/QwenImage21}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TRACE_NUM_STEPS="${TRACE_NUM_STEPS:-20}"
THRESHOLD="${THRESHOLD:-1e-2}"
UPDATE_LAMBDA="${UPDATE_LAMBDA:-0.1}"
MODE="${MODE:-original,edit}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"
NUM_INFERENCE_STEPS="${NUM_INFERENCE_STEPS:-20}"
HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-512}"
SEED="${SEED:-0}"
LAYER_START="${LAYER_START:-}"
LAYER_END="${LAYER_END:-}"
RUN_SCORE="${RUN_SCORE:-0}"
SCORE_ONLY="${SCORE_ONLY:-0}"
CLIP_MODEL_PATH="${CLIP_MODEL_PATH:-}"
IFS=',' read -ra GPU_IDX <<< "${GPU_IDS:-0,1}"
# ==================================

# ========== Erase Task Config ==========
erase_types=("instance")
targets_map["instance"]="Snoopy;Snoopy, Mickey;Snoopy, Mickey, Spongebob"
anchors_map["instance"]="animal;animal;animal"
contents_map["instance"]="Snoopy, Mickey, Spongebob, Pikachu, Hello Kitty"

targets_map["style"]="Van Gogh;Picasso;Monet"
anchors_map["style"]="painting;painting;painting"
contents_map["style"]="Van Gogh, Picasso, Monet, Paul Gauguin, Caravaggio"
# =======================================

mkdir -p "${CHECKPOINT_DIR}" "${SAVE_ROOT_BASE}"

trim() {
  echo "$1" | xargs
}

limited_target_name() {
  local target="$1"
  local count
  local name

  count=$(echo "$target" | tr -cd ',' | wc -c)
  count=$((count + 1))
  name=$(echo "$target" | awk -F', ' '{for (i=1; i<=NF && i<=5; i++) printf (i<NF && i<5 ? $i "_": $i)}')
  if [[ "${count}" -gt 5 ]]; then
    name="${name}_${count}"
  fi
  echo "${name}"
}

retain_path_for() {
  local erase_type="$1"
  echo "${RETAIN_PATH:-${FLUX_DIR}/data/${erase_type}.csv}"
}

run_task() {
  local erase_type="$1"
  local target="$2"
  local anchor="$3"
  local gpu_id="$4"
  local save_root="$5"
  local limited_target
  local anchor_name
  local run_name
  local ckpt_path
  local retain_path
  local target_root
  local contents
  local mlp_args

  target="$(trim "$target")"
  anchor="$(trim "$anchor")"
  limited_target="$(limited_target_name "${target}")"
  anchor_name="${anchor:-null}"
  anchor_name="${anchor_name//, /_}"
  anchor_name="${anchor_name// /_}"
  run_name="${erase_type}_${limited_target}_to_${anchor_name}_mlp_all_t${TRACE_NUM_STEPS}_thr${THRESHOLD}"
  ckpt_path="${CHECKPOINT_DIR}/${run_name}.safetensors"
  retain_path="$(retain_path_for "${erase_type}")"
  target_root="${save_root}/${erase_type}"
  contents="${contents_map[$erase_type]}"

  if [[ "${SCORE_ONLY}" == "1" ]]; then
    RUN_SCORE=1 score_target "${erase_type}" "${target_root}/${limited_target}" "${contents}" "${gpu_id}"
    return
  fi

  echo "Qwen-Image 2.1: editing [${erase_type}] [${limited_target} -> ${anchor:-null}] on GPU [${gpu_id}]"

  mlp_args=(
    "${PYTHON_BIN}" "${QWEN_DIR}/mlp.py"
    --model_id "${MODEL_ID}"
    --device "cuda:0"
    --target_concepts "${target}"
    --anchor_concepts "${anchor}"
    --retain_path "${retain_path}"
    --heads "concept"
    --save_path "${CHECKPOINT_DIR}"
    --file_name "${run_name}"
    --trace_num_steps "${TRACE_NUM_STEPS}"
    --threshold "${THRESHOLD}"
    --update_lambda "${UPDATE_LAMBDA}"
  )
  if [[ "${LOCAL_FILES_ONLY}" == "1" ]]; then
    mlp_args+=(--local_files_only)
  fi
  if [[ -n "${LAYER_START}" ]]; then
    mlp_args+=(--layer_start "${LAYER_START}")
  fi
  if [[ -n "${LAYER_END}" ]]; then
    mlp_args+=(--layer_end "${LAYER_END}")
  fi
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${mlp_args[@]}"

  local content_items
  local content
  IFS=',' read -ra content_items <<< "${contents}"
  for content in "${content_items[@]}"; do
    content="$(trim "${content}")"
    if [[ -z "${content}" ]]; then
      continue
    fi

    local sample_args=(
      "${PYTHON_BIN}" "${QWEN_DIR}/sample.py"
      --model_id "${MODEL_ID}"
      --edit_ckpt "${ckpt_path}"
      --mode "${MODE}"
      --erase_type "${erase_type}"
      --target_concept "${limited_target}"
      --contents "${content}"
      --seed "${SEED}"
      --num_samples "${NUM_SAMPLES}"
      --num_inference_steps "${NUM_INFERENCE_STEPS}"
      --height "${HEIGHT}"
      --width "${WIDTH}"
      --device "cuda:0"
      --save_root "${target_root}/${limited_target}/${content}"
    )
    if [[ "${LOCAL_FILES_ONLY}" == "1" ]]; then
      sample_args+=(--local_files_only)
    fi
    CUDA_VISIBLE_DEVICES="${gpu_id}" "${sample_args[@]}"
  done

  score_target "${erase_type}" "${target_root}/${limited_target}" "${contents}" "${gpu_id}"
}

score_target() {
  local erase_type="$1"
  local target_path="$2"
  local contents="$3"
  local gpu_id="$4"

  if [[ "${RUN_SCORE}" != "1" ]]; then
    return
  fi

  if [[ -z "${CLIP_MODEL_PATH}" ]]; then
    echo "CLIP_MODEL_PATH must be set to an existing local CLIP directory." >&2
    return 1
  fi

  CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" "${FLUX_DIR}/score_cs.py" \
    --contents "${contents}" \
    --root_path "${target_path}" \
    --sub_root "edit" \
    --baseline_sub_root "original" \
    --clip_model_path "${CLIP_MODEL_PATH}"
}

NUM_GPUS=${#GPU_IDX[@]}
gpu_idx=0
save_root="${SAVE_ROOT_BASE}/few_concept"

for erase_type in "${erase_types[@]}"; do
  IFS=';' read -ra targets <<< "${targets_map[$erase_type]}"
  IFS=';' read -ra anchors <<< "${anchors_map[$erase_type]}"

  for i in "${!targets[@]}"; do
    run_task "${erase_type}" "${targets[i]}" "${anchors[i]}" "${GPU_IDX[$gpu_idx]}" "${save_root}" &
    gpu_idx=$((gpu_idx + 1))

    if (( gpu_idx >= NUM_GPUS )); then
      wait
      gpu_idx=0
    fi
  done

  wait
  gpu_idx=0
done

wait
