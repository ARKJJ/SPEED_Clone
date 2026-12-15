#!/usr/bin/env bash
set -euo pipefail

# Double Proxy (DP) few-concept evaluation:
#   context_embedder edit -> template/COCO sampling -> CLIP score / FID

declare -A targets_map
declare -A anchors_map
declare -A contents_map

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLUX2_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${FLUX2_DIR}"

SD_CKPT="${SD_CKPT:-model/FLUX.2-klein-4B}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-logs/checkpoints_dp}"
SAVE_ROOT_BASE="${SAVE_ROOT_BASE:-logs/FLUX2_DP}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

# DP editor parameters. Defaults match Flux2/DP.py.
# For a token-aligned comparison with UCE, set REPLACE_INDICES=last and
# RETAIN_TOKEN_SCOPE=last. The all/all defaults preserve DP.py behavior.
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
REPLACE_INDICES="${REPLACE_INDICES:-all}"
RETAIN_TOKEN_SCOPE="${RETAIN_TOKEN_SCOPE:-all}"
EXPAND_PROMPTS="${EXPAND_PROMPTS:-false}"
CONCEPT_TYPE="${CONCEPT_TYPE:-}"

# Sampling and scoring parameters.
MODE="${MODE:-original,edit}"
NUM_SAMPLES="${NUM_SAMPLES:-10}"
BATCH_SIZE="${BATCH_SIZE:-10}"
COCO_NUM_SAMPLES="${COCO_NUM_SAMPLES:-1}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-4}"
SAMPLE_SEED="${SAMPLE_SEED:-0}"
HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-512}"
MAX_NUM="${MAX_NUM:-}"
COCO_PATH="${COCO_PATH:-data/mscoco.csv}"
COCO_MAX_NUM="${COCO_MAX_NUM:-}"
OVERWRITE="${OVERWRITE:-0}"
RUN_SCORE="${RUN_SCORE:-1}"
SCORE_ONLY="${SCORE_ONLY:-0}"
RUN_COCO="${RUN_COCO:-0}"

IFS=',' read -ra GPU_IDX <<< "${GPU_IDS:-0,1}"
IFS=',' read -ra erase_types <<< "${ERASE_TYPES:-instance}"

targets_map["instance"]="Snoopy;Snoopy, Mickey;Snoopy, Mickey, Spongebob"
anchors_map["instance"]="animal;animal;animal"
contents_map["instance"]="Snoopy, Mickey, Spongebob, Pikachu, Hello Kitty"
targets_map["style"]="Van Gogh;Katsushika Hokusai;Pixar"
anchors_map["style"]="painting;painting;painting"
contents_map["style"]="Van Gogh, Katsushika Hokusai, Pixar, Wolf Kahn, Qian Xuan"

mkdir -p "${CHECKPOINT_DIR}" "${SAVE_ROOT_BASE}"

trim() {
  echo "$1" | xargs
}

limited_target_name() {
  local target="$1"
  local num
  local limited_target

  num=$(echo "$target" | tr -cd ',' | wc -c)
  num=$((num + 1))
  limited_target=$(echo "$target" | awk -F', ' '{for (i=1; i<=NF && i<=5; i++) printf (i<NF && i<5 ? $i "_": $i)}')
  if [[ "$num" -gt 5 ]]; then
    limited_target="${limited_target}_${num}"
  fi
  echo "${limited_target}"
}

concept_type_for() {
  local erase_type="$1"

  if [[ -n "${CONCEPT_TYPE}" ]]; then
    echo "${CONCEPT_TYPE}"
  elif [[ "${erase_type}" == "style" ]]; then
    echo "art"
  else
    echo "object"
  fi
}

score_target() {
  local erase_type="$1"
  local target_path="$2"
  local contents="$3"
  local gpu_id="$4"
  local -a score_args

  if [[ "${RUN_SCORE}" != "1" ]]; then
    echo "RUN_SCORE=0; skipping CS/FID."
    return
  fi

  score_args=(
    "${PYTHON_BIN}" score_cal.py
    --contents "${contents}"
    --root_path "${target_path}"
    --sub_root "edit"
    --pretrained_path "data/pretrain/${erase_type}"
  )
  if [[ "${RUN_COCO}" == "1" ]]; then
    score_args+=(--coco_flat --coco_prompt_filenames)
  fi
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${score_args[@]}"
}

run_task() {
  local erase_type="$1"
  local target
  local anchor
  local gpu_id="$4"
  local save_root="$5"
  local limited_target
  local anchor_name
  local run_name
  local ckpt_path
  local target_root
  local contents
  local content_items
  local content
  local task_concept_type
  local expand_tag=""
  local replace_tag
  local -a dp_args
  local -a sample_args
  local -a coco_args

  target="$(trim "$2")"
  anchor="$(trim "$3")"
  limited_target="$(limited_target_name "$target")"
  anchor_name="${anchor:-null}"
  anchor_name="${anchor_name//, /_}"
  anchor_name="${anchor_name// /_}"
  task_concept_type="$(concept_type_for "${erase_type}")"
  replace_tag="${REPLACE_INDICES//[;,]/_}"
  [[ "${EXPAND_PROMPTS}" != "true" ]] || expand_tag="_expand"
  run_name="${erase_type}_${limited_target}_to_${anchor_name}_DP_tok${replace_tag}_retain${RETAIN_TOKEN_SCOPE}_len${MAX_SEQUENCE_LENGTH}_${TORCH_DTYPE}${expand_tag}"
  ckpt_path="${CHECKPOINT_DIR}/${run_name}.safetensors"
  target_root="${save_root}/${erase_type}"
  contents="${contents_map[$erase_type]}"
  if [[ "${RUN_COCO}" == "1" ]]; then
    contents="${contents}, coco"
  fi

  if [[ "${SCORE_ONLY}" == "1" ]]; then
    RUN_SCORE=1 score_target "${erase_type}" "${target_root}/${limited_target}" "${contents}" "${gpu_id}"
    return
  fi

  dp_args=(
    "${PYTHON_BIN}" DP.py
    --sd_ckpt "${SD_CKPT}"
    --device "cuda:0"
    --target_concepts "${target}"
    --anchor_concepts "${anchor}"
    --retain_path "data/${erase_type}.csv"
    --heads "concept"
    --save_path "${CHECKPOINT_DIR}"
    --file_name "${run_name}"
    --torch_dtype "${TORCH_DTYPE}"
    --max_sequence_length "${MAX_SEQUENCE_LENGTH}"
    --expand_prompts "${EXPAND_PROMPTS}"
    --concept_type "${task_concept_type}"
    --replace_indices "${REPLACE_INDICES}"
    --retain_token_scope "${RETAIN_TOKEN_SCOPE}"
  )

  echo "FLUX2 DP: editing [${erase_type}] [${limited_target} -> ${anchor:-null}] on GPU [${gpu_id}]"
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${dp_args[@]}"

  IFS=',' read -ra content_items <<< "${contents}"
  for content in "${content_items[@]}"; do
    content="$(trim "${content}")"
    if [[ -z "${content}" ]]; then
      continue
    fi

    if [[ "${content}" == "coco" ]]; then
      coco_args=(
        "${PYTHON_BIN}" sample2.py
        --sd_ckpt "${SD_CKPT}"
        --device "cuda:0"
        --torch_dtype "${TORCH_DTYPE}"
        --erase_type "${erase_type}"
        --target_concept "${limited_target}"
        --contents "coco"
        --mode "edit"
        --num_samples "${COCO_NUM_SAMPLES}"
        --batch_size "${BATCH_SIZE}"
        --save_root "${target_root}"
        --edit_ckpt "${ckpt_path}"
        --total_timesteps "${TOTAL_TIMESTEPS}"
        --max_sequence_length "${MAX_SEQUENCE_LENGTH}"
        --seed "${SAMPLE_SEED}"
        --height "${HEIGHT}"
        --width "${WIDTH}"
        --coco_path "${COCO_PATH}"
        --flat_coco_edit
        --coco_prompt_filenames
      )
      if [[ -n "${COCO_MAX_NUM}" ]]; then
        coco_args+=(--max_num "${COCO_MAX_NUM}")
      fi
      if [[ "${OVERWRITE}" == "1" ]]; then
        coco_args+=(--overwrite)
      fi
      CUDA_VISIBLE_DEVICES="${gpu_id}" "${coco_args[@]}"
    else
      sample_args=(
        "${PYTHON_BIN}" sample.py
        --sd_ckpt "${SD_CKPT}"
        --device "cuda:0"
        --torch_dtype "${TORCH_DTYPE}"
        --erase_type "${erase_type}"
        --target_concept "${limited_target}"
        --contents "${content}"
        --mode "${MODE}"
        --num_samples "${NUM_SAMPLES}"
        --batch_size "${BATCH_SIZE}"
        --save_root "${target_root}"
        --edit_ckpt "${ckpt_path}"
        --total_timesteps "${TOTAL_TIMESTEPS}"
        --max_sequence_length "${MAX_SEQUENCE_LENGTH}"
        --seed "${SAMPLE_SEED}"
        --height "${HEIGHT}"
        --width "${WIDTH}"
      )
      if [[ "${OVERWRITE}" == "1" ]]; then
        sample_args+=(--overwrite)
      fi
      CUDA_VISIBLE_DEVICES="${gpu_id}" "${sample_args[@]}"
    fi
  done

  score_target "${erase_type}" "${target_root}/${limited_target}" "${contents}" "${gpu_id}"
  echo "Checkpoint: ${ckpt_path}"
  echo "Images:     ${target_root}/${limited_target}"
}

required=()
if [[ "${SCORE_ONLY}" != "1" ]]; then
  required+=(DP.py sample.py sample2.py data/instance.csv data/style.csv "${SD_CKPT}")
  if [[ "${RUN_COCO}" == "1" ]]; then
    required+=("${COCO_PATH}")
  fi
fi
if [[ "${RUN_SCORE}" == "1" || "${SCORE_ONLY}" == "1" ]]; then
  required+=(score_cal.py)
fi
for required_path in "${required[@]}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Missing required path: ${required_path}" >&2
    exit 1
  fi
done

NUM_GPUS=${#GPU_IDX[@]}
gpu_idx=0
save_root="${SAVE_ROOT_BASE}/few_concept"

for erase_type in "${erase_types[@]}"; do
  if [[ -z "${targets_map[$erase_type]+x}" ]]; then
    echo "Unsupported erase type: ${erase_type}" >&2
    exit 1
  fi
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
