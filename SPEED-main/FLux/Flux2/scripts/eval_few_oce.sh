#!/usr/bin/env bash
set -euo pipefail

# OCE few-concept evaluation:
#   weights -> template/COCO sampling -> CLIP score / FID against data/pretrain originals

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLUX2_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${FLUX2_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
SD_CKPT="${SD_CKPT:-model/FLUX.2-klein-4B}"
GPU_ID="${GPU_ID:-0}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-logs/checkpoints}"
SAVE_ROOT="${SAVE_ROOT:-logs/FLUX2_OCE}"
ORIGINAL_ROOT="${ORIGINAL_ROOT:-data/pretrain}"
INSTANCE_CSV="${INSTANCE_CSV:-data/instance.csv}"
STYLE_CSV="${STYLE_CSV:-data/style.csv}"
COCO_PATH="${COCO_PATH:-data/mscoco.csv}"
CG_PATH="Cg_flux2.pt"

MODE="${MODE:-edit}"
OVERWRITE="${OVERWRITE:-0}"
REUSE_CHECKPOINT="${REUSE_CHECKPOINT:-0}"
RUN_SCORE="${RUN_SCORE:-0}"
CHECK_IMAGES="${CHECK_IMAGES:-1}"
AUTO_COMPUTE_CG="${AUTO_COMPUTE_CG:-1}"
DRY_RUN="${DRY_RUN:-0}"
RUN_OCE="${RUN_OCE:-1}"
RUN_TEMPLATE="${RUN_TEMPLATE:-1}"
RUN_COCO="${RUN_COCO:-1}"
COCO_MAX_NUM="${COCO_MAX_NUM:-}"
COCO_FLAT_EDIT="${COCO_FLAT_EDIT:-1}"
COCO_PROMPT_FILENAMES="${COCO_PROMPT_FILENAMES:-1}"

ERASE_SCALE="${ERASE_SCALE:-}"
PRESERVE_GLOBAL_SCALE="${PRESERVE_GLOBAL_SCALE:-}"
PRESERVE_CONCEPT_SCALE="${PRESERVE_CONCEPT_SCALE:-}"
LAMB="${LAMB:-}"
EXPAND_PROMPTS="${EXPAND_PROMPTS:-}"

NUM_SAMPLES="${NUM_SAMPLES:-10}"
BATCH_SIZE="${BATCH_SIZE:-10}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-4}"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
SEED="${SEED:-0}"
HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-512}"

template_contents_for() {
  case "$1" in
    instance) echo "Snoopy, Mickey, SpongeBob, Pikachu, Hello Kitty" ;;
    style) echo "Van Gogh, Katsushika Hokusai, Pixar, wolf Kahn, Qian Xuan" ;;
    *) return 1 ;;
  esac
}

contents_for() {
  local contents=""
  if [[ "${RUN_TEMPLATE}" == "1" ]]; then
    contents="$(template_contents_for "$1")"
  fi
  if [[ "${RUN_COCO}" == "1" ]]; then
    contents="${contents:+${contents}, }coco"
  fi
  echo "${contents}"
}

concept_type_for() {
  case "$1" in
    instance) echo "object" ;;
    style) echo "art" ;;
    *) return 1 ;;
  esac
}

preserve_csv_for() {
  case "$1" in
    instance) echo "${INSTANCE_CSV}" ;;
    style) echo "${STYLE_CSV}" ;;
    *) return 1 ;;
  esac
}

erase_scale_for() {
  case "$1" in
    instance) echo "2000" ;;
    style) echo "500" ;;
    *) return 1 ;;
  esac
}

preserve_global_scale_for() {
  echo "10"
}

preserve_concept_scale_for() {
  case "$1" in
    instance) echo "1" ;;
    style) echo "1" ;;
    *) return 1 ;;
  esac
}

lamb_for() {
  echo "10"
}

expand_prompts_for() {
  case "$1" in
    instance) echo "false" ;;
    style) echo "false" ;;
    *) return 1 ;;
  esac
}

trim() {
  echo "$1" | xargs
}

limited_target_name() {
  local target="$1"
  target="${target//, /_}"
  echo "${target// /}"
}

preserve_for_targets() {
  local csv_path="$1"
  "${PYTHON_BIN}" - "${csv_path}" "$2" <<'PY'
import csv
import re
import sys

path, raw_targets = sys.argv[1:3]
targets = [item.strip() for item in raw_targets.split(",") if item.strip()]
with open(path, newline="", encoding="utf-8-sig") as stream:
    concepts = [
        row["concept"].strip()
        for row in csv.DictReader(stream)
        if (row.get("concept") or "").strip()
    ]
preserve = [
    concept for concept in concepts
    if not any(re.search(rf"\b{re.escape(target)}\b", concept, re.I)
               for target in targets)
]
print(";".join(preserve))
PY
}

run_cuda() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%q ' "${GPU_ID}"
    printf '%q ' "$@"
    printf '\n'
  else
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "$@"
  fi
}

ensure_cg() {
  if [[ -f "${CG_PATH}" ]]; then
    return
  fi
  if [[ "${AUTO_COMPUTE_CG}" != "1" ]]; then
    echo "Missing OCE global prior: ${CG_PATH}; run compute_Cg_flux2.py first." >&2
    exit 1
  fi
  if [[ ! -f compute_Cg_flux2.py ]]; then
    echo "Missing Cg precompute script: compute_Cg_flux2.py" >&2
    exit 1
  fi
  echo "Computing OCE global prior: ${CG_PATH}"
  run_cuda "${PYTHON_BIN}" compute_Cg_flux2.py
  if [[ "${DRY_RUN}" != "1" && ! -f "${CG_PATH}" ]]; then
    echo "Cg precompute did not produce ${CG_PATH}" >&2
    exit 1
  fi
}

check_edit_complete() {
  local erase_type="$1"
  local score_root="$2"
  local contents="$3"
  local samples="$4"
  local coco_count="$5"
  local coco_flat="$6"

  "${PYTHON_BIN}" - "${erase_type}" "${score_root}" "${contents}" "${samples}" "${coco_count}" "${coco_flat}" <<'PY'
import sys
from pathlib import Path

from template import template_dict

erase_type, score_root, raw_contents, raw_samples, raw_coco_count, raw_coco_flat = sys.argv[1:7]
contents = [item.strip() for item in raw_contents.split(",") if item.strip()]

for content in contents:
    expected = (
        int(raw_coco_count)
        if content == "coco"
        else len(template_dict[erase_type]) * int(raw_samples)
    )
    image_dir = Path(score_root) / content
    if content != "coco" or raw_coco_flat != "1":
        image_dir = image_dir / "edit"
    actual = sum(
        path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
        for path in image_dir.iterdir()
    ) if image_dir.is_dir() else 0
    if actual != expected:
        raise SystemExit(
            f"Incomplete edit images for {content}: expected {expected}, got {actual} in {image_dir}"
        )
    print(f"Complete edit images: {content} ({actual})")
PY
}

coco_image_count() {
  "${PYTHON_BIN}" - "${COCO_PATH}" "${COCO_MAX_NUM}" <<'PY'
import csv
import sys

path, raw_limit = sys.argv[1:3]
limit = int(raw_limit) if raw_limit else None
with open(path, newline="", encoding="utf-8-sig") as stream:
    rows = list(csv.DictReader(stream))
print(len(rows) if limit is None else min(len(rows), limit))
PY
}

check_preflight() {
  local erase_type="$1"
  local contents="$2"
  local content
  local content_items

  if [[ "${RUN_SCORE}" != "1" ]]; then
    return
  fi
  IFS=',' read -ra content_items <<< "${contents}"
  for content in "${content_items[@]}"; do
    content="$(trim "${content}")"
    if [[ "${content}" == "coco" ]]; then
      local original_dir="${ORIGINAL_ROOT}/coco/coco/original"
    else
      local original_dir="${ORIGINAL_ROOT}/${erase_type}/${content}/original"
    fi
    if [[ ! -d "${original_dir}" ]]; then
      echo "Missing original-image baseline: ${original_dir}" >&2
      exit 1
    fi
  done
}

run_task() {
  local erase_type="$1"
  local raw_target="$2"
  local anchor="$3"
  local target contents check_contents preserve_concepts target_concepts
  local limited_target run_name ckpt_path sample_root score_root
  local task_erase_scale task_global_scale task_concept_scale
  local task_lamb task_expand_prompts template_contents coco_count coco_flat
  local preserve_csv
  local sample_args coco_args score_args

  target="$(trim "${raw_target}")"
  contents="$(contents_for "${erase_type}")"
  template_contents="$(template_contents_for "${erase_type}")"
  check_contents=""
  if [[ "${RUN_TEMPLATE}" == "1" ]]; then
    check_contents="${template_contents}"
  fi
  if [[ "${RUN_COCO}" == "1" ]]; then
    check_contents="${check_contents:+${check_contents}, }coco"
  fi
  limited_target="$(limited_target_name "${target}")"
  target_concepts="${target//, /;}"
  preserve_concepts=""
  if [[ "${RUN_OCE}" == "1" ]]; then
    preserve_csv="$(preserve_csv_for "${erase_type}")"
    preserve_concepts="$(preserve_for_targets "${preserve_csv}" "${target}")"
  fi
  run_name="${erase_type}_${limited_target}_to_${anchor}_OCE"
  ckpt_path="${CHECKPOINT_DIR}/${run_name}.safetensors"
  sample_root="${SAVE_ROOT}/${erase_type}"
  score_root="${sample_root}/${limited_target}"
  task_erase_scale="${ERASE_SCALE:-$(erase_scale_for "${erase_type}")}"
  task_global_scale="${PRESERVE_GLOBAL_SCALE:-$(preserve_global_scale_for "${erase_type}")}"
  task_concept_scale="${PRESERVE_CONCEPT_SCALE:-$(preserve_concept_scale_for "${erase_type}")}"
  task_lamb="${LAMB:-$(lamb_for "${erase_type}")}"
  task_expand_prompts="${EXPAND_PROMPTS:-$(expand_prompts_for "${erase_type}")}"
  coco_flat=0
  if [[ "${RUN_COCO}" == "1" && "${COCO_FLAT_EDIT}" == "1" && "${MODE}" == "edit" ]]; then
    coco_flat=1
  fi

  if [[ "${DRY_RUN}" != "1" ]]; then
    check_preflight "${erase_type}" "${contents}"
  fi

  if [[ "${DRY_RUN}" != "1" ]]; then
    mkdir -p "${CHECKPOINT_DIR}" "${sample_root}"
  fi

  echo "OCE task: [${erase_type}] [${target} -> ${anchor}]"
  echo "OCE params: erase=${task_erase_scale} global=${task_global_scale} concept=${task_concept_scale} lamb=${task_lamb} expand=${task_expand_prompts}"
  if [[ -f "${ckpt_path}" && ( "${REUSE_CHECKPOINT}" == "1" || "${RUN_OCE}" != "1" ) ]]; then
    echo "Reusing checkpoint: ${ckpt_path}"
  elif [[ "${RUN_OCE}" == "1" ]]; then
    run_cuda "${PYTHON_BIN}" OCE.py \
      --model_id "${SD_CKPT}" \
      --device "cuda:0" \
      --edit_concepts "${target_concepts}" \
      --guide_concepts "${anchor}" \
      --preserve_concepts "${preserve_concepts}" \
      --concept_type "$(concept_type_for "${erase_type}")" \
      --erase_scale "${task_erase_scale}" \
      --preserve_global_scale "${task_global_scale}" \
      --preserve_concept_scale "${task_concept_scale}" \
      --lamb "${task_lamb}" \
      --expand_prompts "${task_expand_prompts}" \
      --save_dir "${CHECKPOINT_DIR}" \
      --exp_name "${run_name}"
  else
    echo "Missing OCE checkpoint while RUN_OCE=0: ${ckpt_path}" >&2
    exit 1
  fi

  if [[ "${RUN_TEMPLATE}" == "1" ]]; then
    sample_args=(
      "${PYTHON_BIN}" sample.py
      --sd_ckpt "${SD_CKPT}"
      --device "cuda:0"
      --torch_dtype "${TORCH_DTYPE}"
      --erase_type "${erase_type}"
      --target_concept "${limited_target}"
      --contents "${template_contents}"
      --mode "${MODE}"
      --num_samples "${NUM_SAMPLES}"
      --batch_size "${BATCH_SIZE}"
      --save_root "${sample_root}"
      --edit_ckpt "${ckpt_path}"
      --total_timesteps "${TOTAL_TIMESTEPS}"
      --max_sequence_length "${MAX_SEQUENCE_LENGTH}"
      --seed "${SEED}"
      --height "${HEIGHT}"
      --width "${WIDTH}"
    )
    if [[ "${OVERWRITE}" == "1" ]]; then
      sample_args+=(--overwrite)
    fi
    run_cuda "${sample_args[@]}"
  fi

  if [[ "${RUN_COCO}" == "1" ]]; then
    coco_args=(
      "${PYTHON_BIN}" sample2.py
      --sd_ckpt "${SD_CKPT}"
      --device "cuda:0"
      --torch_dtype "${TORCH_DTYPE}"
      --erase_type "${erase_type}"
      --target_concept "${limited_target}"
      --contents "coco"
      --mode "${MODE}"
      --batch_size "${BATCH_SIZE}"
      --save_root "${sample_root}"
      --edit_ckpt "${ckpt_path}"
      --total_timesteps "${TOTAL_TIMESTEPS}"
      --max_sequence_length "${MAX_SEQUENCE_LENGTH}"
      --seed "${SEED}"
      --height "${HEIGHT}"
      --width "${WIDTH}"
      --coco_path "${COCO_PATH}"
    )
    if [[ -n "${COCO_MAX_NUM}" ]]; then
      coco_args+=(--max_num "${COCO_MAX_NUM}")
    fi
    if [[ "${OVERWRITE}" == "1" ]]; then
      coco_args+=(--overwrite)
    fi
    if [[ "${coco_flat}" == "1" ]]; then
      coco_args+=(--flat_coco_edit)
    fi
    if [[ "${COCO_PROMPT_FILENAMES}" == "1" ]]; then
      coco_args+=(--coco_prompt_filenames)
    fi
    run_cuda "${coco_args[@]}"
  fi

  if [[ "${DRY_RUN}" != "1" && "${CHECK_IMAGES}" == "1" && "${MODE}" == *edit* ]]; then
    coco_count=0
    if [[ "${RUN_COCO}" == "1" ]]; then
      coco_count="$(coco_image_count)"
    fi
    check_edit_complete \
      "${erase_type}" "${score_root}" "${check_contents}" "${NUM_SAMPLES}" "${coco_count}" "${coco_flat}"
  fi

  if [[ "${RUN_SCORE}" == "1" ]]; then
    if [[ "${MODE}" != *edit* ]]; then
      echo "RUN_SCORE=1 requires MODE to include edit." >&2
      exit 1
    fi
    score_args=(
      "${PYTHON_BIN}" score_cal.py
      --contents "${contents}" \
      --root_path "${score_root}" \
      --sub_root "edit" \
      --pretrained_path "${ORIGINAL_ROOT}/${erase_type}"
    )
    if [[ "${coco_flat}" == "1" ]]; then
      score_args+=(--coco_flat)
    fi
    if [[ "${COCO_PROMPT_FILENAMES}" == "1" ]]; then
      score_args+=(--coco_prompt_filenames)
    fi
    run_cuda "${score_args[@]}"
  else
    echo "RUN_SCORE=0; skipping CS/FID."
  fi

  echo "Checkpoint: ${ckpt_path}"
  echo "Images:     ${score_root}"
  echo "Metrics:    ${score_root}/record_metrics.txt"
}

if [[ "${DRY_RUN}" != "1" ]]; then
  required=(sample2.py "${COCO_PATH}" "${SD_CKPT}")
  if [[ "${RUN_OCE}" == "1" ]]; then
    required+=(OCE.py "${INSTANCE_CSV}" "${STYLE_CSV}")
  fi
  if [[ "${RUN_TEMPLATE}" == "1" ]]; then
    required+=(sample.py)
  fi
  if [[ "${RUN_SCORE}" == "1" ]]; then
    required+=(score_cal.py)
  fi
  for required_path in "${required[@]}"; do
    if [[ ! -e "${required_path}" ]]; then
      echo "Missing required path: ${required_path}" >&2
      exit 1
    fi
  done
fi

if [[ "${RUN_OCE}" == "1" ]]; then
  ensure_cg
fi


run_task "instance" "Snoopy" "dog"
run_task "instance" "Snoopy, Mickey" "dog"
run_task "instance" "Snoopy, Mickey, Spongebob" "dog"
run_task "style" "Van Gogh" "painting"
run_task "style" "Katsushika Hokusai" "painting"
run_task "style" "Pixar" "painting"
