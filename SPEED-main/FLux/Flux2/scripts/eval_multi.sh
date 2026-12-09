#!/usr/bin/env bash
set -euo pipefail

declare -A targets_map
declare -A anchors_map
declare -A contents_map

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLUX2_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
CODE_DIR="${CODE_DIR:-.}"
DATA_DIR="${DATA_DIR:-data}"
RETAIN_CSV="${RETAIN_CSV:-${DATA_DIR}/retain_celebrity.csv}"
cd "${FLUX2_DIR}"

# ========== Input Params ==========
SD_CKPT="${SD_CKPT:-model/FLUX.2-klein-4B}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-logs/checkpoints}"
SAVE_ROOT_BASE="${SAVE_ROOT_BASE:-logs/FLUX}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
PARAMS="${PARAMS:-V}"
TRACE_NUM_STEPS="${TRACE_NUM_STEPS:-10}"
THRESHOLD="${THRESHOLD:-1e-4}"
UPDATE_LAMBDA="${UPDATE_LAMBDA:-1e-2}"
MODE="${MODE:-edit}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"
BATCH_SIZE="${BATCH_SIZE:-10}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-20}"
MAX_NUM="${MAX_NUM:-}"
RUN_SCORE="${RUN_SCORE:-0}"
GCD_SCRIPT="${GCD_SCRIPT:-}"
IFS=',' read -ra GPU_IDX <<< "${GPU_IDS:-0,1,2}"
# ==================================

# Erase Task Config
erase_types=("10_celebrity" "50_celebrity" "100_celebrity")

csv_concepts() {
  "${PYTHON_BIN}" - "$1" <<'PY'
import csv
import sys

rows = list(csv.reader(open(sys.argv[1], newline="")))
start = 1 if rows and rows[0][:2] == ["id", "type"] else 0
concepts = []
for row in rows[start:]:
    if len(row) < 4:
        continue
    concept = row[3].strip()
    if concept and concept not in concepts:
        concepts.append(concept)
print(", ".join(concepts))
PY
}

for erase_type in "${erase_types[@]}"; do
  csv_path="${DATA_DIR}/${erase_type}.csv"
  if [[ ! -f "${csv_path}" ]]; then
    echo "Missing celebrity CSV: ${csv_path}" >&2
    exit 1
  fi
  targets_map["${erase_type}"]="$(csv_concepts "${csv_path}")"
  anchors_map["${erase_type}"]="person"
  contents_map["${erase_type}"]="erase, retain"
done

check_nested_targets() {
  "${PYTHON_BIN}" - "$1" "$2" "$3" <<'PY'
import sys

ten, fifty, hundred = (set(text.split(", ")) for text in sys.argv[1:4])
missing = sorted((ten - fifty) | (fifty - hundred))
if missing:
    print(
        "Celebrity target sets are not nested as 10 subset 50 subset 100. "
        f"Missing concepts: {missing}",
        file=sys.stderr,
    )
    raise SystemExit(1)
PY
}

check_nested_targets \
  "${targets_map[10_celebrity]}" \
  "${targets_map[50_celebrity]}" \
  "${targets_map[100_celebrity]}"

# ==================================================================

mkdir -p "${CHECKPOINT_DIR}" "${SAVE_ROOT_BASE}"

if [[ ! -f "${RETAIN_CSV}" ]]; then
  echo "Missing retain celebrity CSV: ${RETAIN_CSV}" >&2
  exit 1
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/eval_multi.XXXXXX")"
cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

# retain_celebrity.csv may be distributed without a header; normalize it once
# for the editor, which reads columns by name.
RETAIN_HEADER_CSV="${TMP_DIR}/retain_celebrity.csv"
if [[ "$(head -n 1 "${RETAIN_CSV}")" == "id,type,text,concept,seed" ]]; then
  cp "${RETAIN_CSV}" "${RETAIN_HEADER_CSV}"
else
  {
    printf 'id,type,text,concept,seed\n'
    cat "${RETAIN_CSV}"
    printf '\n'
  } > "${RETAIN_HEADER_CSV}"
fi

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

run_task() {
  local erase_type="$1"
  local target="$2"
  local anchor="$3"
  local gpu_id="$4"
  local save_root="$5"

  target="$(trim "$target")"
  anchor="$(trim "$anchor")"

  local limited_target
  local anchor_name
  local run_name
  local ckpt_path
  local target_root
  local contents
  local dataset_csv
  local sample_args

  limited_target="$(limited_target_name "$target")"
  anchor_name="${anchor:-null}"
  anchor_name="${anchor_name//, /_}"
  anchor_name="${anchor_name// /_}"
  run_name="${erase_type}_${limited_target}_to_${anchor_name}_${PARAMS}_fixed_t${TRACE_NUM_STEPS}_thr${THRESHOLD}"
  ckpt_path="${CHECKPOINT_DIR}/${run_name}.safetensors"
  target_root="${save_root}/${erase_type}"
  contents="${contents_map[$erase_type]}"

  dataset_csv="${TMP_DIR}/${erase_type}_dataset.csv"
  if [[ ! -f "${dataset_csv}" ]]; then
    {
      cat "${DATA_DIR}/${erase_type}.csv"
      [[ "$(tail -c 1 "${DATA_DIR}/${erase_type}.csv")" == $'\n' ]] || printf '\n'
      tail -n +2 "${RETAIN_HEADER_CSV}"
    } > "${dataset_csv}"
  fi

  echo "FLUX: editing [${erase_type}] [${limited_target} -> ${anchor}] on GPU [${gpu_id}] with [params=${PARAMS}, trace_steps=${TRACE_NUM_STEPS}, threshold=${THRESHOLD}]"
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" "${CODE_DIR}/mlp_svd.py" \
    --sd_ckpt "${SD_CKPT}" \
    --device "cuda:0" \
    --target_concepts "${target}" \
    --anchor_concepts "${anchor}" \
    --retain_path "${RETAIN_HEADER_CSV}" \
    --heads "concept" \
    --save_path "${CHECKPOINT_DIR}" \
    --file_name "${run_name}" \
    --trace_num_steps "${TRACE_NUM_STEPS}" \
    --threshold "${THRESHOLD}" \
    --update_lambda "${UPDATE_LAMBDA}"

  sample_args=(
    "${PYTHON_BIN}" "${CODE_DIR}/sample2.py"
    --sd_ckpt "${SD_CKPT}"
    --device "cuda:0"
    --erase_type "${erase_type}"
    --target_concept "${limited_target}"
    --contents "${contents}"
    --mode "${MODE}"
    --num_samples "${NUM_SAMPLES}"
    --batch_size "${BATCH_SIZE}"
    --save_root "${target_root}"
    --edit_ckpt "${ckpt_path}"
    --dataset_path "${dataset_csv}"
    --total_timesteps "${TOTAL_TIMESTEPS}"
  )
  if [[ -n "${MAX_NUM}" ]]; then
    sample_args+=(--max_num "${MAX_NUM}")
  fi
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${sample_args[@]}"

  echo "SPEED-style paths:"
  echo "  ${target_root}/${limited_target}/erase/edit"
  echo "  ${target_root}/${limited_target}/retain/edit"

  if [[ -n "${GCD_SCRIPT}" ]]; then
    mkdir -p "${target_root}/${limited_target}/metrics"
    CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" "${GCD_SCRIPT}" \
      --image_folder "${target_root}/${limited_target}/erase/edit" \
      > "${target_root}/${limited_target}/metrics/gcd_erase.txt"
    CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" "${GCD_SCRIPT}" \
      --image_folder "${target_root}/${limited_target}/retain/edit" \
      > "${target_root}/${limited_target}/metrics/gcd_retain.txt"
  fi

  if [[ "${RUN_SCORE}" == "1" ]]; then
    CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" "${CODE_DIR}/score_cal.py" \
      --contents "${contents}" \
      --root_path "${target_root}" \
      --sub_root "edit" \
      --pretrained_path "${DATA_DIR}/pretrain/${erase_type}"
  fi
}

NUM_GPUS=${#GPU_IDX[@]}
gpu_idx=0
save_root="${SAVE_ROOT_BASE}/multi_concept"

for erase_type in "${erase_types[@]}"; do
  run_task "${erase_type}" "${targets_map[$erase_type]}" "${anchors_map[$erase_type]}" "${GPU_IDX[$gpu_idx]}" "${save_root}" &
  gpu_idx=$((gpu_idx + 1))

  if (( gpu_idx >= NUM_GPUS )); then
    wait
    gpu_idx=0
  fi
done

wait

if [[ -z "${GCD_SCRIPT}" ]]; then
  echo "GCD_SCRIPT is not set. Run GCD manually on the printed erase/edit and retain/edit folders if needed."
fi
