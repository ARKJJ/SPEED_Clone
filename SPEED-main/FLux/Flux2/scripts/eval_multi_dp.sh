#!/usr/bin/env bash
set -euo pipefail

# Double Proxy (DP) multi-concept celebrity evaluation:
#   10/50/100 celebrity erasure CSVs + shared retain CSV
#   -> DP checkpoint -> erase/retain sampling

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLUX2_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${FLUX2_DIR}"

SD_CKPT="${SD_CKPT:-model/FLUX.2-klein-4B}"
DATA_DIR="${DATA_DIR:-data}"
RETAIN_CSV="${RETAIN_CSV:-${DATA_DIR}/retain_celebrity.csv}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-logs/checkpoints_dp}"
SAVE_ROOT_BASE="${SAVE_ROOT_BASE:-logs/FLUX2_DP}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
GPU_IDS="${GPU_IDS:-0,1,2}"

MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
REPLACE_INDICES="${REPLACE_INDICES:-all}"
RETAIN_TOKEN_SCOPE="${RETAIN_TOKEN_SCOPE:-all}"
EXPAND_PROMPTS="${EXPAND_PROMPTS:-false}"
CONCEPT_TYPE="${CONCEPT_TYPE:-object}"

MODE="${MODE:-edit}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"
BATCH_SIZE="${BATCH_SIZE:-10}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-4}"
SEED="${SEED:-0}"
HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-512}"
OVERWRITE="${OVERWRITE:-0}"
REUSE_CHECKPOINT="${REUSE_CHECKPOINT:-1}"
RUN_SCORE="${RUN_SCORE:-0}"

erase_types=("10_celebrity" "50_celebrity" "100_celebrity")
IFS=',' read -ra GPU_IDX <<< "${GPU_IDS}"

for required_path in \
  DP.py \
  sample2.py \
  "${SD_CKPT}" \
  "${DATA_DIR}/10_celebrity.csv" \
  "${DATA_DIR}/50_celebrity.csv" \
  "${DATA_DIR}/100_celebrity.csv" \
  "${RETAIN_CSV}"; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Missing required path: ${required_path}" >&2
    exit 1
  fi
done
if [[ "${RUN_SCORE}" == "1" && ! -e score_cal.py ]]; then
  echo "Missing required path: score_cal.py" >&2
  exit 1
fi

mkdir -p "${CHECKPOINT_DIR}" "${SAVE_ROOT_BASE}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/eval_multi_dp.XXXXXX")"
cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

validate_celebrity_csvs() {
  "${PYTHON_BIN}" - "${DATA_DIR}" <<'PY'
import csv
import sys
from pathlib import Path

data_dir = Path(sys.argv[1])
expected_counts = {
    "10_celebrity": 10,
    "50_celebrity": 50,
    "100_celebrity": 100,
}

def read_concepts(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    concepts = []
    for row in rows:
        concept = (row.get("concept") or "").strip()
        if concept and concept not in concepts:
            concepts.append(concept)
    return concepts

sets = {}
for name, expected_count in expected_counts.items():
    concepts = read_concepts(data_dir / f"{name}.csv")
    if len(concepts) != expected_count:
        raise SystemExit(
            f"{name}.csv must contain {expected_count} unique concepts, "
            f"found {len(concepts)}"
        )
    sets[name] = set(concepts)

missing = sorted(
    (sets["10_celebrity"] - sets["50_celebrity"])
    | (sets["50_celebrity"] - sets["100_celebrity"])
)
if missing:
    raise SystemExit(
        "Celebrity target sets are not nested as 10 subset 50 subset 100. "
        f"Missing concepts: {missing}"
    )
PY
}

validate_celebrity_csvs

RETAIN_HEADER_CSV="${TMP_DIR}/retain_celebrity.csv"
"${PYTHON_BIN}" - "${RETAIN_CSV}" "${RETAIN_HEADER_CSV}" <<'PY'
import csv
import sys

source, destination = sys.argv[1:3]
header = ["id", "type", "text", "concept", "seed"]
with open(source, newline="", encoding="utf-8-sig") as stream:
    rows = list(csv.reader(stream))
if rows and rows[0][:5] == header:
    data_rows = rows[1:]
elif rows and rows[0] and rows[0][0].strip().lower() == "id":
    raise SystemExit(f"Unsupported retain CSV header in {source}: {rows[0]}")
else:
    data_rows = rows

with open(destination, "w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(data_rows)
PY

csv_concepts() {
  "${PYTHON_BIN}" - "$1" <<'PY'
import csv
import sys

with open(sys.argv[1], newline="", encoding="utf-8-sig") as stream:
    rows = list(csv.DictReader(stream))
concepts = []
for row in rows:
    concept = (row.get("concept") or "").strip()
    if concept and concept not in concepts:
        concepts.append(concept)
print(";".join(concepts))
PY
}

build_dataset_csv() {
  local target_csv="$1"
  local dataset_csv="$2"
  "${PYTHON_BIN}" - "${target_csv}" "${RETAIN_HEADER_CSV}" "${dataset_csv}" <<'PY'
import csv
import sys

target_path, retain_path, destination = sys.argv[1:4]
header = ["id", "type", "text", "concept", "seed"]
with open(target_path, newline="", encoding="utf-8-sig") as stream:
    target_rows = list(csv.DictReader(stream))
with open(retain_path, newline="", encoding="utf-8-sig") as stream:
    retain_rows = list(csv.DictReader(stream))

with open(destination, "w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=header)
    writer.writeheader()
    for row in target_rows + retain_rows:
        writer.writerow({field: row.get(field, "") for field in header})
PY
}

run_task() {
  local erase_type="$1"
  local gpu_id="$2"
  local save_root="$3"
  local target
  local replace_tag
  local run_name
  local checkpoint_path
  local dataset_csv
  local target_root
  local -a editor_args
  local -a sample_args

  target="$(csv_concepts "${DATA_DIR}/${erase_type}.csv")"
  replace_tag="${REPLACE_INDICES//[;,]/_}"
  run_name="${erase_type}_to_person_DP_tok${replace_tag}_retain${RETAIN_TOKEN_SCOPE}_len${MAX_SEQUENCE_LENGTH}_${TORCH_DTYPE}"
  checkpoint_path="${CHECKPOINT_DIR}/${run_name}.safetensors"
  dataset_csv="${TMP_DIR}/${erase_type}_dataset.csv"
  target_root="${save_root}"
  build_dataset_csv "${DATA_DIR}/${erase_type}.csv" "${dataset_csv}"

  editor_args=(
    "${PYTHON_BIN}" DP.py
    --sd_ckpt "${SD_CKPT}"
    --device "cuda:0"
    --target_concepts "${target}"
    --anchor_concepts "person"
    --retain_path "${RETAIN_HEADER_CSV}"
    --heads "concept"
    --save_path "${CHECKPOINT_DIR}"
    --file_name "${run_name}"
    --torch_dtype "${TORCH_DTYPE}"
    --max_sequence_length "${MAX_SEQUENCE_LENGTH}"
    --expand_prompts "${EXPAND_PROMPTS}"
    --concept_type "${CONCEPT_TYPE}"
    --replace_indices "${REPLACE_INDICES}"
    --retain_token_scope "${RETAIN_TOKEN_SCOPE}"
  )

  if [[ "${REUSE_CHECKPOINT}" == "1" && -f "${checkpoint_path}" ]]; then
    echo "FLUX2 DP: reusing checkpoint ${checkpoint_path} on GPU [${gpu_id}]"
  else
    echo "FLUX2 DP: editing [${erase_type}] on GPU [${gpu_id}]"
    CUDA_VISIBLE_DEVICES="${gpu_id}" "${editor_args[@]}"
  fi

  sample_args=(
    "${PYTHON_BIN}" sample2.py
    --sd_ckpt "${SD_CKPT}"
    --device "cuda:0"
    --torch_dtype "${TORCH_DTYPE}"
    --erase_type "${erase_type}"
    --target_concept "${erase_type}"
    --contents "erase, retain"
    --mode "${MODE}"
    --num_samples "${NUM_SAMPLES}"
    --batch_size "${BATCH_SIZE}"
    --save_root "${target_root}"
    --edit_ckpt "${checkpoint_path}"
    --dataset_path "${dataset_csv}"
    --total_timesteps "${TOTAL_TIMESTEPS}"
    --max_sequence_length "${MAX_SEQUENCE_LENGTH}"
    --seed "${SEED}"
    --height "${HEIGHT}"
    --width "${WIDTH}"
  )
  if [[ "${OVERWRITE}" == "1" ]]; then
    sample_args+=(--overwrite)
  fi
  CUDA_VISIBLE_DEVICES="${gpu_id}" "${sample_args[@]}"

  if [[ "${RUN_SCORE}" == "1" ]]; then
    CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" score_cal.py \
      --contents "erase, retain" \
      --root_path "${target_root}" \
      --sub_root "edit" \
      --pretrained_path "${DATA_DIR}/pretrain/${erase_type}"
  fi

  echo "Checkpoint: ${checkpoint_path}"
  echo "Images:     ${target_root}/${erase_type}/{erase,retain}/edit"
}

NUM_GPUS=${#GPU_IDX[@]}
gpu_idx=0
save_root="${SAVE_ROOT_BASE}/multi_concept"

for erase_type in "${erase_types[@]}"; do
  run_task "${erase_type}" "${GPU_IDX[$gpu_idx]}" "${save_root}" &
  gpu_idx=$((gpu_idx + 1))
  if (( gpu_idx >= NUM_GPUS )); then
    wait
    gpu_idx=0
  fi
done
wait
