#!/usr/bin/env bash
set -euo pipefail

# Generate base-model originals for COCO and the 10/50/100 celebrity splits.
# Output layout follows the paths consumed by score_cal.py:
#   data/pretrain/coco/coco/original
#   data/pretrain/<erase_type>/erase/original
#   data/pretrain/retain_celebrity/retain/original

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLUX2_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${FLUX2_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
SD_CKPT="${SD_CKPT:-model/FLUX.2-klein-4B}"
DATA_DIR="${DATA_DIR:-data}"
SAVE_ROOT="${SAVE_ROOT:-${DATA_DIR}/pretrain}"
COCO_PATH="${COCO_PATH:-${DATA_DIR}/mscoco.csv}"
RETAIN_CSV="${RETAIN_CSV:-${DATA_DIR}/retain_celebrity.csv}"

GPU_ID="${GPU_ID:-0}"
TORCH_DTYPE="${TORCH_DTYPE:-bfloat16}"
BATCH_SIZE="${BATCH_SIZE:-10}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-4}"
MAX_SEQUENCE_LENGTH="${MAX_SEQUENCE_LENGTH:-512}"
HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-512}"
SEED="${SEED:-0}"
MAX_NUM="${MAX_NUM:-}"
OVERWRITE="${OVERWRITE:-0}"
RUN_COCO="${RUN_COCO:-1}"
RUN_CELEBRITY="${RUN_CELEBRITY:-1}"

for required_path in "${SD_CKPT}" "${COCO_PATH}" "${RETAIN_CSV}" sample2.py; do
  if [[ ! -e "${required_path}" ]]; then
    echo "Missing required path: ${required_path}" >&2
    exit 1
  fi
done

mkdir -p "${SAVE_ROOT}"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/flux2_pretrain.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

build_retain_dataset() {
  local output_csv="${TMP_DIR}/retain_celebrity.csv"

  "${PYTHON_BIN}" - "${RETAIN_CSV}" "${output_csv}" <<'PY'
import csv
import sys

retain_path, output_path = sys.argv[1:3]
header = ["id", "type", "text", "concept", "seed"]


def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        first = next(reader, None)
        rows = []
        if first is not None:
            is_header = [item.strip().lower() for item in first[:5]] == header
            if not is_header:
                rows.append(first)
        rows.extend(row for row in reader if any(item.strip() for item in row))
    return rows


retain_rows = read_rows(retain_path)

clean_retain = []
for row in retain_rows:
    if len(row) < 5:
        raise SystemExit(f"Malformed retain row in {retain_path}: {row}")
    values = [item.strip() for item in row[:5]]
    values[1] = "retain"
    clean_retain.append(values)

if not clean_retain:
    raise SystemExit(f"No retain rows found in {retain_path}")

with open(output_path, "w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow(header)
    writer.writerows(clean_retain)

print(f"{retain_path}: {len(clean_retain)} retain rows -> {output_path}")
PY
}

link_retain_baseline() {
  local erase_type="$1"
  local retain_parent="${SAVE_ROOT}/${erase_type}/retain"
  local retain_link="${retain_parent}/original"
  local retain_target="../../retain_celebrity/retain/original"

  mkdir -p "${retain_parent}"
  if [[ -L "${retain_link}" ]]; then
    ln -sfn "${retain_target}" "${retain_link}"
  elif [[ -d "${retain_link}" ]]; then
    if rmdir "${retain_link}" 2>/dev/null; then
      ln -s "${retain_target}" "${retain_link}"
    else
      echo "Warning: ${retain_link} already contains files; leaving it unchanged." >&2
    fi
  elif [[ -e "${retain_link}" ]]; then
    echo "Warning: ${retain_link} exists and is not a directory; leaving it unchanged." >&2
  else
    ln -s "${retain_target}" "${retain_link}"
  fi
}

sample_originals() {
  local args=(
    "${PYTHON_BIN}" sample2.py
    --sd_ckpt "${SD_CKPT}"
    --device "cuda:0"
    --torch_dtype "${TORCH_DTYPE}"
    --mode original
    --batch_size "${BATCH_SIZE}"
    --save_root "${SAVE_ROOT}"
    --total_timesteps "${TOTAL_TIMESTEPS}"
    --max_sequence_length "${MAX_SEQUENCE_LENGTH}"
    --height "${HEIGHT}"
    --width "${WIDTH}"
    --seed "${SEED}"
  )
  if [[ -n "${MAX_NUM}" ]]; then
    args+=(--max_num "${MAX_NUM}")
  fi
  if [[ "${OVERWRITE}" == "1" ]]; then
    args+=(--overwrite)
  fi
  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${args[@]}" "$@"
}

if [[ "${RUN_COCO}" == "1" ]]; then
  echo "Generating COCO originals from ${COCO_PATH}"
  sample_originals \
    --erase_type coco \
    --target_concept coco \
    --contents coco \
    --coco_path "${COCO_PATH}"
fi

if [[ "${RUN_CELEBRITY}" == "1" ]]; then
  build_retain_dataset
  echo "Generating retained celebrity originals once"
  sample_originals \
    --erase_type retain_celebrity \
    --target_concept retain_celebrity \
    --contents retain \
    --dataset_path "${TMP_DIR}/retain_celebrity.csv"

  for erase_type in 10_celebrity 50_celebrity 100_celebrity; do
    target_csv="${DATA_DIR}/${erase_type}.csv"
    if [[ ! -f "${target_csv}" ]]; then
      echo "Missing celebrity CSV: ${target_csv}" >&2
      exit 1
    fi
    echo "Generating ${erase_type} erase originals"
    sample_originals \
      --erase_type "${erase_type}" \
      --target_concept "${erase_type}" \
      --contents erase \
      --dataset_path "${target_csv}"
    link_retain_baseline "${erase_type}"
  done
fi

echo "Done. Original images are under ${SAVE_ROOT}"
echo "  ${SAVE_ROOT}/coco/coco/original"
echo "  ${SAVE_ROOT}/{10,50,100}_celebrity/erase/original"
echo "  ${SAVE_ROOT}/retain_celebrity/retain/original"
