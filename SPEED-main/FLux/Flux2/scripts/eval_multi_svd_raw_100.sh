#!/usr/bin/env bash
# Bare-name 100-celebrity Target-SVD pipeline.
#
#   ERASE_TYPE=100_celebrity  (only this split is edited)
#   target + sampling prompt = the bare name from the CSV `concept` column
#   edit checkpoint         = mlp_svd.py, last bare-name token
#   metrics                 = InsightFace original/edit cosine
#                             + first-step MSE of each edited linear_out output
#                               at the last bare-name token, layers 0-4
#
# Example:
#   GPU_ID=0 TRACE_NUM_STEPS=4 ./scripts/eval_multi_svd_raw_100.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLUX2_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${FLUX2_DIR}"

# ========== Input Params ==========
SD_CKPT="${SD_CKPT:-model/FLUX.2-klein-4B}"
DATA_DIR="${DATA_DIR:-data}"
ERASE_TYPE="${ERASE_TYPE:-100_celebrity}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-logs/checkpoints}"
SAVE_ROOT="${SAVE_ROOT:-logs/FLUX/raw_100_svd}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

GPU_ID="${GPU_ID:-0}"
MAX_TARGETS="${MAX_TARGETS:-}"
NUM_SAMPLES="${NUM_SAMPLES:-1}"
SEED="${SEED:-0}"
HEIGHT="${HEIGHT:-512}"
WIDTH="${WIDTH:-512}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-4}"
BATCH_SIZE="${BATCH_SIZE:-10}"

TRACE_NUM_STEPS="${TRACE_NUM_STEPS:-4}"
TRACE_SEED="${TRACE_SEED:-${SEED}}"
THRESHOLD="${THRESHOLD:-1e-4}"
UPDATE_LAMBDA="${UPDATE_LAMBDA:-1e-2}"
ENERGY_FRACTION="${ENERGY_FRACTION:-0.9}"
EDIT_LAYERS="${EDIT_LAYERS:-0-4}"

MSE_LAYERS="${MSE_LAYERS:-0-4}"
FACE_MODEL="${FACE_MODEL:-buffalo_l}"
FACE_CTX_ID="${FACE_CTX_ID:-0}"
FACE_DET_SIZE="${FACE_DET_SIZE:-640}"

MODE="${MODE:-original,edit}"
SAMPLE_CONTENTS="${SAMPLE_CONTENTS:-erase}"
RUN_MSE="${RUN_MSE:-1}"
RUN_FACE="${RUN_FACE:-1}"
SKIP_EDIT="${SKIP_EDIT:-0}"
# ==================================

TARGET_CSV="${DATA_DIR}/${ERASE_TYPE}.csv"
RETAIN_CSV="${DATA_DIR}/retain_celebrity.csv"
if [[ ! -f "${TARGET_CSV}" ]]; then
  echo "Missing target CSV: ${TARGET_CSV}" >&2
  exit 1
fi
if [[ ! -f "${RETAIN_CSV}" ]]; then
  echo "Missing retain CSV: ${RETAIN_CSV}" >&2
  exit 1
fi

mkdir -p "${CHECKPOINT_DIR}" "${SAVE_ROOT}"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/eval_multi_svd_raw.XXXXXX")"
cleanup() {
  rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

# mlp_svd.py reads retain columns by name; the distributed CSV has no header.
RETAIN_HEADER_CSV="${TMP_DIR}/retain_celebrity.csv"
if [[ "$(head -n 1 "${RETAIN_CSV}")" == "id,type,text,concept,seed" ]]; then
  cp "${RETAIN_CSV}" "${RETAIN_HEADER_CSV}"
else
  {
    printf 'id,type,text,concept,seed\n'
    cat "${RETAIN_CSV}"
    [[ "$(tail -c 1 "${RETAIN_CSV}")" == $'\n' ]] || printf '\n'
  } > "${RETAIN_HEADER_CSV}"
fi

DATASET_CSV="${TMP_DIR}/${ERASE_TYPE}_raw_dataset.csv"
TARGETS_FILE="${TMP_DIR}/targets.txt"
"${PYTHON_BIN}" - "${TARGET_CSV}" "${DATASET_CSV}" "${TARGETS_FILE}" \
  "${NUM_SAMPLES}" "${SEED}" "${MAX_TARGETS}" <<'PY'
import csv
import sys

source, dataset_path, targets_path = sys.argv[1:4]
num_samples = int(sys.argv[4])
seed = int(sys.argv[5])
max_targets = int(sys.argv[6]) if sys.argv[6] else None

with open(source, newline="") as handle:
    rows = list(csv.DictReader(handle))

concepts = []
for row in rows:
    if row.get("type", "").strip() != "erase":
        continue
    concept = row.get("concept", "").strip()
    if concept and concept not in concepts:
        concepts.append(concept)

if max_targets is not None:
    concepts = concepts[:max_targets]
if not concepts:
    raise SystemExit(f"No erase concepts found in {source}")

with open(dataset_path, "w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["id", "type", "text", "concept", "seed"])
    next_id = 1
    for concept in concepts:
        for sample_index in range(num_samples):
            writer.writerow([next_id, "erase", concept, concept, seed + sample_index])
            next_id += 1

with open(targets_path, "w") as handle:
    handle.write(", ".join(concepts))
PY

TARGETS="$(cat "${TARGETS_FILE}")"
TARGET_COUNT="$("${PYTHON_BIN}" - "${TARGETS_FILE}" <<'PY'
import sys
print(sum(1 for item in open(sys.argv[1]).read().split(",") if item.strip()))
PY
)"
LIMITED_LABEL="${ERASE_TYPE}_raw"
if [[ -n "${MAX_TARGETS}" ]]; then
  LIMITED_LABEL="${LIMITED_LABEL}_${TARGET_COUNT}"
fi
LABEL="${LABEL:-${LIMITED_LABEL}}"

RUN_NAME="${LABEL}_to_person_svd_t${TRACE_NUM_STEPS}_thr${THRESHOLD}"
CKPT_PATH="${CHECKPOINT_DIR}/${RUN_NAME}.safetensors"
METRICS_DIR="${SAVE_ROOT}/${LABEL}/metrics"
mkdir -p "${METRICS_DIR}"

echo "Bare-name target count: ${TARGET_COUNT}"
echo "Edit checkpoint: ${CKPT_PATH}"
echo "Sampling: ${NUM_SAMPLES} sample(s) per person, prompt = bare name"

if [[ "${SKIP_EDIT}" == "1" && -f "${CKPT_PATH}" ]]; then
  echo "SKIP_EDIT=1 and checkpoint exists; skipping mlp_svd.py"
else
  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" mlp_svd.py \
    --sd_ckpt "${SD_CKPT}" \
    --device "cuda:0" \
    --target_concepts "${TARGETS}" \
    --anchor_concepts "person" \
    --retain_path "${RETAIN_HEADER_CSV}" \
    --heads "concept" \
    --save_path "${CHECKPOINT_DIR}" \
    --file_name "${RUN_NAME}" \
    --layers "${EDIT_LAYERS}" \
    --trace_num_steps "${TRACE_NUM_STEPS}" \
    --trace_seed "${TRACE_SEED}" \
    --threshold "${THRESHOLD}" \
    --update_lambda "${UPDATE_LAMBDA}" \
    --energy_fraction "${ENERGY_FRACTION}"
fi

if [[ "${RUN_MSE}" == "1" ]]; then
  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" token_mse_after_edit.py \
    --sd_ckpt "${SD_CKPT}" \
    --edit_ckpt "${CKPT_PATH}" \
    --target_concepts "${TARGETS}" \
    --population target \
    --layers "${MSE_LAYERS}" \
    --total_timesteps "${TOTAL_TIMESTEPS}" \
    --trace_seed "${TRACE_SEED}" \
    --trace_resolution "${HEIGHT}" \
    --device "cuda:0" \
    --output_json "${METRICS_DIR}/token_mse_first_step_layers${MSE_LAYERS}.json"
fi

SAMPLE_ARGS=(
  "${PYTHON_BIN}" sample2.py
  --sd_ckpt "${SD_CKPT}"
  --device "cuda:0"
  --erase_type "${ERASE_TYPE}"
  --target_concept "${LABEL}"
  --contents "${SAMPLE_CONTENTS}"
  --mode "${MODE}"
  --batch_size "${BATCH_SIZE}"
  --save_root "${SAVE_ROOT}"
  --dataset_path "${DATASET_CSV}"
  --total_timesteps "${TOTAL_TIMESTEPS}"
  --height "${HEIGHT}"
  --width "${WIDTH}"
)
if [[ "${MODE}" == *"edit"* ]]; then
  SAMPLE_ARGS+=(--edit_ckpt "${CKPT_PATH}")
fi
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${SAMPLE_ARGS[@]}"

ORIGINAL_DIR="${SAVE_ROOT}/${LABEL}/erase/original"
EDIT_DIR="${SAVE_ROOT}/${LABEL}/erase/edit"

if [[ "${RUN_FACE}" == "1" ]]; then
  if [[ "${MODE}" != *"original"* || "${MODE}" != *"edit"* ]]; then
    echo "RUN_FACE=1 requires MODE to include both original and edit; skipping." >&2
  else
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" compare_face_similarity.py \
      --original_dir "${ORIGINAL_DIR}" \
      --edit_dir "${EDIT_DIR}" \
      --model_name "${FACE_MODEL}" \
      --ctx_id "${FACE_CTX_ID}" \
      --det_size "${FACE_DET_SIZE}" \
      --output_json "${METRICS_DIR}/insightface_similarity.json" \
      --output_csv "${METRICS_DIR}/insightface_similarity.csv"
  fi
fi

echo "Done."
echo "  Original images: ${ORIGINAL_DIR}"
echo "  Edited images:   ${EDIT_DIR}"
echo "  Linear-out MSE:  ${METRICS_DIR}/token_mse_first_step_layers${MSE_LAYERS}.json"
echo "  Face similarity: ${METRICS_DIR}/insightface_similarity.json"
