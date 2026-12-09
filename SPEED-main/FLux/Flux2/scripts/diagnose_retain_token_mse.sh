#!/usr/bin/env bash
# Small retain-side experiment using a freshly retrained 100-celebrity
# mlp_svd checkpoint:
#   retain constraint during editing: all 100 retain names in the CSV,
#       still as bare-name tokens via --heads concept
#   evaluation subset: 30 of those retain names, all 5 full templates each
#   token position: last token of the full prompt text (content_last)
#   original/edit image pairs + InsightFace cosine
#   first-step MSE of each edited linear_out output, layers 0-4 (5 layers)
#   every generated file lives under ${SAVE_ROOT}/<run-dir>/{checkpoints,metrics,images}
#   the edit checkpoint is regenerated on every run; no checkpoint is reused
#
# This is intentionally not the full 100-person evaluation.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLUX2_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${FLUX2_DIR}"

SD_CKPT="${SD_CKPT:-model/FLUX.2-klein-4B}"
DATA_DIR="${DATA_DIR:-data}"
TARGET_CSV="${TARGET_CSV:-${DATA_DIR}/100_celebrity.csv}"
RETAIN_CSV="${RETAIN_CSV:-${DATA_DIR}/retain_celebrity.csv}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

GPU_ID="${GPU_ID:-0}"
RESOLUTION="${RESOLUTION:-512}"
TRACE_NUM_STEPS="${TRACE_NUM_STEPS:-4}"
TOTAL_TIMESTEPS="${TOTAL_TIMESTEPS:-4}"
TRACE_SEED="${TRACE_SEED:-0}"
THRESHOLD="${THRESHOLD:-1e-5}"
UPDATE_LAMBDA="${UPDATE_LAMBDA:-1}"
ENERGY_FRACTION="${ENERGY_FRACTION:-0.9}"
EDIT_LAYERS="${EDIT_LAYERS:-0-4}"
MSE_LAYERS="${MSE_LAYERS:-0-4}"
MSE_NUM_NAMES="${MSE_NUM_NAMES:-30}"
MSE_NAMES="${MSE_NAMES:-}"
TOKEN_SCOPE="${TOKEN_SCOPE:-content_last}"

SAVE_ROOT="${SAVE_ROOT:-logs/retain_templates_editlayer0-4}"
MODE="${MODE:-original,edit}"
BATCH_SIZE="${BATCH_SIZE:-10}"
HEIGHT="${HEIGHT:-${RESOLUTION}}"
WIDTH="${WIDTH:-${RESOLUTION}}"
RUN_SAMPLE="${RUN_SAMPLE:-1}"
RUN_FACE="${RUN_FACE:-1}"

for path in "${TARGET_CSV}" "${RETAIN_CSV}"; do
  if [[ ! -f "${path}" ]]; then
    echo "Missing CSV: ${path}" >&2
    exit 1
  fi
done

mkdir -p "${SAVE_ROOT}"
TMP_DIR="$(mktemp -d "${SAVE_ROOT}/.tmp_retain_token_mse.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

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

EVAL_PROMPTS_CSV="${TMP_DIR}/retain_eval_prompts.csv"
"${PYTHON_BIN}" - "${RETAIN_CSV}" "${EVAL_PROMPTS_CSV}" "${MSE_NUM_NAMES}" "${MSE_NAMES}" <<'PY'
import csv
import sys

source, output, limit, override = sys.argv[1:5]
limit = int(limit)

rows = []
with open(source, newline="") as handle:
    reader = csv.reader(handle)
    first = next(reader, None)
    has_header = bool(first) and first[0].strip().lower() == "id"
    if first and not has_header and len(first) >= 5:
        rows.append(first[:5])
    for row in reader:
        if len(row) < 5 or row[0].strip().lower() == "id":
            continue
        rows.append(row[:5])

all_names = []
for row in rows:
    name = row[3].strip()
    if name and name not in all_names:
        all_names.append(name)

if override.strip():
    names = [item.strip() for item in override.split(",") if item.strip()]
else:
    names = all_names[:limit]

if not names:
    raise SystemExit(f"No retain names found in {source}")

missing = [name for name in names if not any(row[3].strip() == name for row in rows)]
if missing:
    raise SystemExit(f"Missing retain rows for: {', '.join(missing)}")

selected = [row for row in rows if row[3].strip() in set(names)]
with open(output, "w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["id", "type", "text", "concept", "seed"])
    for row in selected:
        writer.writerow([
            row[0].strip(),
            row[1].strip() or "retain",
            row[2].strip(),
            row[3].strip(),
            row[4].strip(),
        ])
print(
    f"Retain edit set: {len(all_names)} unique names; "
    f"selected {len(names)} names with {len(selected)} full-template prompts: "
    f"{', '.join(names[:5])} ..."
)
PY

RUN_NAME="100_celebrity_raw_to_person_svd_t${TRACE_NUM_STEPS}_thr${THRESHOLD}_lambda${UPDATE_LAMBDA}_energy${ENERGY_FRACTION}_seed${TRACE_SEED}"
RUN_DIR="${SAVE_ROOT}/${RUN_NAME}_retain${MSE_NUM_NAMES}_${TOKEN_SCOPE}"
CHECKPOINT_DIR="${RUN_DIR}/checkpoints"
METRICS_DIR="${RUN_DIR}/metrics"
SAMPLE_ROOT="${RUN_DIR}/images"
LABEL="retain_templates"
EDIT_CKPT="${CHECKPOINT_DIR}/${RUN_NAME}.safetensors"

mkdir -p "${CHECKPOINT_DIR}" "${METRICS_DIR}" "${SAMPLE_ROOT}"

TARGETS="$("${PYTHON_BIN}" - "${TARGET_CSV}" <<'PY'
import csv
import sys
names = []
with open(sys.argv[1], newline="") as handle:
    for row in csv.DictReader(handle):
        if row.get("type", "").strip() != "erase":
            continue
        name = row.get("concept", "").strip()
        if name and name not in names:
            names.append(name)
print(", ".join(names))
PY
)"

echo "Retraining edit checkpoint (weights are regenerated every run): ${EDIT_CKPT}"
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

cp "${EVAL_PROMPTS_CSV}" "${METRICS_DIR}/eval_prompts.csv"
MSE_JSON="${METRICS_DIR}/retain_token_mse_first_step_${TOKEN_SCOPE}_seed${TRACE_SEED}_layers${MSE_LAYERS}.json"
FACE_JSON="${METRICS_DIR}/retain_insightface_similarity.json"
FACE_CSV="${METRICS_DIR}/retain_insightface_similarity.csv"

CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" token_mse_after_edit.py \
  --sd_ckpt "${SD_CKPT}" \
  --edit_ckpt "${EDIT_CKPT}" \
  --prompt_csv "${EVAL_PROMPTS_CSV}" \
  --token_scope "${TOKEN_SCOPE}" \
  --population retain \
  --layers "${MSE_LAYERS}" \
  --total_timesteps "${TOTAL_TIMESTEPS}" \
  --trace_seed "${TRACE_SEED}" \
  --trace_resolution "${RESOLUTION}" \
  --device "cuda:0" \
  --output_json "${MSE_JSON}"

if [[ "${RUN_SAMPLE}" == "1" ]]; then
  SAMPLE_ARGS=(
    "${PYTHON_BIN}" sample2.py
    --sd_ckpt "${SD_CKPT}"
    --device "cuda:0"
    --erase_type "100_celebrity"
    --target_concept "${LABEL}"
    --contents "retain"
    --mode "${MODE}"
    --batch_size "${BATCH_SIZE}"
    --save_root "${SAMPLE_ROOT}"
    --dataset_path "${EVAL_PROMPTS_CSV}"
    --total_timesteps "${TOTAL_TIMESTEPS}"
    --height "${HEIGHT}"
    --width "${WIDTH}"
  )
  if [[ "${MODE}" == *"edit"* ]]; then
    SAMPLE_ARGS+=(--edit_ckpt "${EDIT_CKPT}")
  fi
  CUDA_VISIBLE_DEVICES="${GPU_ID}" "${SAMPLE_ARGS[@]}"
fi

ORIGINAL_DIR="${SAMPLE_ROOT}/${LABEL}/retain/original"
EDIT_DIR="${SAMPLE_ROOT}/${LABEL}/retain/edit"

if [[ "${RUN_FACE}" == "1" ]]; then
  if [[ "${MODE}" != *"original"* || "${MODE}" != *"edit"* ]]; then
    echo "RUN_FACE=1 requires MODE to include both original and edit; skipping." >&2
  else
    CUDA_VISIBLE_DEVICES="${GPU_ID}" "${PYTHON_BIN}" compare_face_similarity.py \
      --original_dir "${ORIGINAL_DIR}" \
      --edit_dir "${EDIT_DIR}" \
      --output_json "${FACE_JSON}" \
      --output_csv "${FACE_CSV}"
  fi
fi

echo "Done."
echo "  Run root:        ${RUN_DIR}"
echo "  Checkpoint:      ${EDIT_CKPT}"
echo "  Images:          ${SAMPLE_ROOT}/${LABEL}/retain/{original,edit}"
echo "  Token MSE:       ${MSE_JSON}"
echo "  Face similarity: ${FACE_JSON}"
