#!/usr/bin/env bash
set -euo pipefail

# These shells resolve data paths relative to the current directory, so they must
# run from your data root (the dir with input/ + outputs/). `reproduce.sh` cd's here
# for you; if you launch this script directly, run it from that root.
if [ ! -d input ] || [ ! -d outputs ]; then
  echo "ERROR: run from your data root (the dir with input/ + outputs/)," >&2
  echo "       e.g. 'cd <data-root>', or use: bash reproduce.sh <m1|m4|teacher|pretrain>" >&2
  exit 1
fi

# Local Ubuntu/5090 source-pretrain run. Override any variable at invocation.
PYTHON_BIN="${PYTHON_BIN:-bcenv/bin/python}"
EXP="${EXP:-exp176}"
OUT_DIR="${OUT_DIR:-outputs/exp176_regnety032_exp79_merged_pretrain}"
LOG_DIR="${LOG_DIR:-logs/exp176_regnety032_exp79_merged_pretrain}"

MODEL="${MODEL:-regnety_032}"
EPOCHS="${EPOCHS:-10}"
BS="${BS:-48}"
LR="${LR:-5e-4}"
GPU="${GPU:-0}"
NUM_WORKERS="${NUM_WORKERS:-8}"
BASE_WEIGHT="${BASE_WEIGHT:-0.70}"
EXTRA_SPECIES_WEIGHT="${EXTRA_SPECIES_WEIGHT:-0.25}"
EXTRA_TARGET_WEIGHT="${EXTRA_TARGET_WEIGHT:-0.05}"

DATA_ROOT="${DATA_ROOT:-input}"
PERCH_ONNX="${PERCH_ONNX:-outputs/perch-cache/perch_v2_no_dft.onnx}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

LOG_PATH="${LOG_DIR}/train.log"
echo "===== ${EXP} RegNetY-032 exp79-style merged pretrain started $(date) =====" | tee "${LOG_PATH}"
echo "out_dir=${OUT_DIR}" | tee -a "${LOG_PATH}"
echo "model=${MODEL} epochs=${EPOCHS} bs=${BS} lr=${LR} gpu=${GPU} workers=${NUM_WORKERS}" | tee -a "${LOG_PATH}"
echo "weights base=${BASE_WEIGHT} extra_species=${EXTRA_SPECIES_WEIGHT} extra_target=${EXTRA_TARGET_WEIGHT}" | tee -a "${LOG_PATH}"
echo "python=${PYTHON_BIN}" | tee -a "${LOG_PATH}"

"${PYTHON_BIN}" "$(dirname "$0")/exp176_regnety032_exp79_merged_pretrain.py" \
  --data_2026 "${DATA_ROOT}" \
  --data_2021 "${DATA_ROOT}/birdclef-2021" \
  --data_2022 "${DATA_ROOT}/birdclef-2022" \
  --data_2023 "${DATA_ROOT}/birdclef-2023" \
  --data_2024 "${DATA_ROOT}/birdclef-2024" \
  --data_2025 "${DATA_ROOT}/birdclef-2025" \
  --extra_data "${DATA_ROOT}/birdclef-extradata" \
  --perch_onnx "${PERCH_ONNX}" \
  --output_dir "${OUT_DIR}" \
  --model "${MODEL}" \
  --epochs "${EPOCHS}" \
  --bs "${BS}" \
  --lr "${LR}" \
  --gpu "${GPU}" \
  --num_workers "${NUM_WORKERS}" \
  --base_weight "${BASE_WEIGHT}" \
  --extra_species_weight "${EXTRA_SPECIES_WEIGHT}" \
  --extra_target_weight "${EXTRA_TARGET_WEIGHT}" \
  "$@" \
  2>&1 | tee -a "${LOG_PATH}"

echo "===== ${EXP} RegNetY-032 exp79-style merged pretrain finished $(date) =====" | tee -a "${LOG_PATH}"
