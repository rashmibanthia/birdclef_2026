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

# Local Ubuntu/5090 RegNetY-032 student distilled from exp178 ConvNeXtV2 teacher.
# Override any variable at invocation.
PYTHON_BIN="${PYTHON_BIN:-bcenv/bin/python}"
EXP="${EXP:-exp179}"
OUT_DIR="${OUT_DIR:-outputs/exp179_regnety032_exp178convnext_teacher_3fold_local}"
LOG_DIR="${LOG_DIR:-logs/exp179_regnety032_exp178convnext_teacher_3fold_local}"

FOLDS="${FOLDS:-0 1 2}"
EPOCHS="${EPOCHS:-25}"
BS="${BS:-16}"
UNLABELED_BS="${UNLABELED_BS:-16}"
GPU="${GPU:-0}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PRETRAIN="${PRETRAIN:-outputs/exp176_regnety032_exp79_merged_pretrain/pretrain_regnety_032_final.pth}"
TEACHER_DIR="${TEACHER_DIR:-outputs/exp178_convnextv2_exp79_teacher_3fold_local}"
TEACHER_MODEL="${TEACHER_MODEL:-convnextv2_tiny.fcmae_ft_in22k_in1k}"
KD_WEIGHT="${KD_WEIGHT:-0.3}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

LOG_PATH="${LOG_DIR}/train.log"
if [[ -s "${LOG_PATH}" ]]; then
  ARCHIVE_PATH="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"
  cp "${LOG_PATH}" "${ARCHIVE_PATH}"
  echo "Archived existing log to ${ARCHIVE_PATH}"
fi
echo "===== ${EXP} RegNetY-032 exp178-ConvNeXtV2-teacher fine-tune started $(date) =====" | tee "${LOG_PATH}"
echo "out_dir=${OUT_DIR}" | tee -a "${LOG_PATH}"
echo "folds=${FOLDS} epochs=${EPOCHS} bs=${BS} unlabeled_bs=${UNLABELED_BS} gpu=${GPU} workers=${NUM_WORKERS}" | tee -a "${LOG_PATH}"
echo "pretrain=${PRETRAIN}" | tee -a "${LOG_PATH}"
echo "teacher_dir=${TEACHER_DIR}" | tee -a "${LOG_PATH}"
echo "teacher_model=${TEACHER_MODEL} kd_weight=${KD_WEIGHT}" | tee -a "${LOG_PATH}"
echo "python=${PYTHON_BIN}" | tee -a "${LOG_PATH}"

"${PYTHON_BIN}" scripts/run_exp179_regnety032_exp178convnext_teacher_local.py \
  --folds ${FOLDS} \
  --epochs "${EPOCHS}" \
  --bs "${BS}" \
  --unlabeled-bs "${UNLABELED_BS}" \
  --gpu "${GPU}" \
  --num-workers "${NUM_WORKERS}" \
  --output-dir "${OUT_DIR}" \
  --pretrain "${PRETRAIN}" \
  --teacher-dir "${TEACHER_DIR}" \
  --teacher-model "${TEACHER_MODEL}" \
  --kd-weight "${KD_WEIGHT}" \
  --exp-name "${EXP}" \
  "$@" \
  2>&1 | tee -a "${LOG_PATH}"

echo "===== ${EXP} RegNetY-032 exp178-ConvNeXtV2-teacher fine-tune finished $(date) =====" | tee -a "${LOG_PATH}"
