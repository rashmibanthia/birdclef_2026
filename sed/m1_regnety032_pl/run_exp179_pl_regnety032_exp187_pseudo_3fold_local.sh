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

# Local Ubuntu/5090 exp179 RegNetY-032 student with exp187 positive-only
# pseudo-label side stream. Override any variable at invocation.
PYTHON_BIN="${PYTHON_BIN:-bcenv/bin/python}"
EXP="${EXP:-exp179_pl}"
OUT_DIR="${OUT_DIR:-outputs/exp179_pl_regnety032_exp187_pseudo_3fold_local}"
LOG_DIR="${LOG_DIR:-logs/exp179_pl_regnety032_exp187_pseudo_3fold_local}"

FOLDS="${FOLDS:-0 1 2}"
EPOCHS="${EPOCHS:-25}"
BS="${BS:-16}"
UNLABELED_BS="${UNLABELED_BS:-16}"
PSEUDO_BS="${PSEUDO_BS:-16}"
PSEUDO_SHARE="${PSEUDO_SHARE:-0.05}"
PSEUDO_WEIGHT="${PSEUDO_WEIGHT:-0.05}"
PSEUDO_START_EPOCH="${PSEUDO_START_EPOCH:-6}"
PSEUDO_RAMP_EPOCHS="${PSEUDO_RAMP_EPOCHS:-5}"
GPU="${GPU:-0}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PRETRAIN="${PRETRAIN:-outputs/exp176_regnety032_exp79_merged_pretrain/pretrain_regnety_032_final.pth}"
TEACHER_DIR="${TEACHER_DIR:-outputs/exp178_convnextv2_exp79_teacher_3fold_local}"
TEACHER_MODEL="${TEACHER_MODEL:-convnextv2_tiny.fcmae_ft_in22k_in1k}"
KD_WEIGHT="${KD_WEIGHT:-0.3}"
PSEUDO_LABELS_DIR="${PSEUDO_LABELS_DIR:-outputs/exp187_hgb6_exp105_pseudo_labels}"
PSEUDO_AUDIO_DIR="${PSEUDO_AUDIO_DIR:-input/train_soundscapes}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

LOG_PATH="${LOG_DIR}/train.log"
if [[ -s "${LOG_PATH}" ]]; then
  ARCHIVE_PATH="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"
  cp "${LOG_PATH}" "${ARCHIVE_PATH}"
  echo "Archived existing log to ${ARCHIVE_PATH}"
fi
echo "===== ${EXP} RegNetY-032 exp187 pseudo fine-tune started $(date) =====" | tee "${LOG_PATH}"
echo "out_dir=${OUT_DIR}" | tee -a "${LOG_PATH}"
echo "folds=${FOLDS} epochs=${EPOCHS} bs=${BS} unlabeled_bs=${UNLABELED_BS} gpu=${GPU} workers=${NUM_WORKERS}" | tee -a "${LOG_PATH}"
echo "pseudo_dir=${PSEUDO_LABELS_DIR} pseudo_bs=${PSEUDO_BS} share=${PSEUDO_SHARE} weight=${PSEUDO_WEIGHT} start=${PSEUDO_START_EPOCH} ramp=${PSEUDO_RAMP_EPOCHS}" | tee -a "${LOG_PATH}"
echo "pretrain=${PRETRAIN}" | tee -a "${LOG_PATH}"
echo "teacher_dir=${TEACHER_DIR}" | tee -a "${LOG_PATH}"
echo "teacher_model=${TEACHER_MODEL} kd_weight=${KD_WEIGHT}" | tee -a "${LOG_PATH}"
echo "python=${PYTHON_BIN}" | tee -a "${LOG_PATH}"

"${PYTHON_BIN}" "$(dirname "$0")/run_exp179_pl_regnety032_exp187_pseudo_local.py" \
  --folds ${FOLDS} \
  --epochs "${EPOCHS}" \
  --bs "${BS}" \
  --unlabeled-bs "${UNLABELED_BS}" \
  --pseudo-bs "${PSEUDO_BS}" \
  --pseudo-share "${PSEUDO_SHARE}" \
  --pseudo-weight "${PSEUDO_WEIGHT}" \
  --pseudo-start-epoch "${PSEUDO_START_EPOCH}" \
  --pseudo-ramp-epochs "${PSEUDO_RAMP_EPOCHS}" \
  --gpu "${GPU}" \
  --num-workers "${NUM_WORKERS}" \
  --output-dir "${OUT_DIR}" \
  --pretrain "${PRETRAIN}" \
  --teacher-dir "${TEACHER_DIR}" \
  --teacher-model "${TEACHER_MODEL}" \
  --kd-weight "${KD_WEIGHT}" \
  --pseudo-labels-dir "${PSEUDO_LABELS_DIR}" \
  --pseudo-audio-dir "${PSEUDO_AUDIO_DIR}" \
  --log-exp-name "${EXP}" \
  "$@" \
  2>&1 | tee -a "${LOG_PATH}"

echo "===== ${EXP} RegNetY-032 exp187 pseudo fine-tune finished $(date) =====" | tee -a "${LOG_PATH}"
