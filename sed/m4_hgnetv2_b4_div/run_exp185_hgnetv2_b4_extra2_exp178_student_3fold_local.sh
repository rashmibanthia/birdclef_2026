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

# Local Ubuntu/5090 HGNetV2-B4 student initialized from exp181 and distilled
# from a 5s exp79-style teacher blend:
#   0.6 * SEResNeXt26t exp79 extra2 + 0.4 * exp178 ConvNeXtV2-Tiny
PYTHON_BIN="${PYTHON_BIN:-bcenv/bin/python}"
EXP="${EXP:-exp185}"
OUT_DIR="${OUT_DIR:-outputs/exp185_hgnetv2_b4_exp181_extra2_exp178_student_3fold_local}"
LOG_DIR="${LOG_DIR:-logs/exp185_hgnetv2_b4_exp181_extra2_exp178_student_3fold_local}"

FOLDS="${FOLDS:-0 1 2}"
EPOCHS="${EPOCHS:-25}"
BS="${BS:-16}"
UNLABELED_BS="${UNLABELED_BS:-16}"
GPU="${GPU:-0}"
NUM_WORKERS="${NUM_WORKERS:-8}"
PRETRAIN="${PRETRAIN:-outputs/exp181_hgnetv2_b4_exp79_merged_pretrain/pretrain_hgnetv2_b4_ssld_stage2_ft_in1k_final.pth}"
SERESNEXT_TEACHER_DIR="${SERESNEXT_TEACHER_DIR:-outputs/seresnext26t_exp79_extra2_3fold_local}"
CONVNEXT_TEACHER_DIR="${CONVNEXT_TEACHER_DIR:-outputs/exp178_convnextv2_exp79_teacher_3fold_local}"
STUDENT_MODEL="${STUDENT_MODEL:-hgnetv2_b4.ssld_stage2_ft_in1k}"
KD_WEIGHT="${KD_WEIGHT:-0.3}"
SERESNEXT_WEIGHT="${SERESNEXT_WEIGHT:-0.6}"
CONVNEXT_WEIGHT="${CONVNEXT_WEIGHT:-0.4}"

mkdir -p "${OUT_DIR}" "${LOG_DIR}"

LOG_PATH="${LOG_DIR}/train.log"
if [[ -s "${LOG_PATH}" ]]; then
  ARCHIVE_PATH="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"
  cp "${LOG_PATH}" "${ARCHIVE_PATH}"
  echo "Archived existing log to ${ARCHIVE_PATH}"
fi
echo "===== ${EXP} HGNetV2-B4 exp181 + extra2/exp178 teacher blend started $(date) =====" | tee "${LOG_PATH}"
echo "out_dir=${OUT_DIR}" | tee -a "${LOG_PATH}"
echo "folds=${FOLDS} epochs=${EPOCHS} bs=${BS} unlabeled_bs=${UNLABELED_BS} gpu=${GPU} workers=${NUM_WORKERS}" | tee -a "${LOG_PATH}"
echo "student_model=${STUDENT_MODEL}" | tee -a "${LOG_PATH}"
echo "pretrain=${PRETRAIN}" | tee -a "${LOG_PATH}"
echo "seresnext_teacher_dir=${SERESNEXT_TEACHER_DIR} weight=${SERESNEXT_WEIGHT}" | tee -a "${LOG_PATH}"
echo "convnext_teacher_dir=${CONVNEXT_TEACHER_DIR} weight=${CONVNEXT_WEIGHT}" | tee -a "${LOG_PATH}"
echo "kd_weight=${KD_WEIGHT}" | tee -a "${LOG_PATH}"
echo "python=${PYTHON_BIN}" | tee -a "${LOG_PATH}"

"${PYTHON_BIN}" "$(dirname "$0")/run_exp185_hgnetv2_b4_extra2_exp178_student_local.py" \
  --folds ${FOLDS} \
  --epochs "${EPOCHS}" \
  --bs "${BS}" \
  --unlabeled-bs "${UNLABELED_BS}" \
  --gpu "${GPU}" \
  --num-workers "${NUM_WORKERS}" \
  --output-dir "${OUT_DIR}" \
  --pretrain "${PRETRAIN}" \
  --seresnext-teacher-dir "${SERESNEXT_TEACHER_DIR}" \
  --convnext-teacher-dir "${CONVNEXT_TEACHER_DIR}" \
  --student-model "${STUDENT_MODEL}" \
  --kd-weight "${KD_WEIGHT}" \
  --seresnext-weight "${SERESNEXT_WEIGHT}" \
  --convnext-weight "${CONVNEXT_WEIGHT}" \
  --exp-name "${EXP}" \
  "$@" \
  2>&1 | tee -a "${LOG_PATH}"

echo "===== ${EXP} HGNetV2-B4 exp181 + extra2/exp178 teacher blend finished $(date) =====" | tee -a "${LOG_PATH}"
