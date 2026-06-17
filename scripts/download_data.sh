#!/usr/bin/env bash
# Download (and arrange) the datasets needed to reproduce our BirdCLEF+ 2026 solution.
#
# Requires the Kaggle CLI installed and authenticated (~/.kaggle/kaggle.json) — both
# are checked up front. You must also accept the competition rules at
# kaggle.com/competitions/birdclef-2026 first (and each birdclef-20XX comp if you pass
# --full), or the competition download 403s. Assumes the referenced datasets are PUBLIC.
# Run from your data root — the directory that will hold input/ + outputs/ (the same
# root reproduce.sh and the shells use).
#
#   bash reproduce.sh download          # local artifact mirror for smoke tests / retraining
#   bash reproduce.sh download --sed    # + retrain SED students (waveform cache ~120 GB + teacher ckpts)
#   bash reproduce.sh download --full   # + from-scratch pretrain data too (prior-year + Nikita)
# (reproduce.sh download wraps this; or run directly: bash scripts/download_data.sh [--sed|--full])
#
# Full source list + provenance: docs/datasets.md.
set -euo pipefail

FULL=0; SED=0
case "${1:-}" in
  --full) FULL=1 ;;
  --sed)  SED=1 ;;
  "")     ;;
  *) echo "ERROR: unknown option '$1' (use --sed or --full)"; exit 1 ;;
esac
ROOT="${ROOT:-$PWD}"
KAGGLE="${KAGGLE:-kaggle}"
command -v "$KAGGLE" >/dev/null || { echo "ERROR: kaggle CLI not found — 'pip install kaggle' and set ~/.kaggle/kaggle.json"; exit 1; }
# Fail fast if the token is missing/invalid, rather than 401-ing on the first download.
"$KAGGLE" competitions list >/dev/null 2>&1 || {
  echo "ERROR: Kaggle CLI can't authenticate. Put your API token at ~/.kaggle/kaggle.json (chmod 600)"
  echo "       or export KAGGLE_USERNAME / KAGGLE_KEY, then retry."
  exit 1
}
mkdir -p "$ROOT/input" "$ROOT/outputs"

# True if a download target already has content (so we can skip re-fetching it).
populated() { [ -d "$1" ] && [ -n "$(ls -A "$1" 2>/dev/null)" ]; }

ds() {  # download + unzip a Kaggle dataset, skipping it if already present:  ds <slug> <dest-dir>
  if populated "$2"; then echo "[skip] $1 — $2 already populated (rm -rf to force re-download)"; return 0; fi
  echo "[dataset] $1 -> $2"; mkdir -p "$2"
  "$KAGGLE" datasets download -d "$1" -p "$2" --unzip
}

ds_file() {  # download one file from a Kaggle dataset by basename: ds_file <slug> <file-in-dataset> <dest-dir>
  local slug="$1" file="$2" dest="$3" out="$3/$(basename "$2")"
  if [ -f "$out" ]; then echo "[skip] $slug:$file — $out already exists"; return 0; fi
  echo "[dataset-file] $slug:$file -> $dest"; mkdir -p "$dest"
  "$KAGGLE" datasets download "$slug" -f "$file" -p "$dest" --unzip
}

kernel_file() {  # download one file from a Kaggle kernel output: kernel_file <kernel> <pattern> <source-relpath> <dest-dir>
  local kernel="$1" pattern="$2" source_rel="$3" dest="$4" out="$4/$(basename "$3")"
  if [ -f "$out" ]; then echo "[skip] $kernel:$source_rel — $out already exists"; return 0; fi
  local tmp="$ROOT/outputs/_kernel_outputs/${kernel##*/}"
  echo "[kernel-file] $kernel:$source_rel -> $dest"; mkdir -p "$tmp" "$dest"
  "$KAGGLE" kernels output "$kernel" -p "$tmp" --file-pattern "$pattern" --quiet
  [ -f "$tmp/$source_rel" ] || { echo "ERROR: expected kernel output '$tmp/$source_rel'"; exit 1; }
  cp -n "$tmp/$source_rel" "$out" && echo "[arrange] $(basename "$source_rel") <- $kernel"
}

# --- competition data -> input/ ---
if [ ! -f "$ROOT/input/train.csv" ]; then
  echo "[comp] birdclef-2026 -> input/"
  "$KAGGLE" competitions download -c birdclef-2026 -p "$ROOT/input"
  unzip -oq "$ROOT/input/birdclef-2026.zip" -d "$ROOT/input" && rm -f "$ROOT/input/birdclef-2026.zip"
fi

# --- our checkpoints: download once, arrange into the paths the code expects ---
ART="$ROOT/outputs/_solution_artifacts"
ds "rashmibanthia/birdclef-2026-solution-artifacts" "$ART"
arrange() { mkdir -p "$ROOT/outputs/$2"; cp -n "$ART/$1/"*.pth "$ROOT/outputs/$2/" 2>/dev/null && echo "  arranged -> outputs/$2/"; }
arrange pretrains/exp176_regnety032/pth        exp176_regnety032_exp79_merged_pretrain
arrange pretrains/exp181_hgnetv2_b4/pth        exp181_hgnetv2_b4_exp79_merged_pretrain
arrange teachers/exp178_convnextv2/pth         exp178_convnextv2_exp79_teacher_3fold_local
arrange teachers/seresnext26t_exp79_extra2/pth seresnext26t_exp79_extra2_3fold_local
arrange students/M1_exp179_pl_regnety032/pth   exp179_pl_regnety032_exp187_pseudo_3fold_local
arrange students/M4_exp185_hgnetv2_b4/pth      exp185_hgnetv2_b4_exp181_extra2_exp178_student_3fold_local
arrange aux/seresnext26t_exp79_veto/pth        seresnext26t_exp79_3fold_local
# (M1/M4 OpenVINO IR + ONNX stay under outputs/_solution_artifacts/students/*/ for the inference notebook.)

# --- third-party + Aman (download; verify target paths against docs/datasets.md) ---
ds "tuckerarrants/perch-v2-no-dft-onnx" "$ROOT/outputs/perch-cache"            # -> perch_v2_no_dft.onnx (SED online distill)
# (rishikeshjani/perch-onnx-for-birdclef-2026 is the *M5/inference* Perch — attached to the Kaggle notebook, not needed for local SED training)
ds "aman1391/exp94birdclef2026"     "$ROOT/outputs/aman_m2_exp94"              # M2 weights
ds "aman1391/exp79seedbirdclef2026" "$ROOT/outputs/aman_m3_exp79"              # M3 weights
ds "rashmibanthia/openvino-wheels-bc26" "$ROOT/outputs/openvino-wheels-bc26"   # inference runtime
if populated "$ROOT/outputs/steubk_protossm"; then
  echo "[skip] steubk ProtoSSM (M5) — outputs/steubk_protossm already populated"
else
  echo "[kernel] steubk ProtoSSM (M5) -> outputs/steubk_protossm"
  "$KAGGLE" kernels output steubk/birdclef-2026-ssm-s42-train-less-epochs -p "$ROOT/outputs/steubk_protossm" || true
fi

# --- SED-student training extras (--sed or --full) ---
# Retrain the SED students on top of the released pretrain + teacher checkpoints:
# waveform cache + unlabeled Perch list + exp187 pseudo-labels + ECA teachers.
# None of the prior-year / pretrain data below is needed for this.
if [ "$FULL" = 1 ] || [ "$SED" = 1 ]; then
  echo "=== SED training extras (the waveform cache is ~120 GB) ==="
  # exp187 pseudo-labels + eca unlabeled list ship INSIDE the artifacts dataset,
  # fetched into $ART in the default tier above. Arrange them where the SED code expects.
  if [ ! -d "$ART/pseudo_labels" ] || [ ! -d "$ART/eca" ]; then
    echo "ERROR: $ART has no pseudo_labels/ + eca/ — a cached artifacts dataset that predates the fold."
    echo "       Refresh it:  rm -rf '$ART'  then re-run this download."; exit 1
  fi
  mkdir -p "$ROOT/outputs/exp187_hgb6_exp105_pseudo_labels"
  cp -rn "$ART/pseudo_labels/." "$ROOT/outputs/exp187_hgb6_exp105_pseudo_labels/" && echo "[arrange] exp187 PL <- artifacts/pseudo_labels"  # M1 PSEUDO_LABELS_DIR
  mkdir -p "$ROOT/team/exp_eca_push/eca_dataset"
  cp -rn "$ART/eca/." "$ROOT/team/exp_eca_push/eca_dataset/" && echo "[arrange] eca list <- artifacts/eca"  # all_soundscapes_perch.csv (SED distill)
  TEACHER_DS="aman1391/teachermodelsbc2026"
  for fold in 0 1 2; do
    ds_file "$TEACHER_DS" "eca_teacher/exp94_withoutpl/v25_kd_unlabeled_fold${fold}_best.pth" "$ROOT/outputs/exp94_eca_teacher"
    ds_file "$TEACHER_DS" "eca_teacher/exp79/v25_sed_fold${fold}_best.pth" "$ROOT/outputs/exp79_eca_teacher"
  done
  kernel_file \
    "aman1391/sed-b0-pretrain-old-data" \
    "pretrain_tf_efficientnet_b0_ns_jft_in1k_final\\.pth" \
    "pretrained_sed/pretrain_tf_efficientnet_b0_ns_jft_in1k_final.pth" \
    "$ROOT/outputs/exp79_efficientnet_b0_pretrain"
  ds "tuckerarrants/birdclef-2026-waveform-cache" "$ROOT/outputs/waveform"  # ~120 GB -> waveform_cache/ (skipped if present)
fi

# --- backbone-pretrain inputs (--full only) ---
# Prior-year BirdCLEF + Nikita feed the exp176/exp181 pretrain. Skip them if you use
# the released pretrain checkpoints (already fetched by the default download above).
if [ "$FULL" = 1 ]; then
  echo "=== --full: backbone-pretrain inputs (prior-year BirdCLEF + Nikita) ==="
  ds "nikitababich/birdclef2025-1st-place-extra-data" "$ROOT/input/birdclef-extradata"
  for y in 2021 2022 2023 2024 2025; do
    dest="$ROOT/input/birdclef-$y"; zip="$dest/birdclef-$y.zip"
    # idempotent: skip if already extracted (dir has content other than the zip itself)
    if [ -d "$dest" ] && [ -n "$(ls -A "$dest" 2>/dev/null | grep -vx "birdclef-$y.zip")" ]; then
      echo "[skip] birdclef-$y — already extracted"; continue
    fi
    if [ ! -f "$zip" ]; then
      echo "[comp] birdclef-$y -> input/birdclef-$y (accept the competition rules first)"
      "$KAGGLE" competitions download -c "birdclef-$y" -p "$dest" || {
        echo "  [warn] birdclef-$y download failed — accept the rules at kaggle.com/competitions/birdclef-$y"; continue; }
    else
      echo "[have-zip] birdclef-$y — extracting existing birdclef-$y.zip (no re-download)"
    fi
    unzip -oq "$zip" -d "$dest" && rm -f "$zip"
  done
fi

echo; echo "Done. Data root: $ROOT  —  next: bash reproduce.sh smoke"
