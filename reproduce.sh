#!/usr/bin/env bash
# One entry point for the whole BirdCLEF+ 2026 reproduction: environment setup,
# data download, the smoke test, and training each ensemble member.
#
# Run it from anywhere — it always operates on your DATA ROOT (the dir holding
# input/ + outputs/), which defaults to this repo dir. So you can't accidentally
# launch a stage from the wrong directory.
#
# SMOKE=1 turns any training stage into a fast pipeline-correctness check (1-2
# epochs / fold 0 / a few batches) written to a throwaway outputs/_smoke/ dir,
# without touching your real outputs:
#   SMOKE=1 bash reproduce.sh pretrain        # one stage, smoke mode
#   bash reproduce.sh smoke                    # every stage + a PASS/FAIL summary
#
# (exp187 pseudo-labels are a download artifact — bash reproduce.sh download --sed —
#  not regenerated here; the generator ships in the artifacts dataset's pseudo_labels/.)
#
# Env overrides: ROOT=<data root>  PYTHON_BIN=bcenv/bin/python  GPU=0
#                FOLDS="0 1 2"  EPOCHS=25  SMOKE_OUT=outputs/_smoke
# Anything after the command is forwarded to the underlying script, e.g.
#   bash reproduce.sh m1 --epochs 5
set -euo pipefail

SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
ROOT="${ROOT:-$(dirname "$SELF")}"; export ROOT
cd "$ROOT"
export BIRDCLEF_ROOT="$ROOT"                       # the Python drivers honor this
PYTHON_BIN="${PYTHON_BIN:-bcenv/bin/python}"; export PYTHON_BIN
GPU="${GPU:-0}"; export GPU
SMOKE="${SMOKE:-0}"
SMOKE_OUT="${SMOKE_OUT:-outputs/_smoke}"

usage() {
  cat <<'EOF'
reproduce.sh — one entry point for BirdCLEF+ 2026 reproduction.
Run from anywhere; operates on your data root (default: this repo dir).

  bash reproduce.sh setup                    build the bcenv venv (CUDA 12.8 / RTX 5090)
  bash reproduce.sh download [--sed|--full]  fetch + arrange datasets into input/ + outputs/
  bash reproduce.sh smoke [stages...]        fast check of every stage + PASS/FAIL (default: all)
  bash reproduce.sh pretrain                 backbone pretrain (RegNetY-032 + HGNetV2-B4)
  bash reproduce.sh teacher                  ConvNeXtV2-tiny teacher
  bash reproduce.sh m1                       retrain M1 (RegNetY-032 pseudo-label student)
  bash reproduce.sh m4                       retrain M4 (HGNetV2-B4 diversity student)
  bash reproduce.sh all                      pretrain -> teacher -> m1 -> m4

  SMOKE=1 bash reproduce.sh <stage>          run ONE stage as a fast smoke check
                                             (1-2 ep / fold 0 / few batches -> outputs/_smoke/)

exp187 pseudo-labels are a download artifact (reproduce.sh download --sed), not a stage —
the generator ships in the artifacts dataset's pseudo_labels/code/.

Env overrides: ROOT=<data root>  PYTHON_BIN=bcenv/bin/python  GPU=0  FOLDS="0 1 2"  EPOCHS=25
Anything after the command passes through, e.g.  bash reproduce.sh m1 --epochs 5
EOF
}

step() { echo; echo "==================== reproduce.sh: $* ===================="; }

PRETRAIN_M1="pretrain/run_exp176_regnety032_exp79_merged_pretrain.sh"
PRETRAIN_M4="pretrain/run_exp181_hgnetv2_b4_exp79_merged_pretrain.sh"
TEACHER="teachers/run_exp178_convnextv2_exp79_teacher_3fold_local.sh"
M1="sed/m1_regnety032_pl/run_exp179_pl_regnety032_exp187_pseudo_3fold_local.sh"
M4="sed/m4_hgnetv2_b4_div/run_exp185_hgnetv2_b4_extra2_exp178_student_3fold_local.sh"

# Run a bash training stage; when SMOKE=1, cap epochs/folds and redirect output to
# a throwaway dir (explicit EPOCHS/FOLDS/OUT_DIR still win).
#   sh_stage <smoke-subdir> <smoke-epochs> <script> [extra args...]
sh_stage() {
  local sub="$1" eps="$2" script="$3"; shift 3
  if [ "$SMOKE" = 1 ]; then
    EPOCHS="${EPOCHS:-$eps}" FOLDS="${FOLDS:-0}" OUT_DIR="${OUT_DIR:-$SMOKE_OUT/$sub}" \
      bash "$script" "$@"
  else
    bash "$script" "$@"
  fi
}

cmd="${1:-}"; shift || true
case "$cmd" in
  setup)    exec bash scripts/setup_env.sh "$@" ;;
  download) exec bash scripts/download_data.sh "$@" ;;
  teacher)  sh_stage exp178 2 "$TEACHER" "$@" ;;
  m1)       sh_stage m1 2 "$M1" "$@" ;;
  m4)       sh_stage m4 2 "$M4" "$@" ;;
  pretrain)
    [ "$SMOKE" = 1 ] && set -- --max_batches_per_epoch 2 "$@"   # 1 full epoch = hours; cap batches
    step "pretrain RegNetY-032 (exp176)"; sh_stage exp176_pretrain 1 "$PRETRAIN_M1" "$@"
    step "pretrain HGNetV2-B4 (exp181)";  sh_stage exp181_pretrain 1 "$PRETRAIN_M4" "$@" ;;
  all)
    step "FULL reproduce: pretrain -> teacher -> m1 -> m4 (exp187 PL is downloaded)"
    bash "$PRETRAIN_M1"; bash "$PRETRAIN_M4"; bash "$TEACHER"
    bash "$M1"; bash "$M4"
    step "FULL reproduce complete" ;;
  smoke)
    stages=("$@"); [ ${#stages[@]} -eq 0 ] && stages=(pretrain teacher m1 m4)
    declare -a results=(); rc=0
    for s in "${stages[@]}"; do
      echo; echo "==================== SMOKE: $s ===================="
      if SMOKE=1 bash "$SELF" "$s"; then results+=("PASS  $s")
      else results+=("FAIL  $s (exit $?)"); rc=1; fi
    done
    echo; echo "==================== SUMMARY ===================="
    printf '  %s\n' "${results[@]}"
    [ "$rc" -eq 0 ] && echo "-> all smoke stages PASSED (code runs against existing data)" \
                    || echo "-> some stages FAILED"
    exit "$rc" ;;
  ""|-h|--help|help) usage ;;
  *) echo "ERROR: unknown command '$cmd'" >&2; echo >&2; usage; exit 1 ;;
esac
