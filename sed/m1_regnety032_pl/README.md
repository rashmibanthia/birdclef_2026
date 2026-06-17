# M1 — RegNetY-032 pseudo-label SED

Weight **0.18** · 3 folds (3 ckpts) · **ours**. RegNetY-032 backbone with ConvNeXtV2-tiny
(exp178) logit-KD + Perch-embedding MSE + hard BCE + **exp187 positive-only pseudo-labels**.

**Run:** `bash reproduce.sh m1` — see [Quickstart](../../README.md#quickstart). Override
knobs via env (`OUT_DIR`, `PRETRAIN`, `FOLDS`, `EPOCHS`, …; top of the `.sh`), or pass
args through: `bash reproduce.sh m1 --epochs 5`.

## Upstream (all fetched by `reproduce.sh download --sed`)
- **exp176 RegNetY-032 pretrain** → [`../../pretrain/`](../../pretrain/)
- **exp178 ConvNeXtV2-tiny teacher** → [`../../teachers/`](../../teachers/)
- **exp187 pseudo-labels** — download artifact in the artifacts dataset (`pseudo_labels/`); see [`../../docs/datasets.md`](../../docs/datasets.md)
- **`input/train_soundscapes`** (competition data)

## Files
- `run_exp179_pl_regnety032_exp187_pseudo_local.py` — trainer (assembles + runs a
  self-contained `train_*_generated.py`).
- `run_exp179_regnety032_exp178convnext_teacher_local.py` — **sibling module imported by
  the trainer; must stay in this folder.**
- `run_exp179_pl_regnety032_exp187_pseudo_3fold_local.sh` — 3-fold entry point.
- `run_exp179_regnety032_exp178convnext_teacher_3fold_local.sh` — base (non-PL) runner.

## Published artifacts (inference)
OV IR: Kaggle kernel `rashmibanthia/bc26-exp179pl-regnety032-exp187p-ov-artifacts`
(export via [`../../inference/export_openvino/`](../../inference/export_openvino/)).
