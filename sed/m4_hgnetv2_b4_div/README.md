# M4 — HGNetV2-B4 diversity SED

Weight **0.06** · 1 ckpt (deployed fold-1, `exp185_f1`) · **ours**. HGNetV2-B4 backbone,
blended teacher **0.6·SEResNeXt26t (exp79 extra2) + 0.4·ConvNeXtV2-tiny (exp178)** KD +
Perch-embedding MSE + hard BCE.

**Run:** `bash reproduce.sh m4` — see [Quickstart](../../README.md#quickstart). Override
knobs via env (`OUT_DIR`, `PRETRAIN`, `FOLDS`, …; top of the `.sh`).

## Upstream (fetched by `reproduce.sh download --sed`)
- **exp181 HGNetV2-B4 pretrain** → [`../../pretrain/`](../../pretrain/)
- **SEResNeXt26t teacher** (0.6 blend term) — Kaggle-native; ships in the artifact dataset
  (no retraining) → [`../../teachers/seresnext26t_exp79/`](../../teachers/seresnext26t_exp79/)
- **exp178 ConvNeXtV2-tiny teacher** (0.4 blend term) → [`../../teachers/`](../../teachers/)

## Files
- `run_exp185_hgnetv2_b4_extra2_exp178_student_local.py` — trainer.
- `run_exp183_hgnetv2_b4_exp178convnext_student_local.py` — **sibling module imported by
  the trainer; must stay in this folder.**
- `run_exp185_hgnetv2_b4_extra2_exp178_student_3fold_local.sh` — 3-fold entry point.

## Published artifacts (inference)
OV IR: Kaggle kernel `rashmibanthia/bc26-exp185-hgnetv2-b4-extra2-exp178-ov-artifacts`.
