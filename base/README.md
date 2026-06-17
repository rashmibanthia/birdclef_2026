# base/ — shared SED training engine

`train_eca_kaggle.py` is the **exp79 / V25 SED training script** (raw mel → GeM +
Attention SED head, Perch-embedding MSE distillation, optional frozen-CNN logit KD,
positive-only pseudo-label side stream). It is the shared base that the **teacher
and student generators patch** (string-replace) into their own
`train_*_generated.py`:

- [`../teachers/run_exp178_convnextv2_exp79_teacher_local.py`](../teachers/) — ConvNeXtV2 teacher
- [`../sed/m1_regnety032_pl/run_exp179_regnety032_exp178convnext_teacher_local.py`](../sed/m1_regnety032_pl/) — M1 (RegNetY-032)
- [`../sed/m4_hgnetv2_b4_div/run_exp183_hgnetv2_b4_exp178convnext_student_local.py`](../sed/m4_hgnetv2_b4_div/) — M4 (HGNetV2-B4)

Each generator reads this file via `Path(__file__).parents[N] / "base" / "train_eca_kaggle.py"`
and applies its own edits, so the generated training scripts stay self-contained.

**Provenance:** the team's exp79/V25 SED recipe, authored by **Aman**
([`aman1391`](https://www.kaggle.com/aman1391)). The unlabeled-soundscape Perch list
it consumes (`all_soundscapes_perch.csv`) ships in the artifacts dataset
`rashmibanthia/birdclef-2026-solution-artifacts` under `eca/` (CC0) — see
[`../docs/datasets.md`](../docs/datasets.md); `reproduce.sh download --sed`
arranges it to `team/exp_eca_push/eca_dataset/`.
