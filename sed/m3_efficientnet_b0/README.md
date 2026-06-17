# M3 - EfficientNet-B0 SED

- **Role:** weight **0.18**, 6 checkpoints (2 seeds x 3 folds)
- **Backbone:** EfficientNet-B0 (`tf_efficientnet_b0.ns_jft_in1k`, timm)
- **Teacher / supervision:** ECA-NFNet-L0 teacher (KD) + Perch-emb MSE + hard BCE; no pseudo-labels
- **Status:** released as trained student weights; retraining script included with manual H5 prerequisite

This is `exp79`. The trainer is included here as
[`first_5_sec_kd_pretrain_2025.py`](first_5_sec_kd_pretrain_2025.py). It trains
one 3-fold EfficientNet-B0 student set per seed; the final ensemble consumes two
complete 3-fold seeds (`2026` and `786`), for 6 M3 checkpoints total.

Release ensemble config: `solutions/inference/ensemble_final.ipynb` sets
`EXP79_N_MODELS=6` with the comment "two complete exp79 3-fold seeds". If the
published artifact dataset also contains the extra `96/` seed folder, that extra
seed is not part of the released ensemble member unless `EXP79_N_MODELS` is changed.

## Retraining Inputs

`reproduce.sh download --sed` intentionally does **not** fetch the training H5
because it is 100+ GB. To retrain this member, prepare a data root with the usual
`input/` + `outputs/` layout, then place or symlink the large H5 manually.

```text
$BIRDCLEF_ROOT/
|-- input/
|   |-- birdclef2026.h5                    # manual: HF dataset below
|   |-- train.csv                          # competition data
|   |-- taxonomy.csv                       # competition data
|   |-- train_audio/                       # path is used to form H5 keys
|   |-- train_soundscapes/
|   `-- train_soundscapes_labels.csv       # labeled soundscape segments
|-- team/exp_eca_push/eca_dataset/
|   `-- all_soundscapes_perch.csv          # from solution artifacts eca/
`-- outputs/
    |-- exp79_eca_teacher/
    |   # ECA-NFNet-L0 teacher checkpoints
    |   |-- v25_sed_fold0_best.pth
    |   |-- v25_sed_fold1_best.pth
    |   `-- v25_sed_fold2_best.pth
    |-- exp79_efficientnet_b0_pretrain/
    |   `-- pretrain_tf_efficientnet_b0_ns_jft_in1k_final.pth
    `-- perch-cache/
        `-- perch_v2_no_dft.onnx
```

Manual H5 source:
[`aman1391/birdclef2026h7`](https://huggingface.co/datasets/aman1391/birdclef2026h7)
-> `birdclef2026.h5`.

Downloaded/arranged artifact sources (the H5 above remains manual):
- ECA unlabeled window list:
  [`rashmibanthia/birdclef-2026-solution-artifacts`](https://www.kaggle.com/datasets/rashmibanthia/birdclef-2026-solution-artifacts?select=eca)
  -> `eca/all_soundscapes_perch.csv`; `reproduce.sh download --sed` arranges it under
  `team/exp_eca_push/eca_dataset/`
- ECA teacher checkpoints:
  [`aman1391/teachermodelsbc2026`](https://www.kaggle.com/datasets/aman1391/teachermodelsbc2026)
  -> `eca_teacher/exp79/v25_sed_fold{0,1,2}_best.pth`;
  `reproduce.sh download --sed` arranges them under `outputs/exp79_eca_teacher/`
- EfficientNet-B0 warm-start checkpoint:
  [`aman1391/sed-b0-pretrain-old-data`](https://www.kaggle.com/code/aman1391/sed-b0-pretrain-old-data)
  notebook output -> `pretrained_sed/pretrain_tf_efficientnet_b0_ns_jft_in1k_final.pth`;
  `reproduce.sh download --sed` arranges it under `outputs/exp79_efficientnet_b0_pretrain/`
- Optional original-run unlabeled 2025 soundscapes:
  pass `--unlabeled_audio_dir_2025 /path/to/train_soundscapes` if reproducing
  the original environment that included those files. The public default is
  empty so the script does not reference a personal local path.

The EfficientNet-B0 warm-start checkpoint is an **input** to M3 fine-tuning, not
an output. `first_5_sec_kd_pretrain_2025.py` loads it via `--pretrain`; the M3
outputs are fold checkpoints written under `--output_dir`.

Example command for one seed:

```bash
export BIRDCLEF_ROOT=/path/to/birdclef-data-root

python solutions/sed/m3_efficientnet_b0/first_5_sec_kd_pretrain_2025.py \
  --folds 0 1 2 \
  --gpu 0 \
  --bs 16 \
  --seed_random 2026 \
  --model tf_efficientnet_b0.ns_jft_in1k \
  --h5 "$BIRDCLEF_ROOT/input/birdclef2026.h5" \
  --train_csv "$BIRDCLEF_ROOT/input/train.csv" \
  --taxonomy_csv "$BIRDCLEF_ROOT/input/taxonomy.csv" \
  --train_audio_dir "$BIRDCLEF_ROOT/input/train_audio" \
  --soundscape_csv "$BIRDCLEF_ROOT/input/train_soundscapes_labels.csv" \
  --soundscape_audio_dir "$BIRDCLEF_ROOT/input/train_soundscapes" \
  --unlabeled_csv "$BIRDCLEF_ROOT/team/exp_eca_push/eca_dataset/all_soundscapes_perch.csv" \
  --unlabeled_audio_dir "$BIRDCLEF_ROOT/input/train_soundscapes" \
  --teacher_dir "$BIRDCLEF_ROOT/outputs/exp79_eca_teacher" \
  --teacher_model eca_nfnet_l0 \
  --kd_weight 0.3 \
  --pretrain "$BIRDCLEF_ROOT/outputs/exp79_efficientnet_b0_pretrain/pretrain_tf_efficientnet_b0_ns_jft_in1k_final.pth" \
  --perch_onnx "$BIRDCLEF_ROOT/outputs/perch-cache/perch_v2_no_dft.onnx" \
  --output_dir "$BIRDCLEF_ROOT/outputs/exp79_efficientnet_b0_seed2026"
```

Repeat the same command with `--seed_random 786` and a separate `--output_dir` to
recreate the 6-checkpoint M3 ensemble member.

Expected outputs per seed: three fold checkpoints in `--output_dir`, named
`v25_kd_unlabeled_fold{0,1,2}_best.pth`.

## Teacher

- ECA-NFNet-L0 teacher checkpoints from `aman1391/teachermodelsbc2026`.
  These are teacher artifacts for distillation, not the M3 student model.

## Published Student Weights For Ensemble

- Kaggle dataset: `aman1391/exp79seedbirdclef2026`
- These are the trained M3/`exp79` student weights consumed by the final ensemble.
