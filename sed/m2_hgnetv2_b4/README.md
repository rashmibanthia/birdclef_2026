# M2 — HGNetV2-B4 SED

- **Role:** weight **0.18**, 3 checkpoints (3 folds)
- **Backbone:** HGNetV2-B4 (timm)
- **Teacher / supervision:** ECA-NFNet-L0 teacher (KD) + Perch-emb MSE + hard BCE; no pseudo-labels
- **Status:** released as trained weights; retraining script included with manual H5 prerequisite

This is `exp94`, an HGNetV2-B4 variant of the V25 SED/KD training recipe using
`eca_nfnet_l0` as the teacher. For score reproduction, use the published student
weights at the end of this file.

The retraining script is [`first_5_sec_kd_pretrain.py`](first_5_sec_kd_pretrain.py);
the required teacher, warm-start, and data paths are listed below.

## Retraining Inputs

`reproduce.sh download --sed` intentionally does **not** fetch the training H5
because it is 100+ GB. To retrain this member, prepare a data root with the
usual `input/` + `outputs/` layout, then place or symlink the large H5 manually.

```text
$BIRDCLEF_ROOT/
├── input/
│   ├── birdclef2026.h5                    # manual: HF dataset below
│   ├── train.csv                          # competition data
│   ├── taxonomy.csv                       # competition data
│   ├── train_audio/                       # path is used to form H5 keys
│   ├── train_soundscapes/
│   └── train_soundscapes_labels.csv       # labeled soundscape segments
├── team/exp_eca_push/eca_dataset/
│   └── all_soundscapes_perch.csv          # from solution artifacts eca/
└── outputs/
    ├── exp94_eca_teacher/
    │   # from aman1391/teachermodelsbc2026
    │   ├── v25_kd_unlabeled_fold0_best.pth
    │   ├── v25_kd_unlabeled_fold1_best.pth
    │   └── v25_kd_unlabeled_fold2_best.pth
    ├── perch-cache/perch_v2_no_dft.onnx
    └── exp181_hgnetv2_b4_exp79_merged_pretrain/
        └── pretrain_hgnetv2_b4_ssld_stage2_ft_in1k_final.pth  # input warm start
```

Manual H5 source:
[`aman1391/birdclef2026h7`](https://huggingface.co/datasets/aman1391/birdclef2026h7)
→ `birdclef2026.h5`.

Downloaded/arranged artifact sources (the H5 above remains manual):
- ECA unlabeled window list:
  [`rashmibanthia/birdclef-2026-solution-artifacts`](https://www.kaggle.com/datasets/rashmibanthia/birdclef-2026-solution-artifacts?select=eca)
  → `eca/all_soundscapes_perch.csv`; `reproduce.sh download --sed` arranges it under
  `team/exp_eca_push/eca_dataset/`
- ECA teacher checkpoints:
  [`aman1391/teachermodelsbc2026`](https://www.kaggle.com/datasets/aman1391/teachermodelsbc2026)
  → `eca_teacher/exp94_withoutpl/v25_kd_unlabeled_fold{0,1,2}_best.pth`;
  `reproduce.sh download --sed` arranges them under `outputs/exp94_eca_teacher/`
- HGNetV2-B4 warm-start checkpoint:
  [`rashmibanthia/birdclef-2026-solution-artifacts`](https://www.kaggle.com/datasets/rashmibanthia/birdclef-2026-solution-artifacts?select=pretrains%2Fexp181_hgnetv2_b4%2Fpth)
  → `pretrains/exp181_hgnetv2_b4/pth/pretrain_hgnetv2_b4_ssld_stage2_ft_in1k_final.pth`;
  `download_data.sh` arranges it under
  `outputs/exp181_hgnetv2_b4_exp79_merged_pretrain/`

The HGNet warm-start checkpoint is an **input** to this M2 fine-tuning run, not
an output. `first_5_sec_kd_pretrain.py` loads it via `--pretrain` before training;
the M2 outputs are the fold checkpoints written under `--output_dir`.

Example command:

```bash
export BIRDCLEF_ROOT=/path/to/birdclef-data-root

python solutions/sed/m2_hgnetv2_b4/first_5_sec_kd_pretrain.py \
  --folds 0 1 2 \
  --gpu 0 \
  --bs 16 \
  --model hgnetv2_b4.ssld_stage2_ft_in1k \
  --h5 "$BIRDCLEF_ROOT/input/birdclef2026.h5" \
  --train_csv "$BIRDCLEF_ROOT/input/train.csv" \
  --taxonomy_csv "$BIRDCLEF_ROOT/input/taxonomy.csv" \
  --train_audio_dir "$BIRDCLEF_ROOT/input/train_audio" \
  --soundscape_csv "$BIRDCLEF_ROOT/input/train_soundscapes_labels.csv" \
  --soundscape_audio_dir "$BIRDCLEF_ROOT/input/train_soundscapes" \
  --unlabeled_csv "$BIRDCLEF_ROOT/team/exp_eca_push/eca_dataset/all_soundscapes_perch.csv" \
  --unlabeled_audio_dir "$BIRDCLEF_ROOT/input/train_soundscapes" \
  --teacher_dir "$BIRDCLEF_ROOT/outputs/exp94_eca_teacher" \
  --teacher_model eca_nfnet_l0 \
  --kd_weight 0.3 \
  --pretrain "$BIRDCLEF_ROOT/outputs/exp181_hgnetv2_b4_exp79_merged_pretrain/pretrain_hgnetv2_b4_ssld_stage2_ft_in1k_final.pth" \
  --perch_onnx "$BIRDCLEF_ROOT/outputs/perch-cache/perch_v2_no_dft.onnx" \
  --output_dir "$BIRDCLEF_ROOT/outputs/exp94_hgnetv2_b4_v25_kd_unlabeled"
```

Expected outputs: three fold checkpoints in `--output_dir`, named
`v25_kd_unlabeled_fold{0,1,2}_best.pth`.

## Teacher
- ECA-NFNet-L0 teacher checkpoints from `aman1391/teachermodelsbc2026`.
  These are teacher artifacts for distillation, not the M2 student model.

## Published Student Weights For Ensemble
- Kaggle dataset: `aman1391/exp94birdclef2026`
- These are the trained M2/`exp94` student weights consumed by the final ensemble.
