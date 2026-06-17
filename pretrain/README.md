# pretrain/ — backbone pretrain on prior-year BirdCLEF (2021–2025 + Nikita)

Pretrains the SED backbones on **BirdCLEF 2021–2025 + source-safe extra data (Nikita
1st-place 2025), EXCLUDING 2026 species** — the "what do bird calls sound like in
general?" step. M1/M4 students start from these checkpoints; **this is the only place the
prior-year data is used** (the SED finetuners see 2026 data only).

## What `reproduce.sh pretrain` builds
It runs **both** SED-student backbones, in sequence (needs `reproduce.sh download --full` data):

| # | Backbone | For | Script | Output checkpoint |
|---|----------|-----|--------|-------------------|
| 1 | RegNetY-032 (exp176) | **M1** | `run_exp176_regnety032_exp79_merged_pretrain.sh` | `outputs/exp176_regnety032_exp79_merged_pretrain/pretrain_regnety_032_final.pth` |
| 2 | HGNetV2-B4 (exp181) | **M4** | `run_exp181_hgnetv2_b4_exp79_merged_pretrain.sh` | `outputs/exp181_hgnetv2_b4_exp79_merged_pretrain/pretrain_hgnetv2_b4_ssld_stage2_ft_in1k_final.pth` |

To pretrain just **one**, run its script directly from the data root, e.g.
`bash pretrain/run_exp176_regnety032_exp79_merged_pretrain.sh`.

**Engine:** `exp176_regnety032_exp79_merged_pretrain.py` — one self-contained trainer
(exp79/V25 5s mel frontend; detached source-label SED head; backbone learns via **Perch v2
embedding MSE**). Both reuse it; M4 is the same engine with `--model hgnetv2_b4.ssld_stage2_ft_in1k`.

## Data (fetched by `reproduce.sh download --full`; provenance: [`../docs/datasets.md`](../docs/datasets.md))
| Arg | Path (default) | Source |
|---|---|---|
| `--data_2021…2025` | `input/birdclef-202{1..5}` | Kaggle comps `birdclef-2021 … birdclef-2025` |
| `--extra_data` | `input/birdclef-extradata` | Nikita `nikitababich/birdclef2025-1st-place-extra-data` |
| `--perch_onnx` | `outputs/perch-cache/perch_v2_no_dft.onnx` | Perch v2 no-DFT ONNX |
| `--data_2026` | `input` | competition `birdclef-2026` (2026 species exclude-list only) |

## Fast smoke
The engine has subset knobs (`--max_batches_per_epoch N`, `--epoch_samples N`); the
`pretrain` stage of `reproduce.sh smoke` uses them to prove the 2021–2025 path runs in a
few minutes (not a full pretrain).
