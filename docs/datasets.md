# Datasets & weights

Code-only repo — all data and weights live on Kaggle / HF / the model hub. For local
smoke tests and retraining, `reproduce.sh download` mirrors the needed assets into
`input/` + `outputs/` (details: [`reproduce.md`](reproduce.md)). For score
reproduction, the Kaggle code-submission notebook attaches the same released artifacts
directly under `/kaggle/input`.

## Primary solution artifact bundle
**`rashmibanthia/birdclef-2026-solution-artifacts`** packages all the trained checkpoints
(pretrains exp176/exp181, teachers ConvNeXtV2 + SEResNeXt26t, M1/M4 students as `.pth` +
ONNX + OpenVINO IR, the seresnext veto) plus the **exp187 pseudo-labels** (`pseudo_labels/`,
incl. the generator `code/`) and the **eca unlabeled Perch list** (`eca/`) — layout
`pretrains/ teachers/ students/ aux/ pseudo_labels/ eca/` with a `manifest.json`. It is
our main consolidated artifact bundle, but not the only release dataset: M2/M3 weights,
OpenVINO wheels, ProtoSSM outputs, Perch assets, and competition data are attached as
separate Kaggle datasets/kernel/model sources below. The same sources are mirrored
locally only for inspection, smoke tests, and retraining support.

## `reproduce.sh download` — local artifact mirror
| Dataset / source | Slug / ID | For | Visibility |
|---|---|---|---|
| Competition data | `birdclef-2026` | everything | public (comp) |
| **Primary solution artifact bundle** (M1/M4/pretrains/teachers + PL + eca) | `rashmibanthia/birdclef-2026-solution-artifacts` | M1, M4, retraining support | public |
| M2 weights (HGNetV2-B4) | `aman1391/exp94birdclef2026` | M2 | pending public |
| M3 weights (EfficientNet-B0) | `aman1391/exp79seedbirdclef2026` | M3 | pending public |
| ProtoSSM core | `steubk/birdclef-2026-ssm-s42-train-less-epochs` (kernel) | M5 | public |
| OpenVINO wheels | `rashmibanthia/openvino-wheels-bc26` | inference runtime | public |
| Perch v2 no-DFT ONNX | `tuckerarrants/perch-v2-no-dft-onnx` | SED Perch-embedding targets | public (3rd-party) |

## `+ --sed` — retrain the SED students
On top of the released pretrains + teachers above:
| Dataset / source | Slug / ID | For | Visibility |
|---|---|---|---|
| **Waveform cache (~120 GB)** | `tuckerarrants/birdclef-2026-waveform-cache` | cached training / unlabeled audio for Perch-embedding distillation | public (3rd-party) |
| Training H5 (manual) | HF `aman1391/birdclef2026h7` | M2/M3 retraining (`input/birdclef2026.h5`) | public HF dataset |
| exp187 pseudo-labels | artifacts → `pseudo_labels/` | M1 positive-only PL | ships with artifacts |
| eca unlabeled list | artifacts → `eca/all_soundscapes_perch.csv` | SED distill (all members) | ships with artifacts |
| ECA-NFNet-L0 teacher checkpoints | `aman1391/teachermodelsbc2026` | M2/M3 KD retraining | pending public |
| EfficientNet-B0 warm-start | `aman1391/sed-b0-pretrain-old-data` kernel output | M3 retraining | public Kaggle kernel |

## `+ --full` — from-scratch backbone pretrain
| Dataset / source | Slug / ID | For | Visibility |
|---|---|---|---|
| **Prior-year BirdCLEF 2021–2025** | comps `birdclef-2021 … 2025` | backbone pretraining (2026 species excluded) | public (comps) |
| **Nikita 2025 extra-data** | `nikitababich/birdclef2025-1st-place-extra-data` | extra / source-safe pretrain data (feeds M1) | public (3rd-party) |

## Kaggle inference notebook
`inference/ensemble_final.ipynb` is the score-reproduction path: rerun the public
Kaggle code notebook
([latest version](https://www.kaggle.com/code/rashmibanthia/bc26-ens952-exp179pl-less-epochs-exp185-f1))
on Kaggle CPU. Its attached sources
(`inference/kernel-metadata.json`) are the primary solution artifact bundle (M1/M4
OpenVINO IR), OpenVINO wheels, M2/M3 weights, the ProtoSSM kernel, competition data,
and Perch-no-DFT from above, **plus the inference-only Perch**. The notebook consumes
Kaggle-mounted paths under `/kaggle/input`; it does not consume your local `outputs/`
directory created by `reproduce.sh download`.

| Dataset / source | Slug / ID | For |
|---|---|---|
| Perch v2 ONNX | `rishikeshjani/perch-onnx-for-birdclef-2026` | M5 / Perch features |
| Perch v2 (model hub) | `google/bird-vocalization-classifier` (`perch_v2_cpu`) | M5 |
