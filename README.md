# BirdCLEF+ 2026 — Solution Code

Code for our BirdCLEF+ 2026 solution (**27th place**): a runtime-constrained,
two-branch rank-fusion ensemble that scored **private 0.95313 / public 0.95347**.

- **Competition:** https://www.kaggle.com/competitions/birdclef-2026
- **Kaggle solution post:** https://www.kaggle.com/competitions/birdclef-2026/writeups/listen-to-the-pantanal
- **Inference notebook (Kaggle):**
  https://www.kaggle.com/code/rashmibanthia/bc26-ens952-exp179pl-less-epochs-exp185-f1

> **Code-only repo** — model weights and audio are **not** committed; they are
> published as Kaggle / HF datasets (see [`docs/datasets.md`](docs/datasets.md)).
> Set up the training environment with [`docs/environment.md`](docs/environment.md).

## Quickstart

Local setup, downloads, smoke tests, and training stages run through one script —
[`reproduce.sh`](reproduce.sh) — which always operates on your **data root** (the dir
with `input/` + `outputs/`), so a stage can't be launched from the wrong directory.
The final score is reproduced by rerunning the public Kaggle code notebook linked
above.

Local commands are for smoke tests, artifact inspection, and retraining. 
From the repo root:

```bash
# Local training/smoke environment only:
bash reproduce.sh setup              # build the bcenv venv (CUDA 12.8 / RTX 5090)

# Before download: install/configure the Kaggle CLI token (~/.kaggle/kaggle.json)
# and accept the BirdCLEF competition rules in Kaggle.

# Optional local mirror of those assets, for inspection/smoke tests/training:
bash reproduce.sh download           # competition data + published weights/artifacts -> input/ + outputs/

# B) Retrain M1 (RegNetY-032 pseudo-label student) end-to-end:
bash reproduce.sh download --sed     # + ~120 GB waveform cache, pseudo-labels, unlabeled list
bash reproduce.sh smoke m1           # optional: 1-2 epoch sanity check
bash reproduce.sh m1                 # full 3-fold retrain
```

`reproduce.sh` also covers `m4 · teacher · pretrain · all`; run it with no
arguments for the full list. Deeper docs: environment
[`docs/environment.md`](docs/environment.md) · data provenance
[`docs/datasets.md`](docs/datasets.md) · full runbook
[`docs/reproduce.md`](docs/reproduce.md).

## Summary

BirdCLEF+ 2026 required detecting 234 bird, amphibian, mammal, reptile, and
insect classes in 5-second windows from passive-acoustic-monitoring soundscapes
recorded in the Brazilian Pantanal, under severe focal-to-soundscape domain
shift, scarce labeled target-domain data, and a **90-minute CPU-only** inference
limit. Our system combines OpenVINO-deployed log-mel SED CNNs with a
complementary Perch/ProtoSSM branch, fused by per-class rank averaging (no
learned calibration on the small labeled-soundscape set).

## Final ensemble (5 members, 2 branches)

| ID | Branch | Model family | Ckpts | Teacher / feature source | PL | Weight |
|----|--------|--------------|------:|--------------------------|----|-------:|
| M1 | RegNetY-032 pseudo-label SED | RegNetY-032 | 3 | ConvNeXtV2-tiny teacher | Yes | 0.18 |
| M2 | HGNetV2-B4 SED | HGNetV2-B4 | 3 | ECA-NFNet-L0 teacher | No | 0.18 |
| M3 | EfficientNet-B0 SED | EfficientNet-B0 | 6 | ECA-NFNet-L0 teacher | No | 0.18 |
| M4 | HGNetV2-B4 diversity SED | HGNetV2-B4 | 1 | 0.6 SEResNeXt26t + 0.4 ConvNeXtV2-tiny | No | 0.06 |
| M5 | ProtoSSM / Perch branch | Perch emb. + SSM + MLP probes + residual SSM | 1 | Perch v2 logits + embeddings | No | 0.40 |

Per-class **rank fusion**:
`0.40·M5(proto) + 0.18·M1 + 0.18·M2 + 0.18·M3 + 0.06·M4`
(equivalently `0.40·proto + 0.18·exp179_pl + 0.18·exp94 + 0.18·exp79 + 0.06·exp185_f1`),
followed by lightweight cross-branch post-processing. See the final notebook in
[`inference/`](inference/) for the exact blend and gates.

### SED training signal flow

```text
focal recordings + labeled soundscapes
        |
        +--> hard clip/frame BCE -----------------------------+
        |                                                     |
        +--> Perch v2 embedding targets -- MSE ---------------+
                                                              |
unlabeled soundscape windows                                  |
        +--> Perch v2 embedding targets -- MSE ---------------+--> SED student
                                                              |
frozen CNN teacher                                            |
        +--> 234-class logits -- cosine KD -------------------+
                                                              |
selected pseudo-positive windows                             |
        +--> positive-only masked BCE on selected classes ----+
                                                              v
                                      SED checkpoints -> OpenVINO export
```

## Model AUC

| Model or branch | Private | Public |
|---|---:|---:|
| **Final ensemble** | **0.95313** | **0.95347** |
| M1: RegNetY-032 PL SED | 0.94801 | 0.93405 |
| M4: HGNetV2-B4 diversity SED | 0.94608 | 0.93385 |
| M2: HGNetV2-B4 SED | 0.94572 | 0.93473 |
| M3: EfficientNet-B0 SED | 0.94238 | 0.93380 |
| M5: ProtoSSM/Perch branch | 0.92539 | 0.92874 |

## Repo layout

```
.
├── reproduce.sh   one entry point: setup · download · smoke · pretrain/teacher/m1/m4 · all
├── scripts/       setup_env.sh (→ `reproduce.sh setup`) · download_data.sh (→ `reproduce.sh download`)
├── pretrain/      backbone pretrain on prior-year 2021–2025 + Nikita (M1/M4)
├── sed/
│   ├── m1_regnety032_pl/    RegNetY-032 + pseudo-labels        ✅
│   ├── m2_hgnetv2_b4/       HGNetV2-B4                         ✅
│   ├── m3_efficientnet_b0/  EfficientNet-B0                    ✅
│   └── m4_hgnetv2_b4_div/   HGNetV2-B4 diversity side stream   ✅
├── teachers/      ConvNeXtV2-tiny + SEResNeXt26t + ECA-NFNet-L0
├── inference/     final ensemble notebook, shared-OV SED batch, OpenVINO export
└── docs/          reproduce.md, datasets.md, environment.md
```

> The **exp187 pseudo-labels** (M1) are a download artifact, not generated in this repo:
> `reproduce.sh download --sed` fetches them; the generator + experiment note ship in the
> artifacts dataset's `pseudo_labels/` (`code/`, `docs/`). See [`docs/datasets.md`](docs/datasets.md).

## Contributors

- Aman Kapoor — [kaggle.com/aman1391](https://www.kaggle.com/aman1391)
- Rashmi Banthia — [kaggle.com/rashmibanthia](https://www.kaggle.com/rashmibanthia)
- Stefano Morelli — [kaggle.com/steubk](https://www.kaggle.com/steubk)

## License

[MIT](LICENSE) © 2026 Aman Kapoor, Rashmi Banthia, Stefano Morelli
