# Reproduce the final ensemble (private 0.95313)

Dependency-ordered. **Everything runs through [`reproduce.sh`](../reproduce.sh) from
the repo root** — it `cd`s to your data root and uses the `bcenv` venv, so the commands
below need no paths, no activation, and no `PYTHON_BIN` prefix. Legend: ✅ assembled
here · ⏳ pending · *external* = linked, not re-hosted.

> **Just want the score?** Rerun the public Kaggle inference notebook
> ([latest version](https://www.kaggle.com/code/rashmibanthia/bc26-ens952-exp179pl-less-epochs-exp185-f1))
> with the published artifacts attached — no training and no local download required.
> See [Reproduce only the score](#reproduce-only-the-score) at the bottom.

## 0. Local environment & data
These commands prepare a local data root for smoke tests and retraining. They are not
how the Kaggle inference notebook receives its weights; Kaggle mounts notebook
attachments under `/kaggle/input`.

`download` uses the Kaggle CLI. Before running it, put your API token at
`~/.kaggle/kaggle.json` (`chmod 600`) or export `KAGGLE_USERNAME` / `KAGGLE_KEY`, and
accept the BirdCLEF competition rules on Kaggle. For `download --full`, also accept the
prior-year BirdCLEF competition rules.

```bash
bash reproduce.sh setup            # build the bcenv venv (details: environment.md)
bash reproduce.sh download         # our weights + competition data -> input/ + outputs/
#   download --sed    also the SED-student training extras (~120 GB waveform cache
#                     + unlabeled list + exp187 pseudo-labels + ECA teachers)
#   download --full   also the backbone-pretrain inputs (prior-year BirdCLEF + Nikita)
```
`download` fetches *and* arranges everything into `input/` + `outputs/`. Provenance:
[`datasets.md`](datasets.md).

## Smoke test first (recommended)
Confirm the assembled code runs end-to-end — 1–2 epochs / a few batches per stage,
reusing existing pretrains/teachers/caches; nothing real is overwritten (output goes to
`outputs/_smoke/`). A **pipeline-correctness** check, **not** a 0.95313 reproduction.
```bash
bash reproduce.sh smoke            # all stages; prints PASS/FAIL per stage
bash reproduce.sh smoke m1 m4      # or a subset
SMOKE=1 bash reproduce.sh pretrain # one stage in smoke mode
```
| Stage | Runs (1–2 ep) | Reuses (must already exist) |
|---|---|---|
| `pretrain` | exp176 engine, 1 ep / 2 batches | BirdCLEF 2021–2025 + Nikita, Perch ONNX (`--full`) |
| `teacher`  | exp178 ConvNeXtV2, fold 0 | competition data |
| `m1`       | exp179_pl student, fold 0 | exp176 pretrain, exp178 teacher, exp187 PL, soundscapes (`--sed`) |
| `m4`       | exp185 student, fold 0 | exp181 pretrain, seresnext26t + exp178 teachers |

Not covered (verify separately): OpenVINO export + the inference notebook are Kaggle
kernels (steps 5 & 7); the SEResNeXt26t teacher is Kaggle-native (smoke reuses its
downloaded checkpoints).

## 1. Backbone pretrain (prior-year 2021–2025 + Nikita)  ✅
```bash
bash reproduce.sh pretrain         # RegNetY-032 (exp176, M1) + HGNetV2-B4 (exp181, M4)
```
→ `outputs/exp176_…/…final.pth` and `outputs/exp181_…/…final.pth`. One shared engine
(Perch-embedding MSE, 2026 species excluded). See [`pretrain/`](../pretrain/). Needs
`download --full` data.

## 2. Teachers
- ✅ **ConvNeXtV2-tiny** (M1 + 0.4 of M4) — `bash reproduce.sh teacher`
- ✅ **SEResNeXt26t** (0.6 of M4) — Kaggle-native; notebooks + kernels in
  [`teachers/seresnext26t_exp79/`](../teachers/seresnext26t_exp79/). Checkpoints ship in
  the artifact dataset (downloaded), so the ensemble needs no retraining here.
- ✅ **ECA-NFNet-L0** (M2/M3) — frozen checkpoints from
  `aman1391/teachermodelsbc2026`; `download --sed` arranges them for M2/M3 retraining.

## 3. Pseudo-labels (M1 only)
The exp187 positive-only pseudo-labels are a **download artifact**, not regenerated here —
`reproduce.sh download --sed` fetches them into `outputs/exp187_hgb6_exp105_pseudo_labels`.
The generator (`make_exp187_…py`) + an experiment note ship in the artifacts dataset's
`pseudo_labels/code` + `pseudo_labels/docs` for reference.

## 4. SED students  ✅
```bash
bash reproduce.sh m1   # RegNetY-032 PL student (needs step 1 M1 pretrain, step 2 ConvNeXt, step 3 PL)
bash reproduce.sh m4   # HGNetV2-B4 diversity (needs step 1 M4 pretrain, step 2 SEResNeXt + ConvNeXt)
```
M2 (`exp94`) and M3 (`exp79`) retraining scripts are included under [`sed/`](../sed/).
They are not exposed as top-level `reproduce.sh m2/m3` stages yet; use their member
READMEs after `download --sed` plus the manual training H5.

## 5. OpenVINO export  ✅ (M1/M4)
Kaggle kernels — see [`inference/export_openvino/`](../inference/export_openvino/).
- M1: `m1_exp179pl_ov_artifacts_push/`
- M4: `make_exp185_*_openvino_*` → generated `*_push` notebook.

## 6. ProtoSSM / Perch branch (M5) — external
Trained by **steubk's public Kaggle kernel**
[`steubk/birdclef-2026-ssm-s42-train-less-epochs`](https://www.kaggle.com/code/steubk/birdclef-2026-ssm-s42-train-less-epochs)
(linked, not re-hosted). Inference is integrated inline in
[`inference/ensemble_final.ipynb`](../inference/ensemble_final.ipynb) (`LightProtoSSM`),
consuming Perch v2 embeddings/logits.

## 7. Final ensemble  ✅
[`inference/ensemble_final.ipynb`](../inference/ensemble_final.ipynb) — the Kaggle
code-submission notebook; the public rerun target is
[the latest Kaggle version](https://www.kaggle.com/code/rashmibanthia/bc26-ens952-exp179pl-less-epochs-exp185-f1).
It builds one shared OpenVINO log-mel batch across SED streams + the proto branch,
per-class rank fuses
`0.40·proto + 0.18·M1 + 0.18·M2 + 0.18·M3 + 0.06·M4`, then applies post-processing.
The submitted artifact is the notebook/code; `submission.csv` is generated inside the
Kaggle run. **≤ 90 min CPU.**

## Reproduce only the score
Skip all training and local setup: rerun the public Kaggle notebook
[bc26-ens952-exp179pl-less-epochs-exp185-f1](https://www.kaggle.com/code/rashmibanthia/bc26-ens952-exp179pl-less-epochs-exp185-f1).
Its sources are listed in
[`inference/kernel-metadata.json`](../inference/kernel-metadata.json). Kaggle mounts
those datasets, model sources, and kernel outputs under `/kaggle/input`; the notebook
reads the trained checkpoints/OpenVINO IR from there and generates the submission
during the Kaggle code run.

`bash reproduce.sh download` is only a local mirror/arrangement step. It fetches the
same released artifacts into `input/` + `outputs/` for inspection, smoke tests, and
retraining support. It does not upload or attach anything to Kaggle, and a local
inference run would only be a smoke check, not evidence of the competition score.
