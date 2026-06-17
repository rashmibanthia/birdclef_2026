# seresnext26t_exp79 — M4's 0.6 KD teacher (Kaggle-native)

M4 (`exp185`) distills from **0.6 · SEResNeXt26t (exp79 extra2) + 0.4 · ConvNeXtV2-tiny
(exp178)**. The ConvNeXt teacher is a local trainer ([`../`](../)); **this**
SEResNeXt26t teacher is **Kaggle-native** — a 3-stage backbone pretrain feeding an
exp79-style SED teacher train, all run as Kaggle kernels. We vendor the notebooks
here as the code record and link the kernels. **The trained checkpoints ship in our
artifact dataset** (see [`../../docs/datasets.md`](../../docs/datasets.md)), so
reproducing the ensemble just **downloads the `.pth`** — no retraining.

## Pipeline (Kaggle, in order)
| # | Notebook | Kaggle kernel |
|---|----------|---------------|
| 1 | `1_pretrain.ipynb` | [rashmibanthia/birdclef-2026-seresnext26t-exp79-pretrain](https://www.kaggle.com/code/rashmibanthia/birdclef-2026-seresnext26t-exp79-pretrain) |
| 2 | `2_extra_pretrain.ipynb` | [rashmibanthia/birdclef-2026-seresnext26t-exp79-extra-pretrain](https://www.kaggle.com/code/rashmibanthia/birdclef-2026-seresnext26t-exp79-extra-pretrain) |
| 3 | `3_extra2_pretrain.ipynb` | [rashmibanthia/bc26-seresnext-exp79-extra2](https://www.kaggle.com/code/rashmibanthia/bc26-seresnext-exp79-extra2) |
| 4 | `4_teacher_3fold_train.ipynb` | exp79-style SED teacher, 3 folds (init from the stage-3 backbone; KD from the ECA teacher + Perch-embedding MSE) |

Stages 1→3 progressively pretrain the SEResNeXt26t backbone (base → + Nikita extra
data → extra2 continuation); stage 4 trains the SED teacher from that backbone. The
outputs `seresnext26t_exp79_extra2_fold{0,1,2}_best.pth` are M4's 0.6 KD teachers.

## Reproducing
- **Use the published checkpoints (recommended):** download from the artifact
  dataset ([`datasets.md`](../../docs/datasets.md)) and point M4's
  `SERESNEXT_TEACHER_DIR` at them — no retraining.
- **From scratch:** run notebooks 1→4 on Kaggle (they assume the Kaggle runtime +
  attached datasets).

> These are Kaggle notebooks — not part of the local `reproduce.sh smoke`. The
> locally-runnable teacher is the ConvNeXt one in [`../`](../).
