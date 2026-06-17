# teachers/

Frozen CNN teachers supplying logit-KD targets to the SED students.

| Teacher | Feeds | Source |
|---|---|---|
| ConvNeXtV2-tiny (exp178) | M1, 0.4 of M4 | ✅ local trainer here (`run_exp178_…`) |
| SEResNeXt26t (exp79 extra2) | 0.6 of M4 | ✅ Kaggle-native — [`seresnext26t_exp79/`](seresnext26t_exp79/); ckpts ship in the artifact dataset |
| ECA-NFNet-L0 | M2, M3 | Downloaded from `aman1391/teachermodelsbc2026` by `reproduce.sh download --sed` |

## What `reproduce.sh teacher` builds
**Only the ConvNeXtV2-tiny teacher** (`exp178`, model `convnextv2_tiny.fcmae_ft_in22k_in1k`,
3 folds) → `outputs/exp178_convnextv2_exp79_teacher_3fold_local/`. It needs only the
competition data (no `--full` / `--sed`).

The other two teachers above are **not** built by this command. SEResNeXt26t is
Kaggle-native and ships as downloaded checkpoints ([`seresnext26t_exp79/`](seresnext26t_exp79/)).
ECA-NFNet-L0 checkpoints are downloaded selectively into `outputs/exp94_eca_teacher/`
and `outputs/exp79_eca_teacher/` for M2/M3 retraining.
