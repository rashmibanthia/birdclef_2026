# inference/

The final CPU-only Kaggle code submission: decode each soundscape once → one shared
OpenVINO log-mel batch reused across SED streams → run all SED streams + the
proto branch → per-class rank fusion → post-processing. Kaggle runs the notebook and
generates `submission.csv` inside that code-submission environment.
Budget: **≤ 90 min CPU**, no GPU, no internet.

Public inference-only rerun:
https://www.kaggle.com/code/rashmibanthia/bc26-ens952-exp179pl-less-epochs-exp185-f1

## Files (this folder)  ✅ present
- `ensemble_final.ipynb` — the 0.95313 notebook (outputs stripped); self-contained, including
  the shared OpenVINO log-mel batch + SED inference (it `%%writefile`s and runs its own `sed_shared_ov.py`).
- `kernel-metadata.json` — final attached sources (see `../docs/datasets.md`).
- `export_openvino/` — SED → OpenVINO IR export:
  - `m1_exp179pl_ov_artifacts_push/`, `m1_exp179pl_ov_inference_push/` — **deployed M1 (PL)** exporter (Kaggle kernels).
  - `make_exp185_*_openvino_*` — M4 exporter (generates a `*_push` notebook).
  - `make_seresnext26t_exp79_openvino_artifacts.py` — shared base generator the M4 exporter `importlib`-loads.

## Rank fusion
`0.40·M5(proto) + 0.18·M1 + 0.18·M2 + 0.18·M3 + 0.06·M4`, then lightweight
cross-branch corrections + sonotype mirroring + per-class thresholds (working
note Appendix A.3).

## Attached artifacts
Our M1/M4 OpenVINO artifacts come from
`rashmibanthia/birdclef-2026-solution-artifacts`; M2/M3 from `aman1391/*`; Perch +
ProtoSSM from third-party publics. See `../docs/datasets.md`.
