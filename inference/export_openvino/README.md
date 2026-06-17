# export_openvino/

Provenance and rebuild tooling for the SED OpenVINO artifacts used by the final
CPU-only ensemble.

The public inference notebook does **not** run these exporters. It reads the already
exported M1/M4 OpenVINO IR files from the primary release bundle:
`rashmibanthia/birdclef-2026-solution-artifacts`.

```text
trained SED checkpoints (.pth)
        |
        v
export notebooks / generator scripts in this folder
        |
        v
OpenVINO IR (.xml/.bin) + metadata
        |
        v
birdclef-2026-solution-artifacts/students/*/openvino
        |
        v
inference/ensemble_final.ipynb
```

## Contents

| Path | Purpose |
|---|---|
| `m1_exp179pl_ov_artifacts_push/` | Deployed Kaggle notebook bundle that exported the final M1 `exp179_pl` RegNetY-032 checkpoints to ONNX + OpenVINO IR. |
| `m1_exp179pl_ov_inference_push/` | Standalone M1 OpenVINO inference-check notebook bundle. Useful for debugging the M1 artifact, not used by the final ensemble notebook. |
| `make_seresnext26t_exp79_openvino_artifacts.py` | Base generator/template for SEResNeXt26t OpenVINO artifact export. |
| `make_exp185_hgnetv2_b4_extra2_exp178_openvino_artifacts.py` | Generator that adapts the SEResNeXt template to export the final M4 `exp185` HGNetV2-B4 OpenVINO artifact. |
| `make_exp185_hgnetv2_b4_extra2_exp178_openvino_inference.py` | Generator for a standalone M4 OpenVINO inference-check notebook. |

## Frontend contract

The deployed SED OpenVINO artifacts use the same frontend contract as the final
ensemble notebook:

```text
sample rate: 32 kHz
window:      5 seconds
mel bins:    256
frames:      313
```

If these artifacts are regenerated, keep that contract unchanged unless the final
ensemble notebook is updated at the same time.

## Release note

The `.xml`/`.bin` outputs are intentionally not committed to git. They are release
artifacts and should live in the published artifact bundle documented in
[`../../docs/datasets.md`](../../docs/datasets.md).
