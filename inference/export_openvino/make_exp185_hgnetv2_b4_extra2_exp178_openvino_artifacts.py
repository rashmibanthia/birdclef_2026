"""Create Kaggle notebook to export exp185 HGNetV2-B4 checkpoints to OpenVINO IR."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
PUSH_DIR = NOTEBOOKS / "exp185_hgnetv2_b4_extra2_exp178_openvino_artifacts_push"
OUT_NAME = "exp185_hgnetv2_b4_extra2_exp178_openvino_artifacts.ipynb"

KERNEL_ID = "rashmibanthia/bc26-exp185-hgnetv2-b4-extra2-exp178-ov-artifacts"
KERNEL_TITLE = "bc26 exp185 hgnetv2 b4 extra2 exp178 ov artifacts"
CHECKPOINT_DATASET = "rashmibanthia/bc26-exp185-hgnetv2-b4-extra2-exp178-3fold-pth"

BASE_GENERATOR = ROOT / "scripts" / "make_seresnext26t_exp79_openvino_artifacts.py"


def load_base_module():
    spec = importlib.util.spec_from_file_location("_seresnext_exp79_ov_artifacts", BASE_GENERATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {BASE_GENERATOR}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


REPLACEMENTS = [
    ("SEResNeXt26t exp79", "Exp185 HGNetV2-B4 extra2/exp178 teacher blend"),
    ("SEResNeXt26t", "HGNetV2-B4"),
    ("SEResNeXt exp79", "HGNetV2 exp185"),
    ("SEResNeXt", "HGNetV2"),
    ("seresnext26t_32x4d", "hgnetv2_b4.ssld_stage2_ft_in1k"),
    ("seresnext26t_exp79", "exp185_hgnetv2_b4_extra2_exp178"),
    ("exp185_hgnetv2_b4_extra2_exp178_fold*_best.pth", "exp185_fold*_best.pth"),
    ("no exp185_hgnetv2_b4_extra2_exp178 checkpoints found", "no exp185 checkpoints found"),
    (
        "training\": \"exp79-style Perch-MSE/KD/unlabeled-Perch, single seed folds 0/1/2\"",
        "training\": \"exp185 HGNetV2-B4 exp79-style student, exp181 merged-source init, KD from 0.6*SEResNeXt26t extra2 + 0.4*exp178 ConvNeXtV2, Perch-MSE/unlabeled-Perch, single seed folds 0/1/2\"",
    ),
    (
        """    ov.save_model(ov_model, str(xml_path), compress_to_fp16=False)

    row = {""",
        """    ov.save_model(ov_model, str(xml_path), compress_to_fp16=False)

    core = ov.Core()
    compiled = core.compile_model(str(xml_path), "CPU")
    req = compiled.create_infer_request()
    req.infer({compiled.input(0): dummy.numpy()})
    ov_clip = np.array(req.get_output_tensor(0).data, dtype=np.float32, copy=True)
    ov_frame = np.array(req.get_output_tensor(1).data, dtype=np.float32, copy=True)
    ov_clip_diff = float(np.max(np.abs(pt_clip.numpy() - ov_clip)))
    ov_frame_diff = float(np.max(np.abs(pt_frame.numpy() - ov_frame)))
    assert ov_clip_diff < 1e-3, ov_clip_diff
    assert ov_frame_diff < 1e-3, ov_frame_diff

    row = {""",
    ),
    (
        """        "clip_diff": clip_diff,
        "frame_diff": frame_diff,""",
        """        "clip_diff": clip_diff,
        "frame_diff": frame_diff,
        "ov_clip_diff": ov_clip_diff,
        "ov_frame_diff": ov_frame_diff,""",
    ),
]


def rewrite_text(text: str) -> str:
    for old, new in REPLACEMENTS:
        text = text.replace(old, new)
    return text


def rewrite_cells(cells: list[dict]) -> list[dict]:
    cells = copy.deepcopy(cells)
    for cell in cells:
        source = "".join(cell.get("source", []))
        cell["source"] = rewrite_text(source).splitlines(True)
    return cells


def main() -> None:
    base = load_base_module()
    nb = {
        "cells": rewrite_cells(base.cells),
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    PUSH_DIR.mkdir(parents=True, exist_ok=True)
    (PUSH_DIR / OUT_NAME).write_text(json.dumps(nb, indent=1) + "\n")
    meta = {
        "id": KERNEL_ID,
        "title": KERNEL_TITLE,
        "code_file": OUT_NAME,
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [
            "rishikeshjani/perch-onnx-for-birdclef-2026",
            "rashmibanthia/openvino-wheels-bc26",
            CHECKPOINT_DATASET,
        ],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (PUSH_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {PUSH_DIR / OUT_NAME}")
    print(f"wrote {PUSH_DIR / 'kernel-metadata.json'}")


if __name__ == "__main__":
    main()
