"""Create standalone exp185 HGNetV2-B4 OpenVINO inference notebook."""

from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
PUSH_DIR = NOTEBOOKS / "exp185_hgnetv2_b4_extra2_exp178_openvino_inference_push"
OUT_NAME = "exp185_hgnetv2_b4_extra2_exp178_openvino_inference.ipynb"

ARTIFACT_KERNEL = "rashmibanthia/bc26-exp185-hgnetv2-b4-extra2-exp178-ov-artifacts"
KERNEL_ID = "rashmibanthia/bc26-exp185-hgnetv2-b4-extra2-exp178-ov-inference"
KERNEL_TITLE = "bc26 exp185 hgnetv2 b4 extra2 exp178 ov inference"

BASE_GENERATOR = ROOT / "scripts" / "make_seresnext26t_exp79_openvino_inference.py"


def load_base_module():
    spec = importlib.util.spec_from_file_location("_seresnext_exp79_ov_inference", BASE_GENERATOR)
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
    ("seresnext26t_exp79", "exp185_hgnetv2_b4_extra2_exp178"),
    ("bc26-seresnext26t-exp79-ov-artifacts", "bc26-exp185-hgnetv2-b4-extra2-exp178-ov-artifacts"),
    ("bc26-seresnext26t-exp79-ov-inference", "bc26-exp185-hgnetv2-b4-extra2-exp178-ov-inference"),
]


def rewrite_text(text: str) -> str:
    for old, new in REPLACEMENTS:
        text = text.replace(old, new)
    return text


def rewrite_cells(cells: list[dict]) -> list[dict]:
    cells = copy.deepcopy(cells)
    for cell in cells:
        cell["source"] = [rewrite_text(part) for part in cell.get("source", [])]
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
        "enable_internet": False,
        "dataset_sources": [
            "rashmibanthia/openvino-wheels-bc26",
        ],
        "competition_sources": ["birdclef-2026"],
        "kernel_sources": [ARTIFACT_KERNEL],
        "model_sources": [],
    }
    (PUSH_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {PUSH_DIR / OUT_NAME}")
    print(f"wrote {PUSH_DIR / 'kernel-metadata.json'}")


if __name__ == "__main__":
    main()
