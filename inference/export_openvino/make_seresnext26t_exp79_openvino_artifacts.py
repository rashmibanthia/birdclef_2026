"""Create Kaggle notebook to export SEResNeXt26t exp79 checkpoints to OpenVINO IR."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
PUSH_DIR = NOTEBOOKS / "seresnext26t_exp79_openvino_artifacts_push"
OUT_NAME = "seresnext26t_exp79_openvino_artifacts.ipynb"

KERNEL_ID = "rashmibanthia/bc26-seresnext26t-exp79-ov-artifacts"
KERNEL_TITLE = "bc26 seresnext26t exp79 ov artifacts"
CHECKPOINT_DATASET = "rashmibanthia/bc26-seresnext26t-exp79-3fold-pth"


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(True),
    }


cells = [
    md(
        """# SEResNeXt26t exp79 3-fold - ONNX + OpenVINO artifacts

This conversion-only notebook consumes the local 5090-trained PyTorch
checkpoints and writes static-batch FP32 artifacts:

```text
/kaggle/working/onnx/sed_seresnext26t_exp79_fold{k}.onnx
/kaggle/working/ov_ir/sed_seresnext26t_exp79_fold{k}.xml
/kaggle/working/ov_ir/sed_seresnext26t_exp79_fold{k}.bin
```

The exported model is the exp79-style 5-second SED student. Perch was used only
during training; these artifacts consume mel spectrograms only.
"""
    ),
    md("## 0. Environment"),
    code(
        """import glob
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path


def install_wheels(patterns, required=True):
    paths = []
    for pat in patterns:
        paths.extend(sorted(glob.glob(f"/kaggle/input/**/{pat}", recursive=True)))
    paths = list(dict.fromkeys(paths))
    if not paths:
        msg = f"No wheels matched {patterns}"
        if required:
            raise FileNotFoundError(msg)
        print("WARNING:", msg)
        return []
    print("Installing wheels:")
    for p in paths:
        print(" ", p)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", *paths], check=True)
    return paths


def ensure_import(module_name, pip_name=None):
    try:
        __import__(module_name)
        return
    except Exception as e:
        print(f"{module_name} import failed: {e!r}")
    pip_name = pip_name or module_name
    print(f"Installing {pip_name} from internet-enabled Kaggle runtime...")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name], check=True)
    __import__(module_name)


install_wheels(["onnxruntime-1.*-cp312-*.whl", "onnxruntime-*.whl"])
install_wheels(["openvino-2025*-cp312-*.whl", "openvino_telemetry-*.whl"])
ensure_import("timm")
ensure_import("onnx")
ensure_import("onnxscript")

import numpy as np
import onnxruntime as ort
import openvino as ov
import timm
import torch
import torch.nn as nn

print("python:", sys.version)
print("torch:", torch.__version__)
print("timm:", timm.__version__)
print("onnxruntime:", ort.__version__)
print("openvino:", ov.__version__)
print("CPU count:", os.cpu_count())
"""
    ),
    md("## 1. Locate Checkpoints"),
    code(
        """KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
EXTRACT_ROOT = KAGGLE_WORKING / "checkpoint_input"
ONNX_ROOT = KAGGLE_WORKING / "onnx"
IR_ROOT = KAGGLE_WORKING / "ov_ir"
EXTRACT_ROOT.mkdir(parents=True, exist_ok=True)
ONNX_ROOT.mkdir(parents=True, exist_ok=True)
IR_ROOT.mkdir(parents=True, exist_ok=True)


def extract_checkpoint_zips():
    for zip_path in sorted(KAGGLE_INPUT.rglob("checkpoints.zip")):
        target = EXTRACT_ROOT / zip_path.parent.name / zip_path.stem
        marker = target / ".extracted"
        if marker.exists():
            continue
        target.mkdir(parents=True, exist_ok=True)
        print(f"extracting {zip_path} -> {target}")
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(target)
        marker.write_text("ok\\n")


def fold_id(path):
    name = path.name
    return int(name.split("fold", 1)[1].split("_", 1)[0])


extract_checkpoint_zips()
ckpt_paths = []
for root in [KAGGLE_INPUT, EXTRACT_ROOT]:
    ckpt_paths.extend(root.rglob("seresnext26t_exp79_fold*_best.pth"))
ckpt_paths = sorted({str(p.resolve()): p for p in ckpt_paths}.values(), key=fold_id)

if not ckpt_paths:
    print("[debug] /kaggle/input roots:")
    for p in sorted(KAGGLE_INPUT.iterdir()):
        print(" ", p)
    print("[debug] extracted files:")
    for p in sorted(EXTRACT_ROOT.rglob("*"))[:200]:
        print(" ", p)
    raise FileNotFoundError("no SEResNeXt26t exp79 checkpoints found")

found_folds = [fold_id(p) for p in ckpt_paths]
print("found folds:", found_folds)
for p in ckpt_paths:
    print(" ", p, f"{p.stat().st_size / 1e6:.1f} MB")
assert found_folds == [0, 1, 2], found_folds
"""
    ),
    md("## 2. Model Contract"),
    code(
        """SR = 32000
DURATION = 5.0
N_MELS = 256
N_FRAMES = 313
N_CLASSES = 234
STATIC_BATCH = 12
BACKBONE_NAME = "seresnext26t_32x4d"


class GeMFreqPool(nn.Module):
    def __init__(self, p_init=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(float(p_init)))
        self.eps = eps

    def forward(self, x):
        p = self.p.clamp(min=1.0)
        return x.clamp(min=self.eps).pow(p).mean(dim=2).pow(1.0 / p)


class AttentionBlock(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.att = nn.Conv1d(in_features, out_features, kernel_size=1, bias=True)
        self.cla = nn.Conv1d(in_features, out_features, kernel_size=1, bias=True)

    def forward(self, x):
        norm_att = torch.softmax(torch.tanh(self.att(x)), dim=-1)
        cla = self.cla(x)
        clip_logits = torch.sum(norm_att * cla, dim=-1)
        frame_logits = cla.transpose(1, 2)
        return clip_logits, frame_logits


class BirdSEDModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            BACKBONE_NAME,
            pretrained=False,
            in_chans=1,
            drop_rate=0.0,
            drop_path_rate=0.1,
            num_classes=0,
            global_pool="",
        )
        with torch.no_grad():
            dummy = torch.randn(1, 1, N_MELS, N_FRAMES)
            out = self.backbone(dummy)
            backbone_dim = int(out.shape[1])
        self.backbone_dim = backbone_dim
        self.gem_pool = GeMFreqPool(p_init=3.0)
        self.pre_drop = nn.Dropout(0.25)
        self.neck = nn.Sequential(
            nn.Linear(backbone_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )
        self.att_head = AttentionBlock(512, N_CLASSES)

    def forward(self, x):
        feat_map = self.backbone(x)
        x = self.gem_pool(feat_map)
        x = self.pre_drop(x)
        x = x.permute(0, 2, 1)
        x = self.neck(x)
        x = x.permute(0, 2, 1)
        clip_logits, frame_logits = self.att_head(x)
        return clip_logits, frame_logits


def load_checkpoint(path):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict) or "model_state_dict" not in obj:
        raise RuntimeError(f"unexpected checkpoint format: {path}")
    return obj


def build_model(path):
    obj = load_checkpoint(path)
    model = BirdSEDModel().cpu().eval()
    missing, unexpected = model.load_state_dict(obj["model_state_dict"], strict=True)
    assert not missing and not unexpected, (missing, unexpected)
    print(f"loaded {path.name}: epoch={obj.get('epoch')} val_auc={obj.get('val_auc')}")
    return model, obj
"""
    ),
    md("## 3. Export ONNX and OpenVINO"),
    code(
        """def sigmoid_np(x):
    x = np.asarray(x, dtype=np.float32)
    x = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def export_fold(ckpt_path):
    fold = fold_id(ckpt_path)
    model, obj = build_model(ckpt_path)
    dummy = torch.randn(STATIC_BATCH, 1, N_MELS, N_FRAMES, dtype=torch.float32)
    onnx_path = ONNX_ROOT / f"sed_seresnext26t_exp79_fold{fold}.onnx"
    xml_path = IR_ROOT / f"sed_seresnext26t_exp79_fold{fold}.xml"

    with torch.no_grad():
        pt_clip, pt_frame = model(dummy)

    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        input_names=["melspec"],
        output_names=["clipwise", "framewise"],
        opset_version=17,
        dynamo=False,
        do_constant_folding=True,
    )

    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    ort_clip, ort_frame = sess.run(None, {"melspec": dummy.numpy()})
    clip_diff = float(np.max(np.abs(pt_clip.numpy() - ort_clip)))
    frame_diff = float(np.max(np.abs(pt_frame.numpy() - ort_frame)))
    assert clip_diff < 1e-4, clip_diff
    assert frame_diff < 1e-4, frame_diff

    t0 = time.time()
    ov_model = ov.convert_model(str(onnx_path), input=[("melspec", [STATIC_BATCH, 1, N_MELS, N_FRAMES])])
    convert_sec = float(time.time() - t0)
    ov.save_model(ov_model, str(xml_path), compress_to_fp16=False)

    row = {
        "fold": fold,
        "checkpoint": ckpt_path.name,
        "epoch": int(obj.get("epoch", -1)),
        "val_auc": float(obj.get("val_auc", float("nan"))),
        "onnx": str(onnx_path.name),
        "xml": str(xml_path.name),
        "bin": str(xml_path.with_suffix(".bin").name),
        "onnx_mb": onnx_path.stat().st_size / 1e6,
        "xml_mb": xml_path.stat().st_size / 1e6,
        "bin_mb": xml_path.with_suffix(".bin").stat().st_size / 1e6,
        "clip_diff": clip_diff,
        "frame_diff": frame_diff,
        "convert_sec": convert_sec,
        "pt_clip_range": [float(pt_clip.min()), float(pt_clip.max())],
        "pt_frame_range": [float(pt_frame.min()), float(pt_frame.max())],
        "pt_prob_range": [float(sigmoid_np(pt_clip.numpy()).min()), float(sigmoid_np(pt_clip.numpy()).max())],
    }
    print(json.dumps(row, indent=2))
    return row


rows = [export_fold(p) for p in ckpt_paths]

meta = {
    "artifact": "seresnext26t_exp79_openvino",
    "model_name": BACKBONE_NAME,
    "folds": [r["fold"] for r in rows],
    "n_classes": N_CLASSES,
    "sr": SR,
    "duration": DURATION,
    "n_fft": 2048,
    "hop_length": 512,
    "n_mels": N_MELS,
    "fmin": 20,
    "fmax": 16000,
    "top_db": 80,
    "target_shape": [N_MELS, N_FRAMES],
    "in_channels": 1,
    "normalization": "zscore",
    "static_batch": STATIC_BATCH,
    "has_framewise": True,
    "clip_frame_blend": 0.5,
    "training": "exp79-style Perch-MSE/KD/unlabeled-Perch, single seed folds 0/1/2",
}
(IR_ROOT / "seresnext26t_exp79_meta.json").write_text(json.dumps(meta, indent=2) + "\\n")
(IR_ROOT / "conversion_summary.json").write_text(json.dumps(rows, indent=2) + "\\n")
(KAGGLE_WORKING / "conversion_summary.json").write_text(json.dumps(rows, indent=2) + "\\n")
print("wrote", IR_ROOT)
"""
    ),
]


def main() -> None:
    nb = {
        "cells": cells,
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
