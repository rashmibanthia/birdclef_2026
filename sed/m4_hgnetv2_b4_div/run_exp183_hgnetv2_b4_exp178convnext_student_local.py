#!/usr/bin/env python3
"""Run the exp183 HGNetV2-B4 exp79-style 3-fold student locally.

This is the exp179 5-second student setup with only the student side changed:
RegNetY-032 + exp176 pretrain is replaced by HGNetV2-B4 + exp181 pretrain.
The fold-matched exp178 ConvNeXtV2 teacher, online Perch, and unlabeled Perch
contract are kept intact.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


# Data, caches and teacher checkpoints live in the competition repo; run from its
# root, or point BIRDCLEF_ROOT at it.
ROOT = Path(os.environ.get("BIRDCLEF_ROOT") or Path.cwd()).resolve()
# The base SED trainer ships in this repo (base/) — patched below.
BASE_SCRIPT = Path(__file__).resolve().parents[2] / "base" / "train_eca_kaggle.py"
STUDENT_MODEL = "hgnetv2_b4.ssld_stage2_ft_in1k"
TEACHER_MODEL = "convnextv2_tiny.fcmae_ft_in22k_in1k"


def build_script() -> str:
    script = BASE_SCRIPT.read_text()
    script = script.replace("#!/usr/bin/env python\n\"\"\"", "#!/usr/bin/env python\nr\"\"\"", 1)

    # Match the exp176/exp181 source-pretrain Perch objective and head shape.
    script = script.replace(
        "d_loss = 1.0 - F.cosine_similarity(distill_pred, perch_emb, dim=1).mean()",
        "d_loss = F.mse_loss(distill_pred, perch_emb)",
    )
    script = script.replace(
        "ul_loss = 1.0 - F.cosine_similarity(ul_distill_pred, ul_perch_emb, dim=1).mean()",
        "ul_loss = F.mse_loss(ul_distill_pred, ul_perch_emb)",
    )
    script = script.replace(
        """self.distill_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                nn.Linear(backbone_dim, 1024),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(1024, cfg.perch_embed_dim),
            )""",
        """self.distill_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                nn.Linear(backbone_dim, cfg.perch_embed_dim),
            )""",
    )
    script = script.replace(
        "teacher_cfg = CFG()\n    teacher_cfg.model_name = cfg.teacher_model",
        "teacher_cfg = CFG(output_dir=cfg.output_dir)\n    teacher_cfg.model_name = cfg.teacher_model",
    )
    script = script.replace(
        "teacher_cfg.use_perch_distill = False  # teacher doesn't need distill head",
        "teacher_cfg.use_perch_distill = False  # teacher doesn't need distill head\n    teacher_cfg.pretrained = False",
    )
    script = script.replace(
        "cfg.pretrain_checkpoint = args.pretrain\n\n    cfg.cache_root = args.cache_root",
        "cfg.pretrain_checkpoint = args.pretrain\n    if cfg.pretrain_checkpoint:\n        cfg.pretrained = False\n\n    cfg.cache_root = args.cache_root",
    )

    replacements = {
        "\u2550": "=",
        "\u2500": "-",
        "\u2192": "->",
        "\u26a0\ufe0f": "WARNING:",
        "\u2705": "OK:",
        "\u2605": "*",
    }
    for old, new in replacements.items():
        script = script.replace(old, new)

    return script


def existing_path(path: Path, label: str) -> str:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    return str(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--unlabeled-bs", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "exp183_hgnetv2_b4_exp181_exp178convnext_student_3fold_local",
    )
    parser.add_argument(
        "--pretrain",
        type=Path,
        default=ROOT
        / "outputs"
        / "exp181_hgnetv2_b4_exp79_merged_pretrain"
        / "pretrain_hgnetv2_b4_ssld_stage2_ft_in1k_final.pth",
    )
    parser.add_argument(
        "--teacher-dir",
        type=Path,
        default=ROOT / "outputs" / "exp178_convnextv2_exp79_teacher_3fold_local",
    )
    parser.add_argument("--student-model", default=STUDENT_MODEL)
    parser.add_argument("--teacher-model", default=TEACHER_MODEL)
    parser.add_argument("--kd-weight", type=float, default=0.3)
    parser.add_argument("--exp-name", default="exp183")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generated = args.output_dir / "train_exp183_hgnetv2_b4_exp178convnext_student_local_generated.py"
    generated.write_text(build_script())

    cache_root = ROOT / "outputs" / "waveform" / "waveform_cache"
    cmd = [
        sys.executable,
        str(generated),
        "--folds",
        *[str(f) for f in args.folds],
        "--gpu",
        str(args.gpu),
        "--bs",
        str(args.bs),
        "--unlabeled_bs",
        str(args.unlabeled_bs),
        "--model",
        args.student_model,
        "--epochs",
        str(args.epochs),
        "--cache_root",
        existing_path(cache_root, "waveform cache"),
        "--perch_onnx",
        existing_path(ROOT / "outputs" / "perch-cache" / "perch_v2_no_dft.onnx", "Perch ONNX"),
        "--pretrain",
        existing_path(args.pretrain, "exp181 HGNetV2-B4 pretrain checkpoint"),
        "--teacher_dir",
        existing_path(args.teacher_dir, "exp178 ConvNeXtV2 teacher dir"),
        "--teacher_model",
        args.teacher_model,
        "--kd_weight",
        str(args.kd_weight),
        "--unlabeled_csv",
        existing_path(ROOT / "team" / "exp_eca_push" / "eca_dataset" / "all_soundscapes_perch.csv", "unlabeled CSV"),
        "--soundscape_csv",
        existing_path(ROOT / "input" / "train_soundscapes_labels.csv", "hard soundscape CSV"),
        "--unlabeled_audio_dir",
        str(ROOT / "input" / "train_soundscapes"),
        "--soundscape_audio_dir",
        str(ROOT / "input" / "train_soundscapes"),
        "--train_csv",
        existing_path(ROOT / "input" / "train.csv", "train CSV"),
        "--taxonomy_csv",
        existing_path(ROOT / "input" / "taxonomy.csv", "taxonomy CSV"),
        "--train_audio_dir",
        str(ROOT / "input" / "train_audio"),
        "--num_workers",
        str(args.num_workers),
        "--exp_name",
        args.exp_name,
        "--output_dir",
        str(args.output_dir),
    ]

    print("Generated:", generated)
    print("Command:")
    print(" ".join(cmd))
    if args.dry_run:
        return 0
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
