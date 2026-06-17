#!/usr/bin/env python3
"""Run exp185 HGNetV2-B4 with a weighted exp79-style KD teacher ensemble.

This is exp183 with only the KD teacher contract changed:
0.6 * SEResNeXt26t exp79 extra2 + 0.4 * exp178 ConvNeXtV2-Tiny.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from run_exp183_hgnetv2_b4_exp178convnext_student_local import (
    ROOT,
    STUDENT_MODEL,
    build_script as build_exp183_script,
    existing_path,
)


SERESNEXT_MODEL = "seresnext26t_32x4d"
CONVNEXT_MODEL = "convnextv2_tiny.fcmae_ft_in22k_in1k"


ENSEMBLE_LOADER = r'''def _find_teacher_checkpoint(teacher_dir, fold, exp_name):
    for pattern in [
        f"{teacher_dir}/{exp_name}_fold{fold}_best.pth",
        f"{teacher_dir}/v25_sed_fold{fold}_best.pth",
        f"{teacher_dir}/v25_eca_teacher_fold{fold}_best.pth",
    ]:
        if os.path.exists(pattern):
            return pattern
    for fname in sorted(os.listdir(teacher_dir)):
        if f"fold{fold}" in fname and fname.endswith(".pth"):
            return os.path.join(teacher_dir, fname)
    return None


def _split_teacher_arg(value, fallback=""):
    values = [x.strip() for x in str(value or "").split(";") if x.strip()]
    if values:
        return values
    return [fallback] if fallback else []


def _load_single_kd_teacher(cfg, fold, teacher_dir, teacher_model, device):
    ckpt_path = _find_teacher_checkpoint(teacher_dir, fold, cfg.exp_name)
    if ckpt_path is None:
        print(f"  WARNING: No teacher checkpoint for fold {fold} under {teacher_dir}")
        return None

    teacher_cfg = CFG(output_dir=cfg.output_dir)
    teacher_cfg.model_name = teacher_model
    teacher_cfg.num_classes = cfg.num_classes
    teacher_cfg.use_perch_distill = False
    teacher_cfg.pretrained = False

    teacher = BirdSEDModel(teacher_cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    missing, unexpected = teacher.load_state_dict(state, strict=False)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    print(
        f"  OK: KD teacher loaded: {teacher_model} from {ckpt_path} "
        f"| missing={len(missing)} unexpected={len(unexpected)}"
    )
    return teacher


class WeightedKDEnsemble(nn.Module):
    def __init__(self, models, weights, names):
        super().__init__()
        self.models = nn.ModuleList(models)
        weights = torch.tensor(weights, dtype=torch.float32)
        weights = weights / weights.sum().clamp_min(1e-8)
        self.register_buffer("weights", weights)
        self.names = list(names)

    def forward(self, mel):
        clip_acc = None
        for i, model in enumerate(self.models):
            out = model(mel)
            clip = out["clipwise"].float()
            w = self.weights[i].to(clip.device)
            clip_acc = clip * w if clip_acc is None else clip_acc + clip * w
        return {"clipwise": clip_acc}


def load_kd_teacher(cfg, fold, device):
    """Load one KD teacher or a weighted logit ensemble for KD."""
    teacher_dirs = _split_teacher_arg(getattr(cfg, "teacher_dirs", ""), cfg.teacher_dir)
    if not teacher_dirs:
        return None

    teacher_models = _split_teacher_arg(getattr(cfg, "teacher_models", ""), cfg.teacher_model)
    if len(teacher_models) == 1 and len(teacher_dirs) > 1:
        teacher_models = teacher_models * len(teacher_dirs)
    if len(teacher_models) != len(teacher_dirs):
        raise ValueError(f"teacher_dirs/teacher_models length mismatch: {teacher_dirs} vs {teacher_models}")

    raw_weights = _split_teacher_arg(getattr(cfg, "teacher_weights", ""), "")
    if raw_weights:
        weights = [float(x) for x in raw_weights]
    else:
        weights = [1.0] * len(teacher_dirs)
    if len(weights) != len(teacher_dirs):
        raise ValueError(f"teacher_dirs/teacher_weights length mismatch: {teacher_dirs} vs {weights}")

    models, names, kept_weights = [], [], []
    for teacher_dir, teacher_model, weight in zip(teacher_dirs, teacher_models, weights):
        model = _load_single_kd_teacher(cfg, fold, teacher_dir, teacher_model, device)
        if model is not None:
            models.append(model)
            names.append(teacher_model)
            kept_weights.append(weight)

    if not models:
        return None
    if len(models) == 1:
        print(f"  KD ensemble collapsed to one teacher: {names[0]}")
        return models[0]

    ensemble = WeightedKDEnsemble(models, kept_weights, names).to(device)
    ensemble.eval()
    norm = (np.asarray(kept_weights, dtype=np.float64) / np.sum(kept_weights)).tolist()
    print(f"  OK: KD teacher ensemble loaded: {list(zip(names, norm))}")
    return ensemble
'''


def build_script() -> str:
    script = build_exp183_script()
    script = script.replace(
        'teacher_model: str = "eca_nfnet_l0"\n    kd_weight: float = 0.3',
        'teacher_model: str = "eca_nfnet_l0"\n'
        '    teacher_dirs: str = ""\n'
        '    teacher_models: str = ""\n'
        '    teacher_weights: str = ""\n'
        '    kd_weight: float = 0.3',
    )

    start = script.index("def load_kd_teacher")
    marker = "# ================================================================\n#  LOSSES"
    end = script.index(marker, start)
    script = script[:start] + ENSEMBLE_LOADER + "\n\n" + script[end:]

    script = script.replace(
        'parser.add_argument("--teacher_model", type=str, default="eca_nfnet_l0")\n'
        '    parser.add_argument("--kd_weight", type=float, default=0.3)',
        'parser.add_argument("--teacher_model", type=str, default="eca_nfnet_l0")\n'
        '    parser.add_argument("--teacher_dirs", type=str, default="")\n'
        '    parser.add_argument("--teacher_models", type=str, default="")\n'
        '    parser.add_argument("--teacher_weights", type=str, default="")\n'
        '    parser.add_argument("--kd_weight", type=float, default=0.3)',
    )
    script = script.replace(
        "cfg.teacher_model = args.teacher_model\n    cfg.kd_weight = args.kd_weight",
        "cfg.teacher_model = args.teacher_model\n"
        "    cfg.teacher_dirs = args.teacher_dirs\n"
        "    cfg.teacher_models = args.teacher_models\n"
        "    cfg.teacher_weights = args.teacher_weights\n"
        "    cfg.kd_weight = args.kd_weight",
    )
    return script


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
        default=ROOT / "outputs" / "exp185_hgnetv2_b4_exp181_extra2_exp178_student_3fold_local",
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
        "--seresnext-teacher-dir",
        type=Path,
        default=ROOT / "outputs" / "seresnext26t_exp79_extra2_3fold_local",
    )
    parser.add_argument(
        "--convnext-teacher-dir",
        type=Path,
        default=ROOT / "outputs" / "exp178_convnextv2_exp79_teacher_3fold_local",
    )
    parser.add_argument("--student-model", default=STUDENT_MODEL)
    parser.add_argument("--kd-weight", type=float, default=0.3)
    parser.add_argument("--seresnext-weight", type=float, default=0.6)
    parser.add_argument("--convnext-weight", type=float, default=0.4)
    parser.add_argument("--exp-name", default="exp185")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generated = args.output_dir / "train_exp185_hgnetv2_b4_extra2_exp178_student_local_generated.py"
    generated.write_text(build_script())

    cache_root = ROOT / "outputs" / "waveform" / "waveform_cache"
    teacher_dirs = ";".join(
        [
            existing_path(args.seresnext_teacher_dir, "SEResNeXt exp79 extra2 teacher dir"),
            existing_path(args.convnext_teacher_dir, "exp178 ConvNeXtV2 teacher dir"),
        ]
    )
    teacher_models = ";".join([SERESNEXT_MODEL, CONVNEXT_MODEL])
    teacher_weights = f"{args.seresnext_weight};{args.convnext_weight}"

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
        existing_path(args.seresnext_teacher_dir, "SEResNeXt exp79 extra2 teacher dir"),
        "--teacher_model",
        SERESNEXT_MODEL,
        "--teacher_dirs",
        teacher_dirs,
        "--teacher_models",
        teacher_models,
        "--teacher_weights",
        teacher_weights,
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
    print("Teacher blend:", f"{args.seresnext_weight}*{SERESNEXT_MODEL} + {args.convnext_weight}*{CONVNEXT_MODEL}")
    print("Command:")
    print(" ".join(cmd))
    if args.dry_run:
        return 0
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
