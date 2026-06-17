#!/usr/bin/env python3
"""Run exp179_pl: exp179 RegNetY-032 plus exp187 pseudo positives.

This keeps the exp179 student/teacher setup intact and adds a low-pressure,
positive-only pseudo-label side stream from the exp187 selected-window table.
Pseudo labels are not introduced through mixup.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from run_exp179_regnety032_exp178convnext_teacher_local import (
    ROOT,
    TEACHER_MODEL,
    build_script as build_exp179_script,
    existing_path,
)


def replace_required(script: str, old: str, new: str, label: str) -> str:
    if old not in script:
        raise RuntimeError(f"Could not find expected block for {label}")
    return script.replace(old, new, 1)


def splice_required(script: str, start_marker: str, end_marker: str, new_block: str, label: str) -> str:
    try:
        start = script.index(start_marker)
        end = script.index(end_marker, start)
    except ValueError as exc:
        raise RuntimeError(f"Could not splice expected block for {label}") from exc
    return script[:start] + new_block.rstrip() + "\n\n" + script[end:]


PSEUDO_DATASET_AND_LOADER = r'''
# ================================================================
#  EXP187 PSEUDO SOUNDSCAPE DATASET
# ================================================================

class PseudoSoundscapeDataset(Dataset):
    """Returns selected exp187 pseudo-positive windows with positive-only masks."""
    def __init__(self, df, cfg, audio_proc, h5_handle=None):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.audio_proc = audio_proc
        self.h5_handle = h5_handle
        self.num_classes = int(cfg.num_classes)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        seg_len = int(self.cfg.duration * self.cfg.sr)
        target = torch.zeros(self.num_classes, dtype=torch.float32)
        mask = torch.zeros(self.num_classes, dtype=torch.float32)

        try:
            class_indices = row["class_indices"]
            target_probs = row["target_probs"]
            for ci, prob in zip(class_indices, target_probs):
                ci = int(ci)
                if 0 <= ci < self.num_classes:
                    target[ci] = float(prob)
                    mask[ci] = 1.0

            filepath = row["filepath"]
            start_sample = int(float(row["start_sec"]) * self.cfg.sr)

            h5_key = None
            fname = str(row["filename"])
            key = f"train_soundscapes/{fname}".replace(".ogg", "").replace(".wav", "")
            if self.h5_handle and key in self.h5_handle:
                h5_key = key

            if self.h5_handle and h5_key:
                wav = self.h5_handle[h5_key][start_sample:start_sample + seg_len]
                segment = torch.from_numpy(wav).float().unsqueeze(0)
            else:
                audio = self.audio_proc.load_audio(filepath)
                segment = audio[:, start_sample:start_sample + seg_len]

            if segment.shape[-1] < seg_len:
                segment = F.pad(segment, (0, seg_len - segment.shape[-1]))

            if getattr(self.cfg, "pseudo_wave_aug", False):
                segment = self.audio_proc.augment_waveform(segment)

            mel = self.audio_proc.make_input(segment)

            if getattr(self.cfg, "pseudo_specaug", False):
                for _ in range(self.cfg.num_freq_masks):
                    mel = T.FrequencyMasking(self.cfg.spec_freq_mask)(mel)
                for _ in range(self.cfg.num_time_masks):
                    mel = T.TimeMasking(self.cfg.spec_time_mask)(mel)

        except Exception:
            h, w = self.cfg.target_shape
            mel = torch.zeros(self.cfg.in_channels, h, w, dtype=torch.float32)
            target.zero_()
            mask.zero_()

        return {"melspec": mel, "target": target, "target_mask": mask}


def _resolve_pseudo_selection_csv(cfg):
    explicit = str(getattr(cfg, "pseudo_selection_csv", "") or "").strip()
    if explicit:
        path = Path(explicit)
    else:
        root = Path(str(getattr(cfg, "pseudo_labels_dir", "") or ""))
        if not str(root):
            return None
        path = root / "soundscape_pseudo_selected_targets.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing exp187 selected-target table: {path}")
    return path


def load_pseudo_soundscape_data(cfg, label_map):
    sel_path = _resolve_pseudo_selection_csv(cfg)
    if sel_path is None:
        return None

    df = pd.read_csv(sel_path)
    required = {"filename", "window_idx", "start_sec", "end_sec", "class_idx", "species", "target_prob"}
    missing = required.difference(df.columns)
    if missing:
        raise RuntimeError(f"pseudo selected-target table missing columns: {sorted(missing)}")

    bad = []
    for row in df[["class_idx", "species"]].drop_duplicates().itertuples(index=False):
        ci = int(row.class_idx)
        species = str(row.species)
        mapped = label_map.get(species)
        if mapped is None or int(mapped) != ci:
            bad.append((species, ci, mapped))
    if bad:
        raise RuntimeError(f"pseudo species/class_idx mismatch against taxonomy label_map, examples={bad[:5]}")

    audio_dir = str(getattr(cfg, "pseudo_audio_dir", "") or "").strip()
    if not audio_dir:
        audio_dir = str(getattr(cfg, "unlabeled_audio_dir", "") or getattr(cfg, "soundscape_audio_dir", ""))

    rows = []
    total_targets = 0
    group_cols = ["filename", "window_idx", "start_sec", "end_sec"]
    for key, grp in df.groupby(group_cols, sort=False):
        filename, window_idx, start_sec, end_sec = key
        class_indices = []
        target_probs = []
        for ci, cgrp in grp.groupby("class_idx", sort=False):
            best = cgrp.sort_values("target_prob", ascending=False).iloc[0]
            class_indices.append(int(ci))
            target_probs.append(float(best["target_prob"]))
        if not class_indices:
            continue
        total_targets += len(class_indices)
        rows.append({
            "filename": str(filename),
            "window_idx": int(window_idx),
            "start_sec": float(start_sec),
            "end_sec": float(end_sec),
            "filepath": str(Path(audio_dir) / str(filename)),
            "class_indices": class_indices,
            "target_probs": target_probs,
            "selected_target_count": int(len(class_indices)),
        })

    out = pd.DataFrame(rows)
    print(
        f"  Exp187 pseudo: {len(out)} windows / {total_targets} targets "
        f"from {sel_path} audio_dir={audio_dir}"
    )
    if len(out) == 0:
        raise RuntimeError("exp187 pseudo selection produced zero windows")
    return out
'''


TRAIN_ONE_EPOCH_FUNC = r'''
def train_one_epoch(model, loader, optimizer, criterion, cfg, epoch,
                    perch_teacher=None, kd_teacher=None, unlabeled_loader=None,
                    pseudo_loader=None):
    model.train()
    losses, cls_losses, distill_losses, kd_losses, ul_losses, pseudo_losses = [], [], [], [], [], []
    pbar = tqdm(loader, desc=f"Train E{epoch+1}")

    # Create side iterators (cycle if shorter than main loader).
    ul_iter = iter(unlabeled_loader) if unlabeled_loader else None
    pseudo_iter = iter(pseudo_loader) if pseudo_loader else None

    pseudo_factor = 0.0
    if pseudo_iter is not None:
        start_epoch = int(getattr(cfg, "pseudo_start_epoch", 1))
        ramp_epochs = int(getattr(cfg, "pseudo_ramp_epochs", 0))
        if (epoch + 1) >= start_epoch:
            if ramp_epochs > 0:
                pseudo_factor = min(1.0, float((epoch + 1) - start_epoch + 1) / float(ramp_epochs))
            else:
                pseudo_factor = 1.0
    pseudo_share_eff = max(0.0, min(1.0, float(getattr(cfg, "pseudo_share", 0.0)) * pseudo_factor))
    pseudo_weight_eff = max(0.0, float(getattr(cfg, "pseudo_weight", 0.0)) * pseudo_factor)

    for step, batch in enumerate(pbar):
        mel = batch["melspec"].to(cfg.device)
        targets = batch["target"].to(cfg.device)

        # Forward: get feature maps
        feat = model(mel, return_feat_map=True)["feat_map"]

        # 1. Perch distillation on focal data
        d_loss = torch.tensor(0.0, device=cfg.device)
        if perch_teacher is not None and model.distill_head is not None:
            waveforms = batch["waveform"].numpy()
            with torch.no_grad():
                perch_emb = torch.tensor(perch_teacher(waveforms), device=cfg.device)
            distill_pred = model.distill_head(feat)
            d_loss = F.mse_loss(distill_pred, perch_emb)

        # 2. SED classification (stop-gradient from backbone)
        def sed_forward(feat_map_detached):
            x = model.gem_pool(feat_map_detached)
            x = model.pre_drop(x)
            x = x.permute(0, 2, 1)
            x = model.neck(x)
            x = x.permute(0, 2, 1)
            clip_logits, frame_logits = model.att_head(x)
            return clip_logits, frame_logits

        clip_logits, frame_logits = sed_forward(feat.detach())
        frame_max = frame_logits.max(dim=1)[0]
        clip_loss = criterion(clip_logits, targets)
        frame_loss = criterion(frame_max, targets)
        cls_loss = 0.5 * clip_loss + 0.5 * frame_loss

        # 3. KD from teacher (cosine similarity)
        kd_loss = torch.tensor(0.0, device=cfg.device)
        if kd_teacher is not None and cfg.kd_weight > 0:
            with torch.no_grad():
                t_out = kd_teacher(mel)
                t_clip = t_out["clipwise"]
            kd_loss = 1.0 - F.cosine_similarity(clip_logits, t_clip, dim=1).mean()

        # 4. Unlabeled soundscape Perch distillation
        ul_loss = torch.tensor(0.0, device=cfg.device)
        if ul_iter is not None and perch_teacher is not None and model.distill_head is not None:
            try:
                ul_batch = next(ul_iter)
            except StopIteration:
                ul_iter = iter(unlabeled_loader)
                ul_batch = next(ul_iter)

            ul_mel = ul_batch["melspec"].to(cfg.device)
            ul_wav = ul_batch["waveform"].numpy()

            ul_feat = model(ul_mel, return_feat_map=True)["feat_map"]
            ul_distill_pred = model.distill_head(ul_feat)
            with torch.no_grad():
                ul_perch_emb = torch.tensor(perch_teacher(ul_wav), device=cfg.device)
            ul_loss = F.mse_loss(ul_distill_pred, ul_perch_emb)

        # 5. Exp187 positive-only pseudo labels. No mixup, no pseudo negatives.
        pseudo_loss = torch.tensor(0.0, device=cfg.device)
        if pseudo_iter is not None and pseudo_share_eff > 0 and pseudo_weight_eff > 0:
            if random.random() < pseudo_share_eff:
                try:
                    pseudo_batch = next(pseudo_iter)
                except StopIteration:
                    pseudo_iter = iter(pseudo_loader)
                    pseudo_batch = next(pseudo_iter)

                pseudo_mel = pseudo_batch["melspec"].to(cfg.device)
                pseudo_targets = pseudo_batch["target"].to(cfg.device)
                pseudo_mask = pseudo_batch["target_mask"].to(cfg.device)
                pseudo_feat = model(pseudo_mel, return_feat_map=True)["feat_map"]
                pseudo_clip, pseudo_frame = sed_forward(pseudo_feat.detach())
                pseudo_frame_max = pseudo_frame.max(dim=1)[0]
                mask_sum = pseudo_mask.sum().clamp_min(1.0)
                p_clip_loss = (
                    F.binary_cross_entropy_with_logits(pseudo_clip, pseudo_targets, reduction="none")
                    * pseudo_mask
                ).sum() / mask_sum
                p_frame_loss = (
                    F.binary_cross_entropy_with_logits(pseudo_frame_max, pseudo_targets, reduction="none")
                    * pseudo_mask
                ).sum() / mask_sum
                pseudo_loss = 0.5 * p_clip_loss + 0.5 * p_frame_loss

        # Total loss
        loss = cls_loss + cfg.alpha_distill * (d_loss + ul_loss) + cfg.kd_weight * kd_loss + pseudo_weight_eff * pseudo_loss

        (loss / cfg.gradient_accumulation).backward()
        if (step + 1) % cfg.gradient_accumulation == 0:
            optimizer.step(); optimizer.zero_grad()

        losses.append(loss.item())
        cls_losses.append(cls_loss.item())
        if d_loss.item() > 0: distill_losses.append(d_loss.item())
        if kd_loss.item() > 0: kd_losses.append(kd_loss.item())
        if ul_loss.item() > 0: ul_losses.append(ul_loss.item())
        if pseudo_loss.item() > 0: pseudo_losses.append(pseudo_loss.item())

        pbar.set_postfix(
            loss=f"{np.mean(losses[-20:]):.4f}",
            cls=f"{np.mean(cls_losses[-20:]):.4f}",
            dist=f"{np.mean(distill_losses[-20:]):.4f}" if distill_losses else "0",
            kd=f"{np.mean(kd_losses[-20:]):.4f}" if kd_losses else "0",
            ul=f"{np.mean(ul_losses[-20:]):.4f}" if ul_losses else "0",
            pl=f"{np.mean(pseudo_losses[-20:]):.4f}" if pseudo_losses else "0",
            pl_share=f"{pseudo_share_eff:.3f}",
            pl_w=f"{pseudo_weight_eff:.3f}")

    return np.mean(losses)
'''


TRAIN_FOLD_FUNC = r'''
def train_fold(fold, train_idx, val_idx, train_df, cfg, label_map, audio_proc,
               soundscape_df, unlabeled_df, pseudo_df, h5_handle):
    print(f"\n{'='*60}\n  FOLD {fold}\n{'='*60}")

    fold_train = build_balanced_df(train_df.iloc[train_idx].reset_index(drop=True),
                                   cfg.upsample_thr, cfg.downsample_thr)
    fold_val = train_df.iloc[val_idx].reset_index(drop=True)

    if soundscape_df is not None:
        fold_train = pd.concat([fold_train, soundscape_df], ignore_index=True)
        print(f"  + {len(soundscape_df)} labeled soundscape segments")

    print(f"  Train: {len(fold_train)} | Val: {len(fold_val)}")

    train_ds = BirdCLEFDataset(fold_train, cfg, label_map, audio_proc, "train", h5_handle)
    val_ds = BirdCLEFDataset(fold_val, cfg, label_map, audio_proc, "val", h5_handle)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size * 2, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=True)

    # Unlabeled soundscape loader
    unlabeled_loader = None
    if unlabeled_df is not None and len(unlabeled_df) > 0:
        ul_ds = UnlabeledSoundscapeDataset(unlabeled_df, cfg, audio_proc, h5_handle)
        unlabeled_loader = DataLoader(ul_ds, batch_size=cfg.unlabeled_batch_size, shuffle=True,
                                      num_workers=cfg.num_workers, pin_memory=True, drop_last=True)
        print(f"  + {len(unlabeled_df)} unlabeled soundscapes for Perch distill")

    # Exp187 positive-only pseudo loader
    pseudo_loader = None
    if pseudo_df is not None and len(pseudo_df) > 0 and float(getattr(cfg, "pseudo_weight", 0.0)) > 0:
        pseudo_ds = PseudoSoundscapeDataset(pseudo_df, cfg, audio_proc, h5_handle)
        pseudo_loader = DataLoader(pseudo_ds, batch_size=cfg.pseudo_batch_size, shuffle=True,
                                   num_workers=cfg.num_workers, pin_memory=True, drop_last=True)
        print(
            f"  + {len(pseudo_df)} exp187 pseudo windows "
            f"targets={int(pseudo_df['selected_target_count'].sum())} "
            f"share={cfg.pseudo_share} weight={cfg.pseudo_weight} "
            f"start={cfg.pseudo_start_epoch} ramp={cfg.pseudo_ramp_epochs}"
        )

    model = BirdSEDModel(cfg).to(cfg.device)

    # Load pretrained backbone
    if cfg.pretrain_checkpoint and os.path.exists(cfg.pretrain_checkpoint):
        ckpt = torch.load(cfg.pretrain_checkpoint, map_location=cfg.device, weights_only=False)

        # Load backbone
        backbone_state = {k.replace("backbone.", ""): v
                          for k, v in ckpt["backbone_state_dict"].items()}
        model.backbone.load_state_dict(backbone_state, strict=False)

        # Load distill head if available
        if model.distill_head and "distill_head_state_dict" in ckpt:
            distill_state = {k.replace("distill_head.", ""): v
                             for k, v in ckpt["distill_head_state_dict"].items()}
            model.distill_head.load_state_dict(distill_state, strict=False)

        print(f"  OK: Pretrained backbone loaded: {cfg.pretrain_checkpoint}")

    # Perch teacher
    perch_teacher = None
    if cfg.use_perch_distill and os.path.exists(cfg.perch_onnx_path):
        perch_teacher = PerchTeacher(cfg.perch_onnx_path, cfg.device)
        print(f"  OK: Perch teacher loaded")

    # KD teacher
    kd_teacher = load_kd_teacher(cfg, fold, cfg.device)

    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = get_criterion(cfg)
    scheduler = WarmupCosineScheduler(optimizer, cfg.warmup_epochs, cfg.epochs, cfg.min_lr / cfg.lr)

    print(f"  Model: {cfg.model_name} -> SED (GeM + Attention) + Perch distill")
    print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Loss: {cfg.loss_type} | LR: {cfg.lr} | WD: {cfg.weight_decay}")
    print(f"  Perch distill: alpha={cfg.alpha_distill}")
    print(f"  KD: {cfg.teacher_model} weight={cfg.kd_weight}" if kd_teacher else "  KD: OFF")
    print(f"  Unlabeled distill: {'ON' if unlabeled_loader else 'OFF'}")
    print(f"  Exp187 pseudo: {'ON' if pseudo_loader else 'OFF'}")

    best_auc, best_epoch = 0.0, 0
    for epoch in range(cfg.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, cfg, epoch,
                                     perch_teacher, kd_teacher, unlabeled_loader, pseudo_loader)
        val_loss, val_auc = validate(model, val_loader, criterion, cfg)
        scheduler.step()

        print(f"  E{epoch+1}: train={train_loss:.4f} val={val_loss:.4f} AUC={val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc; best_epoch = epoch + 1
            print(f"  * Best: {best_auc:.4f}")
            torch.save({
                "model_state_dict": {
                    k: v for k, v in model.state_dict().items()
                    if not k.startswith("distill_head.")
                },
                "epoch": epoch, "val_auc": val_auc, "cfg": asdict(cfg),
            }, os.path.join(cfg.output_dir, f"{cfg.exp_name}_fold{fold}_best.pth"))

    print(f"\n  Fold {fold}: best {best_auc:.4f} @ epoch {best_epoch}")
    del model, optimizer, kd_teacher; torch.cuda.empty_cache(); gc.collect()
    return best_auc
'''


RUN_TRAINING_FUNC = r'''
def run_training(cfg):
    set_seed(cfg.seed_random)
    tax_df = pd.read_csv(cfg.taxonomy_csv)
    label_map = build_label_mapping(tax_df)
    cfg.num_classes = len(label_map)

    train_df = pd.read_csv(cfg.train_csv)
    train_df["filepath"] = cfg.train_audio_dir + "/" + train_df["filename"]
    train_df["source"] = "train"

    # Waveform source: public int16 .pt cache (drop-in for the 120 GB h5).
    if cfg.cache_root:
        h5_handle = WaveCache(cfg.cache_root)
        cached = h5_handle.key2path
        before = len(train_df)
        train_df = train_df[train_df["filename"].apply(
            lambda fn: ("train_audio/" + str(fn).rsplit(".", 1)[0]) in cached
        )].reset_index(drop=True)
        print(f"  Focal rows in cache: {len(train_df)} / {before}")
    else:
        h5_handle = h5py.File(cfg.h5_path, "r") if cfg.h5_path and os.path.exists(cfg.h5_path) else None

    soundscape_df = load_soundscape_data(cfg, label_map) if cfg.use_soundscapes else None
    unlabeled_df = load_unlabeled_soundscape_data(cfg)
    pseudo_df = load_pseudo_soundscape_data(cfg, label_map)
    audio_proc = AudioProcessor(cfg)

    skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)
    scores = []
    for fold, (ti, vi) in enumerate(skf.split(train_df, train_df["primary_label"])):
        if fold not in cfg.selected_folds: continue
        scores.append(train_fold(fold, ti, vi, train_df, cfg, label_map, audio_proc,
                                 soundscape_df, unlabeled_df, pseudo_df, h5_handle))
    if scores: print(f"\n  Mean AUC: {np.mean(scores):.4f}")
    if h5_handle is not None and hasattr(h5_handle, "close"): h5_handle.close()
'''


def build_script() -> str:
    script = build_exp179_script()

    script = replace_required(
        script,
        "    # Unlabeled distill batch size (per step)\n    unlabeled_batch_size: int = 16\n\n    gradient_accumulation: int = 1",
        """    # Unlabeled distill batch size (per step)
    unlabeled_batch_size: int = 16

    # Exp187 positive-only pseudo-label side stream
    pseudo_labels_dir: str = ""
    pseudo_selection_csv: str = ""
    pseudo_audio_dir: str = ""
    pseudo_batch_size: int = 16
    pseudo_share: float = 0.05
    pseudo_weight: float = 0.05
    pseudo_start_epoch: int = 6
    pseudo_ramp_epochs: int = 5
    pseudo_wave_aug: bool = False
    pseudo_specaug: bool = False

    gradient_accumulation: int = 1""",
        "pseudo CFG fields",
    )

    script = script.replace("\u2713", "OK")
    script = script.replace("\u26a0\ufe0f", "WARNING:")

    script = replace_required(
        script,
        "\n\nclass GeMFreqPool(nn.Module):",
        "\n" + PSEUDO_DATASET_AND_LOADER.rstrip() + "\n\nclass GeMFreqPool(nn.Module):",
        "pseudo dataset insertion",
    )

    script = splice_required(
        script,
        "def train_one_epoch(model, loader, optimizer, criterion, cfg, epoch,\n                    perch_teacher=None, kd_teacher=None, unlabeled_loader=None):",
        "\n\n@torch.no_grad()\ndef validate",
        TRAIN_ONE_EPOCH_FUNC,
        "train_one_epoch",
    )

    script = splice_required(
        script,
        "def train_fold(fold, train_idx, val_idx, train_df, cfg, label_map, audio_proc,\n               soundscape_df, unlabeled_df, h5_handle):",
        "\n\n# ================================================================\n#  MAIN",
        TRAIN_FOLD_FUNC,
        "train_fold",
    )

    script = splice_required(
        script,
        "def run_training(cfg):",
        "\n\nif __name__ == \"__main__\":",
        RUN_TRAINING_FUNC,
        "run_training",
    )

    script = replace_required(
        script,
        '    parser.add_argument("--unlabeled_bs", type=int, default=16)\n    parser.add_argument("--pretrain", type=str, default="") #3.930 without  new ##with new .931',
        '''    parser.add_argument("--unlabeled_bs", type=int, default=16)
    parser.add_argument("--pseudo_labels_dir", type=str, default="")
    parser.add_argument("--pseudo_selection_csv", type=str, default="")
    parser.add_argument("--pseudo_audio_dir", type=str, default="")
    parser.add_argument("--pseudo_bs", type=int, default=16)
    parser.add_argument("--pseudo_share", type=float, default=0.05)
    parser.add_argument("--pseudo_weight", type=float, default=0.05)
    parser.add_argument("--pseudo_start_epoch", type=int, default=6)
    parser.add_argument("--pseudo_ramp_epochs", type=int, default=5)
    parser.add_argument("--pseudo_wave_aug", action="store_true")
    parser.add_argument("--pseudo_specaug", action="store_true")
    parser.add_argument("--pretrain", type=str, default="") #3.930 without  new ##with new .931''',
        "pseudo CLI args",
    )

    script = replace_required(
        script,
        "    cfg.unlabeled_batch_size = args.unlabeled_bs\n    if args.no_perch:",
        """    cfg.unlabeled_batch_size = args.unlabeled_bs
    cfg.pseudo_labels_dir = args.pseudo_labels_dir
    cfg.pseudo_selection_csv = args.pseudo_selection_csv
    cfg.pseudo_audio_dir = args.pseudo_audio_dir
    cfg.pseudo_batch_size = args.pseudo_bs
    cfg.pseudo_share = args.pseudo_share
    cfg.pseudo_weight = args.pseudo_weight
    cfg.pseudo_start_epoch = args.pseudo_start_epoch
    cfg.pseudo_ramp_epochs = args.pseudo_ramp_epochs
    cfg.pseudo_wave_aug = bool(args.pseudo_wave_aug)
    cfg.pseudo_specaug = bool(args.pseudo_specaug)
    if args.no_perch:""",
        "pseudo cfg assignment",
    )

    script = replace_required(
        script,
        '    print(f"Unlabeled: {cfg.unlabeled_csv}" if cfg.unlabeled_csv else "Unlabeled: OFF")\n    print(f"Folds: {cfg.selected_folds} | Device: {cfg.device}\\n")',
        '''    print(f"Unlabeled: {cfg.unlabeled_csv}" if cfg.unlabeled_csv else "Unlabeled: OFF")
    print(
        f"Exp187 pseudo: {cfg.pseudo_labels_dir} "
        f"share={cfg.pseudo_share} weight={cfg.pseudo_weight} "
        f"start={cfg.pseudo_start_epoch} ramp={cfg.pseudo_ramp_epochs}"
        if cfg.pseudo_labels_dir or cfg.pseudo_selection_csv else "Exp187 pseudo: OFF"
    )
    print(f"Folds: {cfg.selected_folds} | Device: {cfg.device}\\n")''',
        "pseudo startup print",
    )

    return script


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--bs", type=int, default=16)
    parser.add_argument("--unlabeled-bs", type=int, default=16)
    parser.add_argument("--pseudo-bs", type=int, default=16)
    parser.add_argument("--pseudo-share", type=float, default=0.05)
    parser.add_argument("--pseudo-weight", type=float, default=0.05)
    parser.add_argument("--pseudo-start-epoch", type=int, default=6)
    parser.add_argument("--pseudo-ramp-epochs", type=int, default=5)
    parser.add_argument("--pseudo-wave-aug", action="store_true")
    parser.add_argument("--pseudo-specaug", action="store_true")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--model", default="regnety_032")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "exp179_pl_regnety032_exp187_pseudo_3fold_local")
    parser.add_argument("--log-exp-name", default="exp179_pl")
    parser.add_argument(
        "--pretrain",
        type=Path,
        default=ROOT
        / "outputs"
        / "exp176_regnety032_exp79_merged_pretrain"
        / "pretrain_regnety_032_final.pth",
    )
    parser.add_argument(
        "--teacher-dir",
        type=Path,
        default=ROOT / "outputs" / "exp178_convnextv2_exp79_teacher_3fold_local",
    )
    parser.add_argument("--teacher-model", default=TEACHER_MODEL)
    parser.add_argument("--kd-weight", type=float, default=0.3)
    parser.add_argument(
        "--pseudo-labels-dir",
        type=Path,
        default=ROOT / "outputs" / "exp187_hgb6_exp105_pseudo_labels",
    )
    parser.add_argument("--pseudo-selection-csv", type=Path, default=None)
    parser.add_argument("--pseudo-audio-dir", type=Path, default=ROOT / "input" / "train_soundscapes")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generated = args.output_dir / "train_exp179_pl_regnety032_exp187_pseudo_local_generated.py"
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
        "--pseudo_bs",
        str(args.pseudo_bs),
        "--pseudo_share",
        str(args.pseudo_share),
        "--pseudo_weight",
        str(args.pseudo_weight),
        "--pseudo_start_epoch",
        str(args.pseudo_start_epoch),
        "--pseudo_ramp_epochs",
        str(args.pseudo_ramp_epochs),
        "--pseudo_labels_dir",
        existing_path(args.pseudo_labels_dir, "exp187 pseudo labels dir"),
        "--pseudo_audio_dir",
        existing_path(args.pseudo_audio_dir, "pseudo audio dir"),
        "--model",
        args.model,
        "--epochs",
        str(args.epochs),
        "--cache_root",
        existing_path(cache_root, "waveform cache"),
        "--perch_onnx",
        existing_path(ROOT / "outputs" / "perch-cache" / "perch_v2_no_dft.onnx", "Perch ONNX"),
        "--pretrain",
        existing_path(args.pretrain, "exp176 RegNet pretrain checkpoint"),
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
        args.log_exp_name,
        "--output_dir",
        str(args.output_dir),
    ]
    if args.pseudo_selection_csv is not None:
        cmd.extend(["--pseudo_selection_csv", existing_path(args.pseudo_selection_csv, "pseudo selection CSV")])
    if args.pseudo_wave_aug:
        cmd.append("--pseudo_wave_aug")
    if args.pseudo_specaug:
        cmd.append("--pseudo_specaug")

    print("Generated:", generated)
    print("Command:")
    print(" ".join(cmd))
    if args.dry_run:
        return 0
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
