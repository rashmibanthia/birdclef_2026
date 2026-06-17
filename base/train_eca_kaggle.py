#!/usr/bin/env python
"""
BirdCLEF 2026 — V25 SED + Perch Distillation + KD + Unlabeled Soundscape Distill
==================================================================================
Based on V25 (notebook guy's recipe, 0.913 LB).
Additions:
  1. KD from eca_nfnet teacher (cosine loss, proven +0.003)
  2. Unlabeled soundscape Perch distillation (127K windows, no labels needed)

Usage:
  # From a data root prepared by:
  #   bash reproduce.sh download --sed
  export BIRDCLEF_ROOT=/path/to/birdclef-data-root

  python solutions/base/train_eca_kaggle.py \
    --folds 0 1 2 --gpu 0 --bs 16 \
    --cache_root "$BIRDCLEF_ROOT/outputs/waveform/waveform_cache" \
    --train_csv "$BIRDCLEF_ROOT/input/train.csv" \
    --taxonomy_csv "$BIRDCLEF_ROOT/input/taxonomy.csv" \
    --train_audio_dir "$BIRDCLEF_ROOT/input/train_audio" \
    --soundscape_csv "$BIRDCLEF_ROOT/team/exp_eca_push/eca_dataset/all_soundscapes_perch.csv" \
    --soundscape_audio_dir "$BIRDCLEF_ROOT/input/train_soundscapes" \
    --unlabeled_csv "$BIRDCLEF_ROOT/team/exp_eca_push/eca_dataset/all_soundscapes_perch.csv" \
    --unlabeled_audio_dir "$BIRDCLEF_ROOT/input/train_soundscapes" \
    --teacher_dir "$BIRDCLEF_ROOT/outputs/v25_eca_teacher" \
    --teacher_model eca_nfnet_l0 \
    --kd_weight 0.3 \
    --perch_onnx "$BIRDCLEF_ROOT/outputs/perch-cache/perch_v2_no_dft.onnx" \
    --output_dir "$BIRDCLEF_ROOT/outputs/v25_kd_unlabeled"
"""

import os
import gc
import sys
import math
import random
import functools
import warnings
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Tuple, Dict, Optional

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import Dataset, DataLoader

import torchaudio
import torchaudio.transforms as T
import timm
import h5py
import onnxruntime as ort

warnings.filterwarnings("ignore")


DEFAULT_ROOT = Path(os.environ.get("BIRDCLEF_ROOT") or Path.cwd()).resolve()
DEFAULT_INPUT = DEFAULT_ROOT / "input"
DEFAULT_OUTPUTS = DEFAULT_ROOT / "outputs"
DEFAULT_ECA_DATA = DEFAULT_ROOT / "team" / "exp_eca_push" / "eca_dataset"
DEFAULT_PERCH_ONNX = DEFAULT_OUTPUTS / "perch-cache" / "perch_v2_no_dft.onnx"


# ════════════════════════════════════════════════════════════════
#  CONFIG
# ════════════════════════════════════════════════════════════════

@dataclass
class CFG:
    exp_name: str = "v25_kd_unlabeled"
    seed: int = 42
    seed_random: int = 2026
    debug: bool = False

    data_dir: str = str(DEFAULT_INPUT)
    train_csv: str = str(DEFAULT_INPUT / "train.csv")
    taxonomy_csv: str = str(DEFAULT_INPUT / "taxonomy.csv")
    train_audio_dir: str = str(DEFAULT_INPUT / "train_audio")
    h5_path: str = ""
    cache_root: str = ""
    output_dir: str = str(DEFAULT_OUTPUTS / "v25_kd_unlabeled")

    use_soundscapes: bool = True
    soundscape_csv: str = str(DEFAULT_ECA_DATA / "all_soundscapes_perch.csv")
    soundscape_audio_dir: str = str(DEFAULT_INPUT / "train_soundscapes")

    # Unlabeled soundscapes for Perch distillation only
    unlabeled_csv: str = ""
    unlabeled_audio_dir: str = str(DEFAULT_INPUT / "train_soundscapes")
    # In CFG dataclass, add:
    pretrain_checkpoint: str = ""

    sr: int = 32000
    duration: float = 5.0
    max_audio_len: float = 60.0

    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 256
    fmin: int = 20
    fmax: int = 16000
    top_db: int = 80
    target_shape: Tuple[int, int] = (256, 313)

    model_name: str = "tf_efficientnet_b0.ns_jft_in1k"
    pretrained: bool = True
    in_channels: int = 1
    num_classes: int = 0

    n_folds: int = 3
    selected_folds: List[int] = field(default_factory=lambda: [0, 1, 2])
    epochs: int = 25 #25
    batch_size: int = 16
    num_workers: int = 4
    device: str = "cuda:0"

    lr: float = 5e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 2
    min_lr: float = 1e-6

    mixup_prob: float = 0.5
    mixup_alpha: float = 0.4
    summix_prob: float = 0.5
    spec_time_mask: int = 10
    spec_freq_mask: int = 10
    num_time_masks: int = 2
    num_freq_masks: int = 1

    upsample_thr: int = 20
    downsample_thr: int = 500

    loss_type: str = "bce"
    focal_gamma: float = 2.0
    label_smoothing: float = 0.0
    secondary_label_weight: float = 1.0

    # Perch distillation
    perch_onnx_path: str = str(DEFAULT_PERCH_ONNX)
    use_perch_distill: bool = True
    perch_embed_dim: int = 1536
    alpha_distill: float = 1.0

    # KD from teacher
    teacher_dir: str = ""
    teacher_model: str = "eca_nfnet_l0"
    kd_weight: float = 0.3

    # Unlabeled distill batch size (per step)
    unlabeled_batch_size: int = 16

    gradient_accumulation: int = 1

    def __post_init__(self):
        if self.debug:
            self.epochs = 3; self.selected_folds = [0]; self.batch_size = 8
        os.makedirs(self.output_dir, exist_ok=True)


# ════════════════════════════════════════════════════════════════
#  UTILITIES
# ════════════════════════════════════════════════════════════════

def set_seed(seed):
    random.seed(seed); os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False; torch.backends.cudnn.benchmark = True

def build_label_mapping(tax_df):
    return {lbl: idx for idx, lbl in enumerate(tax_df["primary_label"].tolist())}

def build_balanced_df(df, up_thr, down_thr, seed=42):
    parts = []
    for _, grp in df.groupby("primary_label"):
        n = len(grp)
        if n < up_thr: parts.append(pd.concat([grp] * math.ceil(up_thr / n)).iloc[:up_thr])
        elif n > down_thr: parts.append(grp.sample(n=down_thr, random_state=seed))
        else: parts.append(grp)
    result = pd.concat(parts, ignore_index=True)
    print(f"  Balanced: {len(df)} → {len(result)}")
    return result


# ════════════════════════════════════════════════════════════════
#  PERCH TEACHER
# ════════════════════════════════════════════════════════════════

class PerchTeacher:
    def __init__(self, onnx_path, device_str="cuda"):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "cuda" in device_str else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name

    def __call__(self, waveforms_np):
        return self.session.run(None, {self.input_name: waveforms_np})[0]


# ════════════════════════════════════════════════════════════════
#  WAVEFORM CACHE  — public tuckerarrants int16 .pt cache
#  Drop-in for the h5py handle: cache[key] returns an object that
#  supports [:] and [start:end] and yields float32 numpy in [-1, 1].
#  Keys match the original scheme: train_audio/<stem>, train_soundscapes/<stem>
# ════════════════════════════════════════════════════════════════

@functools.lru_cache(maxsize=256)
def _load_int16_pt(path):
    wave = torch.load(path, map_location="cpu", weights_only=True)
    if wave.ndim > 1:
        wave = wave.reshape(-1)
    return wave.contiguous()


class _WaveView:
    """Converts only the requested slice from int16 -> float32 [-1, 1]."""
    __slots__ = ("t",)

    def __init__(self, t):
        self.t = t

    def __len__(self):
        return int(self.t.numel())

    def __getitem__(self, sl):
        seg = self.t[sl]
        seg = seg.float() / 32767.0 if seg.dtype == torch.int16 else seg.float()
        return seg.numpy()


class WaveCache:
    """Maps original h5 keys to the public cache's numbered .pt files."""

    def __init__(self, cache_root):
        self.root = Path(cache_root)
        amap = pd.read_csv(self.root / "audio_cache_meta.csv")
        smap = pd.read_csv(self.root / "soundscape_file_meta.csv")
        self.key2path = {}
        for fn, cf in zip(amap["filename"].astype(str), amap["cache_file"].astype(str)):
            self.key2path["train_audio/" + fn.rsplit(".", 1)[0]] = str(self.root / cf)
        for fn, cf in zip(smap["filename"].astype(str), smap["cache_file"].astype(str)):
            self.key2path["train_soundscapes/" + fn.rsplit(".", 1)[0]] = str(self.root / cf)
        print(f"  WaveCache: {len(self.key2path)} keys from {self.root}")

    def __bool__(self):
        return True

    def __contains__(self, key):
        return key in self.key2path

    def __getitem__(self, key):
        path = self.key2path.get(key)
        if path is None:
            raise KeyError(key)
        return _WaveView(_load_int16_pt(path))


# ════════════════════════════════════════════════════════════════
#  AUDIO PROCESSOR
# ════════════════════════════════════════════════════════════════

class AudioProcessor:
    def __init__(self, cfg):
        self.cfg = cfg
        self.mel_transform = T.MelSpectrogram(
            sample_rate=cfg.sr, n_fft=cfg.n_fft, hop_length=cfg.hop_length,
            n_mels=cfg.n_mels, f_min=cfg.fmin, f_max=cfg.fmax, power=2.0,
        )
        self.db_transform = T.AmplitudeToDB(top_db=cfg.top_db)

    def load_audio(self, filepath, h5_handle=None, h5_key=None):
        if h5_handle is not None and h5_key is not None:
            try:
                wav = h5_handle[h5_key][:]
                return torch.from_numpy(wav).float().unsqueeze(0)
            except KeyError:
                pass
        audio, sr = torchaudio.load(filepath)
        if sr != self.cfg.sr:
            audio = torchaudio.functional.resample(audio, sr, self.cfg.sr)
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        return audio[:, :int(self.cfg.max_audio_len * self.cfg.sr)]

    def augment_waveform(self, audio):
        if random.random() < 0.5:
            audio = audio * (10 ** (random.uniform(-6, 6) / 20))
        if random.random() < 0.5:
            signal_power = (audio ** 2).mean()
            if signal_power > 1e-10:
                snr_db = random.uniform(10, 30)
                noise_power = signal_power / (10 ** (snr_db / 10))
                audio = audio + torch.randn_like(audio) * torch.sqrt(noise_power)
        return audio

    def make_input(self, audio_segment):
        mel = self.mel_transform(audio_segment)
        mel_db = self.db_transform(mel).squeeze(0)
        mel_t = mel_db.unsqueeze(0)
        mean = mel_t.mean()
        std = mel_t.std()
        if std > 1e-6:
            mel_t = (mel_t - mean) / (std + 1e-6)
        else:
            mel_t = torch.zeros_like(mel_t)
        return mel_t


# ════════════════════════════════════════════════════════════════
#  DATASET — Main training dataset (focal + labeled soundscapes)
# ════════════════════════════════════════════════════════════════

class BirdCLEFDataset(Dataset):
    def __init__(self, df, cfg, label_map, audio_proc, mode="train", h5_handle=None):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.label_map = label_map
        self.num_classes = len(label_map)
        self.audio_proc = audio_proc
        self.mode = mode
        self.apply_aug = mode == "train"
        self.h5_handle = h5_handle
        self._h5_keys = [self._get_h5_key(self.df.iloc[i]["filepath"]) for i in range(len(self.df))]

    def __len__(self):
        return len(self.df)

    def _get_h5_key(self, filepath):
        for prefix in ["train_audio/", "train_soundscapes/"]:
            idx = filepath.find(prefix)
            if idx >= 0:
                return filepath[idx:].replace(".ogg", "").replace(".wav", "")
        return None

    def _build_target(self, row):
        target = np.zeros(self.num_classes, dtype=np.float32)
        multi = row.get("multi_labels", None)
        if multi is not None and isinstance(multi, str) and ";" in str(multi):
            for lbl in str(multi).split(";"):
                lbl = lbl.strip()
                if lbl in self.label_map:
                    target[self.label_map[lbl]] = 1.0
            return torch.tensor(target, dtype=torch.float32)
        primary = str(row["primary_label"])
        if primary in self.label_map:
            target[self.label_map[primary]] = 1.0
        sec = row.get("secondary_labels", "[]")
        if isinstance(sec, str):
            sec = sec.strip("[] '\"")
            sec = [s.strip().strip("'\"") for s in sec.split(",") if s.strip()] if sec else []
        for lbl in (sec if isinstance(sec, list) else []):
            if lbl in self.label_map and lbl != "":
                target[self.label_map[lbl]] = self.cfg.secondary_label_weight
        return torch.tensor(target, dtype=torch.float32)

    def _load_random_focal_chunk(self):
        seg_len = int(self.cfg.duration * self.cfg.sr)
        for _ in range(3):
            j = random.randint(0, len(self.df) - 1)
            j_row = self.df.iloc[j]
            if j_row.get("source", "") in ("soundscape", "perch_window"):
                continue
            try:
                j_key = self._h5_keys[j]
                j_audio = self.audio_proc.load_audio(j_row["filepath"], self.h5_handle, j_key)
                j_total = j_audio.shape[-1]
                if j_total < seg_len:
                    j_audio = F.pad(j_audio, (0, seg_len - j_total))
                    j_total = seg_len
                j_start = random.randint(0, j_total - seg_len)
                j_seg = j_audio[:, j_start:j_start + seg_len]
                j_target = self._build_target(j_row)
                return j_seg, j_target
            except:
                continue
        return None, None

    def _load_random_soundscape_chunk(self):
        seg_len = int(self.cfg.duration * self.cfg.sr)
        for _ in range(3):
            pi = random.randint(0, len(self.df) - 1)
            pr = self.df.iloc[pi]
            pk = self._h5_keys[pi]
            if pr.get("source", "") not in ("soundscape", "perch_window"):
                continue
            try:
                ps = int(pr.get("start_sec", 0) * self.cfg.sr)
                if self.h5_handle and pk:
                    pw = self.h5_handle[pk][ps:ps + seg_len]
                    pseg = torch.from_numpy(pw).float().unsqueeze(0)
                else:
                    pa = self.audio_proc.load_audio(pr["filepath"])
                    pseg = pa[:, ps:ps + seg_len]
                if pseg.shape[-1] < seg_len:
                    pseg = F.pad(pseg, (0, seg_len - pseg.shape[-1]))
                p_target = self._build_target(pr)
                return pseg, p_target, pi
            except:
                continue
        return None, None, None

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        filepath = row["filepath"]
        is_soundscape = row.get("source", "") in ("soundscape", "perch_window")
        h5_key = self._h5_keys[idx]
        seg_len = int(self.cfg.duration * self.cfg.sr)

        try:
            if is_soundscape:
                start_sec = row.get("start_sec", 0)
                start_sample = int(start_sec * self.cfg.sr)
                if self.h5_handle and h5_key:
                    try:
                        wav = self.h5_handle[h5_key][start_sample:start_sample + seg_len]
                        segment = torch.from_numpy(wav).float().unsqueeze(0)
                    except:
                        audio = self.audio_proc.load_audio(filepath)
                        segment = audio[:, start_sample:start_sample + seg_len]
                else:
                    audio = self.audio_proc.load_audio(filepath)
                    segment = audio[:, start_sample:start_sample + seg_len]
                if segment.shape[-1] < seg_len:
                    segment = F.pad(segment, (0, seg_len - segment.shape[-1]))
                wav_raw = segment.squeeze(0).numpy()
                if self.apply_aug:
                    segment = self.audio_proc.augment_waveform(segment)
                mel = self.audio_proc.make_input(segment)
                if self.apply_aug:
                    for _ in range(self.cfg.num_freq_masks):
                        mel = T.FrequencyMasking(self.cfg.spec_freq_mask)(mel)
                    for _ in range(self.cfg.num_time_masks):
                        mel = T.TimeMasking(self.cfg.spec_time_mask)(mel)
                target = self._build_target(row)
                return {"melspec": mel, "target": target, "waveform": wav_raw}

            else:
                audio = self.audio_proc.load_audio(filepath, self.h5_handle, h5_key)

                if self.mode == "val":
                    segment = audio[:, :seg_len]
                    if segment.shape[-1] < seg_len:
                        segment = F.pad(segment, (0, seg_len - segment.shape[-1]))
                    wav_raw = segment.squeeze(0).numpy()
                    mel = self.audio_proc.make_input(segment)
                    target = self._build_target(row)
                    return {"melspec": mel, "target": target, "waveform": wav_raw}

                # Training: first 5s
                segment = audio[:, :seg_len]
                if segment.shape[-1] < seg_len:
                    segment = F.pad(segment, (0, seg_len - segment.shape[-1]))
                wav_raw = segment.squeeze(0).numpy().copy()

                # Focal-Focal MixUp
                mixup_target = None
                if random.random() < self.cfg.mixup_prob:
                    mix_seg, mix_tgt = self._load_random_focal_chunk()
                    if mix_seg is not None:
                        lam = np.random.beta(self.cfg.mixup_alpha, self.cfg.mixup_alpha)
                        segment = (lam * segment + (1 - lam) * mix_seg).float()
                        mixup_target = mix_tgt

                # Focal-Soundscape SumMix
                summix_target = None
                if random.random() < self.cfg.summix_prob:
                    sc_seg, sc_tgt, _ = self._load_random_soundscape_chunk()
                    if sc_seg is not None:
                        lam_sc = np.random.beta(self.cfg.mixup_alpha, self.cfg.mixup_alpha)
                        segment = (lam_sc * segment + (1 - lam_sc) * sc_seg).float()
                        summix_target = sc_tgt

                segment = self.audio_proc.augment_waveform(segment)
                mel = self.audio_proc.make_input(segment)

                for _ in range(self.cfg.num_freq_masks):
                    mel = T.FrequencyMasking(self.cfg.spec_freq_mask)(mel)
                for _ in range(self.cfg.num_time_masks):
                    mel = T.TimeMasking(self.cfg.spec_time_mask)(mel)

        except Exception:
            h, w = self.cfg.target_shape
            mel = torch.zeros(self.cfg.in_channels, h, w, dtype=torch.float32)
            target = torch.zeros(self.num_classes, dtype=torch.float32)
            return {"melspec": mel, "target": target,
                    "waveform": np.zeros(seg_len, dtype=np.float32)}

        target = self._build_target(row)
        if mixup_target is not None:
            target = torch.max(target, mixup_target)
        if summix_target is not None:
            target = torch.max(target, summix_target)

        return {"melspec": mel, "target": target, "waveform": wav_raw}


# ════════════════════════════════════════════════════════════════
#  UNLABELED SOUNDSCAPE DATASET — for Perch distillation only
# ════════════════════════════════════════════════════════════════

class UnlabeledSoundscapeDataset(Dataset):
    """Returns mel + waveform only. No labels needed — Perch distillation only."""
    def __init__(self, df, cfg, audio_proc, h5_handle=None):
        self.df = df.reset_index(drop=True)
        self.cfg = cfg
        self.audio_proc = audio_proc
        self.h5_handle = h5_handle

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        seg_len = int(self.cfg.duration * self.cfg.sr)

        try:
            filepath = row["filepath"]
            start_sample = int(row["start_sec"] * self.cfg.sr)

            # Try H5 first
            h5_key = None
            for prefix in ["train_soundscapes/"]:
                fname = row["filename"]
                key = f"{prefix}{fname}".replace(".ogg", "").replace(".wav", "")
                if self.h5_handle and key in self.h5_handle:
                    h5_key = key
                    break

            if self.h5_handle and h5_key:
                wav = self.h5_handle[h5_key][start_sample:start_sample + seg_len]
                segment = torch.from_numpy(wav).float().unsqueeze(0)
            else:
                audio = self.audio_proc.load_audio(filepath)
                segment = audio[:, start_sample:start_sample + seg_len]

            if segment.shape[-1] < seg_len:
                segment = F.pad(segment, (0, seg_len - segment.shape[-1]))

            wav_raw = segment.squeeze(0).numpy()
            mel = self.audio_proc.make_input(segment)

        except Exception:
            h, w = self.cfg.target_shape
            mel = torch.zeros(self.cfg.in_channels, h, w, dtype=torch.float32)
            wav_raw = np.zeros(seg_len, dtype=np.float32)

        return {"melspec": mel, "waveform": wav_raw}


# ════════════════════════════════════════════════════════════════
#  MODEL — SED + Perch Distillation
# ════════════════════════════════════════════════════════════════

class GeMFreqPool(nn.Module):
    def __init__(self, p_init=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p_init))
        self.eps = eps
    def forward(self, x):
        p = self.p.clamp(min=1.0)
        return x.clamp(min=self.eps).pow(p).mean(dim=2).pow(1.0 / p)


class AttentionBlock(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.att = nn.Conv1d(in_features, out_features, kernel_size=1, bias=True)
        self.cla = nn.Conv1d(in_features, out_features, kernel_size=1, bias=True)
        nn.init.xavier_uniform_(self.att.weight)
        nn.init.constant_(self.att.bias, 0)
        nn.init.xavier_uniform_(self.cla.weight)
        nn.init.constant_(self.cla.bias, 0)
    def forward(self, x):
        norm_att = torch.softmax(torch.tanh(self.att(x)), dim=-1)
        cla = self.cla(x)
        clip_logits = torch.sum(norm_att * cla, dim=-1)
        frame_logits = cla.transpose(1, 2)
        return clip_logits, frame_logits


class BirdSEDModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.backbone = timm.create_model(
            cfg.model_name, pretrained=cfg.pretrained, in_chans=cfg.in_channels,
            drop_rate=0.0, drop_path_rate=0.1, num_classes=0, global_pool="",
        )
        with torch.no_grad():
            dummy = torch.randn(1, cfg.in_channels, *cfg.target_shape)
            out = self.backbone(dummy)
            backbone_dim = out.shape[1]
        self.backbone_dim = backbone_dim

        if hasattr(cfg, 'use_perch_distill') and cfg.use_perch_distill:
            self.distill_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                nn.Linear(backbone_dim, 1024),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(1024, cfg.perch_embed_dim),
            )
        else:
            self.distill_head = None

        self.gem_pool = GeMFreqPool(p_init=3.0)
        self.pre_drop = nn.Dropout(0.25)
        self.neck = nn.Sequential(
            nn.Linear(backbone_dim, 512), nn.ReLU(inplace=True), nn.Dropout(0.5),
        )
        self.att_head = AttentionBlock(512, cfg.num_classes)

    def forward(self, x, return_feat_map=False):
        feat_map = self.backbone(x)
        if return_feat_map:
            return {"feat_map": feat_map}
        x = self.gem_pool(feat_map)
        x = self.pre_drop(x)
        x = x.permute(0, 2, 1)
        x = self.neck(x)
        x = x.permute(0, 2, 1)
        clip_logits, frame_logits = self.att_head(x)
        return {"clipwise": clip_logits, "framewise": frame_logits}


# ════════════════════════════════════════════════════════════════
#  KD TEACHER LOADER
# ════════════════════════════════════════════════════════════════

def load_kd_teacher(cfg, fold, device):
    """Load a trained teacher model for KD."""
    if not cfg.teacher_dir:
        return None

    # Find checkpoint
    ckpt_path = None
    for pattern in [
        f"{cfg.teacher_dir}/{cfg.exp_name}_fold{fold}_best.pth",
        f"{cfg.teacher_dir}/v25_sed_fold{fold}_best.pth",
        f"{cfg.teacher_dir}/v25_eca_teacher_fold{fold}_best.pth",
    ]:
        if os.path.exists(pattern):
            ckpt_path = pattern
            break

    # Also try generic patterns
    if ckpt_path is None:
        for f in os.listdir(cfg.teacher_dir):
            if f"fold{fold}" in f and f.endswith(".pth"):
                ckpt_path = os.path.join(cfg.teacher_dir, f)
                break

    if ckpt_path is None:
        print(f"  ⚠️ No teacher checkpoint for fold {fold}")
        return None

    # Create teacher model
    teacher_cfg = CFG()
    teacher_cfg.model_name = cfg.teacher_model
    teacher_cfg.num_classes = cfg.num_classes
    teacher_cfg.use_perch_distill = False  # teacher doesn't need distill head

    teacher = BirdSEDModel(teacher_cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device,weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    teacher.load_state_dict(state, strict=False)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    print(f"  ✅ KD teacher loaded: {cfg.teacher_model} from {ckpt_path}")
    return teacher


# ════════════════════════════════════════════════════════════════
#  LOSSES
# ════════════════════════════════════════════════════════════════

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma
    def forward(self, inputs, targets):
        bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
        return ((1 - torch.exp(-bce)) ** self.gamma * bce).mean()

def get_criterion(cfg):
    if cfg.loss_type == "focal": return FocalLoss(cfg.focal_gamma)
    elif cfg.loss_type == "bce": return nn.BCEWithLogitsLoss()
    else: raise ValueError(f"Unknown loss: {cfg.loss_type}")

def compute_auc(targets, logits):
    probs = 1 / (1 + np.exp(-logits))
    binary = (targets > 0).astype(int)
    scored = np.where((binary.sum(0) > 0) & (binary.sum(0) < len(binary)))[0]
    return roc_auc_score(binary[:, scored], probs[:, scored], average="macro") if len(scored) > 0 else 0.0


class WarmupCosineScheduler(lr_scheduler.LambdaLR):
    def __init__(self, optimizer, we, te, mr=0.0):
        self.we, self.te, self.mr = we, te, mr
        super().__init__(optimizer, self.lr_lambda)
    def lr_lambda(self, epoch):
        if epoch < self.we: return (epoch + 1) / self.we
        p = (epoch - self.we) / max(1, self.te - self.we)
        return self.mr + 0.5 * (1 - self.mr) * (1 + math.cos(math.pi * p))


# ════════════════════════════════════════════════════════════════
#  SOUNDSCAPE LOADING
# ════════════════════════════════════════════════════════════════

def load_soundscape_data(cfg, label_map):
    df = pd.read_csv(cfg.soundscape_csv).drop_duplicates().reset_index(drop=True)
    def time_to_sec(t):
        parts = str(t).split(":"); return int(parts[0])*3600 + int(parts[1])*60 + int(parts[2])
    df["start_sec"] = df["start"].apply(time_to_sec)
    df["filepath"] = cfg.soundscape_audio_dir + "/" + df["filename"]
    df["source"] = "soundscape"; df["secondary_labels"] = "[]"
    df["multi_labels"] = df["primary_label"]
    df["primary_label"] = df["multi_labels"].apply(lambda x: str(x).split(";")[0])
    valid = set(label_map.keys())
    df["n_valid"] = df["multi_labels"].apply(lambda x: sum(1 for l in str(x).split(";") if l.strip() in valid))
    df = df[df["n_valid"] > 0].reset_index(drop=True)
    print(f"  Soundscape: {len(df)} labeled segments")
    return df


def load_unlabeled_soundscape_data(cfg):
    """Load unlabeled soundscapes for Perch-only distillation."""
    if not cfg.unlabeled_csv or not os.path.exists(cfg.unlabeled_csv):
        return None
    df = pd.read_csv(cfg.unlabeled_csv)
    def time_to_sec(t):
        parts = str(t).split(":"); return int(parts[0])*3600 + int(parts[1])*60 + int(parts[2])
    df["start_sec"] = df["start"].apply(time_to_sec)
    df["filepath"] = cfg.unlabeled_audio_dir + "/" + df["filename"]
    print(f"  Unlabeled soundscapes: {len(df)} windows for Perch distillation")
    return df


# ════════════════════════════════════════════════════════════════
#  TRAINING LOOP — with KD + unlabeled Perch distillation
# ════════════════════════════════════════════════════════════════

def train_one_epoch(model, loader, optimizer, criterion, cfg, epoch,
                    perch_teacher=None, kd_teacher=None, unlabeled_loader=None):
    model.train()
    losses, cls_losses, distill_losses, kd_losses, ul_losses = [], [], [], [], []
    pbar = tqdm(loader, desc=f"Train E{epoch+1}")

    # Create unlabeled iterator (cycles if shorter than main loader)
    ul_iter = iter(unlabeled_loader) if unlabeled_loader else None

    for step, batch in enumerate(pbar):
        mel = batch["melspec"].to(cfg.device)
        targets = batch["target"].to(cfg.device)

        # ── Forward: get feature maps ──
        feat = model(mel, return_feat_map=True)["feat_map"]

        # ── 1. Perch distillation on focal data ──
        d_loss = torch.tensor(0.0, device=cfg.device)
        if perch_teacher is not None and model.distill_head is not None:
            waveforms = batch["waveform"].numpy()
            with torch.no_grad():
                perch_emb = torch.tensor(perch_teacher(waveforms), device=cfg.device)
            distill_pred = model.distill_head(feat)
            d_loss = 1.0 - F.cosine_similarity(distill_pred, perch_emb, dim=1).mean()

        # ── 2. SED classification (stop-gradient from backbone) ──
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

        # ── 3. KD from teacher (cosine similarity) ──
        kd_loss = torch.tensor(0.0, device=cfg.device)
        if kd_teacher is not None and cfg.kd_weight > 0:
            with torch.no_grad():
                t_out = kd_teacher(mel)
                t_clip = t_out["clipwise"]
            kd_loss = 1.0 - F.cosine_similarity(clip_logits, t_clip, dim=1).mean()

        # ── 4. Unlabeled soundscape Perch distillation ──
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
            ul_loss = 1.0 - F.cosine_similarity(ul_distill_pred, ul_perch_emb, dim=1).mean()

        # ── Total loss ──
        loss = cls_loss + cfg.alpha_distill * (d_loss + ul_loss) + cfg.kd_weight * kd_loss

        (loss / cfg.gradient_accumulation).backward()
        if (step + 1) % cfg.gradient_accumulation == 0:
            optimizer.step(); optimizer.zero_grad()

        losses.append(loss.item())
        cls_losses.append(cls_loss.item())
        if d_loss.item() > 0: distill_losses.append(d_loss.item())
        if kd_loss.item() > 0: kd_losses.append(kd_loss.item())
        if ul_loss.item() > 0: ul_losses.append(ul_loss.item())

        pbar.set_postfix(
            loss=f"{np.mean(losses[-20:]):.4f}",
            cls=f"{np.mean(cls_losses[-20:]):.4f}",
            dist=f"{np.mean(distill_losses[-20:]):.4f}" if distill_losses else "0",
            kd=f"{np.mean(kd_losses[-20:]):.4f}" if kd_losses else "0",
            ul=f"{np.mean(ul_losses[-20:]):.4f}" if ul_losses else "0")

    return np.mean(losses)


@torch.no_grad()
def validate(model, loader, criterion, cfg):
    model.eval()
    losses, all_targets, all_logits = [], [], []
    for batch in tqdm(loader, desc="Val"):
        inputs = batch["melspec"].to(cfg.device)
        targets = batch["target"].to(cfg.device)
        outputs = model(inputs)
        clip_logits = outputs["clipwise"]
        frame_logits = outputs["framewise"].max(dim=1)[0]
        loss = 0.5 * criterion(clip_logits, targets) + 0.5 * criterion(frame_logits, targets)
        losses.append(loss.item())
        all_logits.append(clip_logits.cpu().numpy())
        all_targets.append(targets.cpu().numpy())
    all_logits = np.concatenate(all_logits)
    all_targets = np.concatenate(all_targets)
    return np.mean(losses), compute_auc(all_targets, all_logits)


# ════════════════════════════════════════════════════════════════
#  TRAIN FOLD
# ════════════════════════════════════════════════════════════════

def train_fold(fold, train_idx, val_idx, train_df, cfg, label_map, audio_proc,
               soundscape_df, unlabeled_df, h5_handle):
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
        
        print(f"  ✅ Pretrained backbone loaded: {cfg.pretrain_checkpoint}")

    # Perch teacher
    perch_teacher = None
    if cfg.use_perch_distill and os.path.exists(cfg.perch_onnx_path):
        perch_teacher = PerchTeacher(cfg.perch_onnx_path, cfg.device)
        print(f"  ✅ Perch teacher loaded")

    # KD teacher
    kd_teacher = load_kd_teacher(cfg, fold, cfg.device)

    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = get_criterion(cfg)
    scheduler = WarmupCosineScheduler(optimizer, cfg.warmup_epochs, cfg.epochs, cfg.min_lr / cfg.lr)

    print(f"  Model: {cfg.model_name} → SED (GeM + Attention) + Perch distill")
    print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Loss: {cfg.loss_type} | LR: {cfg.lr} | WD: {cfg.weight_decay}")
    print(f"  Perch distill: alpha={cfg.alpha_distill}")
    print(f"  KD: {cfg.teacher_model} weight={cfg.kd_weight}" if kd_teacher else "  KD: OFF")
    print(f"  Unlabeled distill: {'ON' if unlabeled_loader else 'OFF'}")

    best_auc, best_epoch = 0.0, 0
    for epoch in range(cfg.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, cfg, epoch,
                                     perch_teacher, kd_teacher, unlabeled_loader)
        val_loss, val_auc = validate(model, val_loader, criterion, cfg)
        scheduler.step()

        print(f"  E{epoch+1}: train={train_loss:.4f} val={val_loss:.4f} AUC={val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc; best_epoch = epoch + 1
            print(f"  ★ Best: {best_auc:.4f}")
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


# ════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════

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
    audio_proc = AudioProcessor(cfg)

    skf = StratifiedKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)
    scores = []
    for fold, (ti, vi) in enumerate(skf.split(train_df, train_df["primary_label"])):
        if fold not in cfg.selected_folds: continue
        scores.append(train_fold(fold, ti, vi, train_df, cfg, label_map, audio_proc,
                                 soundscape_df, unlabeled_df, h5_handle))
    if scores: print(f"\n  Mean AUC: {np.mean(scores):.4f}")
    if h5_handle is not None and hasattr(h5_handle, "close"): h5_handle.close()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--bs", type=int, default=None)
    parser.add_argument("--exp_name", type=str, default="v25_kd_unlabeled")
    parser.add_argument("--h5", type=str, default="")
    parser.add_argument("--output_dir", type=str, default=str(DEFAULT_OUTPUTS / "v25_kd_unlabeled"))
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--perch_onnx", type=str, default=str(DEFAULT_PERCH_ONNX))
    parser.add_argument("--no_perch", action="store_true")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--loss_type", type=str, default="bce")
    parser.add_argument("--lr", type=float, default=None)
    # KD args
    parser.add_argument("--teacher_dir", type=str, default="")
    parser.add_argument("--teacher_model", type=str, default="eca_nfnet_l0")
    parser.add_argument("--kd_weight", type=float, default=0.3)
    # Unlabeled soundscape args
    parser.add_argument("--unlabeled_csv", type=str, default="")
    parser.add_argument("--unlabeled_audio_dir", type=str, default="")
    parser.add_argument("--unlabeled_bs", type=int, default=16)
    parser.add_argument("--pretrain", type=str, default="") #3.930 without  new ##with new .931
    parser.add_argument("--cache_root", type=str, default="")
    parser.add_argument("--train_csv", type=str, default="")
    parser.add_argument("--taxonomy_csv", type=str, default="")
    parser.add_argument("--train_audio_dir", type=str, default="")
    parser.add_argument("--soundscape_csv", type=str, default="")
    parser.add_argument("--soundscape_audio_dir", type=str, default="")
    parser.add_argument("--num_workers", type=int, default=None)
    args = parser.parse_args()

    cfg = CFG(
        exp_name=args.exp_name, output_dir=args.output_dir,
        selected_folds=args.folds, device=f"cuda:{args.gpu}",
        h5_path=args.h5, seed=args.seed,
    )
    if args.model: cfg.model_name = args.model
    if args.epochs: cfg.epochs = args.epochs
    if args.bs: cfg.batch_size = args.bs
    if args.lr: cfg.lr = args.lr
    cfg.perch_onnx_path = args.perch_onnx
    cfg.alpha_distill = args.alpha
    cfg.loss_type = args.loss_type
    cfg.teacher_dir = args.teacher_dir
    cfg.teacher_model = args.teacher_model
    cfg.kd_weight = args.kd_weight
    cfg.unlabeled_csv = args.unlabeled_csv
    if args.unlabeled_audio_dir:
        cfg.unlabeled_audio_dir = args.unlabeled_audio_dir
    cfg.unlabeled_batch_size = args.unlabeled_bs
    if args.no_perch:
        cfg.use_perch_distill = False
    cfg.pretrain_checkpoint = args.pretrain

    cfg.cache_root = args.cache_root
    if args.train_csv: cfg.train_csv = args.train_csv
    if args.taxonomy_csv: cfg.taxonomy_csv = args.taxonomy_csv
    if args.train_audio_dir: cfg.train_audio_dir = args.train_audio_dir
    if args.soundscape_csv: cfg.soundscape_csv = args.soundscape_csv
    if args.soundscape_audio_dir: cfg.soundscape_audio_dir = args.soundscape_audio_dir
    if args.num_workers is not None: cfg.num_workers = args.num_workers

    if torch.cuda.is_available():
        _cc = torch.cuda.get_device_capability(args.gpu)
        print(f"GPU: {torch.cuda.get_device_name(args.gpu)} (sm_{_cc[0]}{_cc[1]})")
        if _cc == (6, 0):
            sys.exit("FATAL: drew Tesla P100 (sm_60); torch 2.10+cu128 has no sm_60 "
                     "kernels and will segfault. Restart the session to draw T4x2.")
    else:
        print("WARNING: no CUDA device visible")

    print(f"V25 SED + KD + Unlabeled Perch Distillation")
    print(f"Model: {cfg.model_name} → SED (GeM + Attention)")
    print(f"Loss: {cfg.loss_type} | LR: {cfg.lr} | WD: {cfg.weight_decay}")
    print(f"Perch: {'ON' if cfg.use_perch_distill else 'OFF'} (alpha={cfg.alpha_distill})")
    print(f"KD: {cfg.teacher_model} (weight={cfg.kd_weight})" if cfg.teacher_dir else "KD: OFF")
    print(f"Unlabeled: {cfg.unlabeled_csv}" if cfg.unlabeled_csv else "Unlabeled: OFF")
    print(f"Folds: {cfg.selected_folds} | Device: {cfg.device}\n")
    run_training(cfg)
