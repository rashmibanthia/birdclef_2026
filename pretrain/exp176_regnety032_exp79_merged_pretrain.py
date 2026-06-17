#!/usr/bin/env python
"""
BirdCLEF 2026 - exp176 RegNetY-032 Exp79-Style Merged Perch Pretrain
=========================================================================
Pretrains a RegNetY-032 backbone on BirdCLEF 2021-2025 data plus source-safe
BirdCLEF 2025 extra data, EXCLUDING 2026 species.
Matches the exp79/V25 5s SED frontend: raw mel (256x313), 1ch, z-score, SED head.
The source-label SED path is stop-gradiented from the backbone; the backbone learns via Perch MSE.

Pretrain teaches: "what do bird calls sound like in general?"
Fine-tune teaches: "which of our 234 species is this?"

2nd place BirdCLEF 2025: pretrain gave +0.044 from only 7.5K recordings!
We have 100K+ recordings from past years -> even bigger potential gain.

Usage (run from your data root; the shells in pretrain/ wrap this):
  bcenv/bin/python solutions/pretrain/exp176_regnety032_exp79_merged_pretrain.py \
    --data_2026 input \
    --data_2021 input/birdclef-2021 \
    --data_2022 input/birdclef-2022 \
    --data_2023 input/birdclef-2023 \
    --data_2024 input/birdclef-2024 \
    --data_2025 input/birdclef-2025 \
    --extra_data input/birdclef-extradata \
    --perch_onnx outputs/perch-cache/perch_v2_no_dft.onnx \
    --output_dir outputs/exp176_regnety032_exp79_merged_pretrain \
    --epochs 10 --bs 48 --gpu 0
"""

import os
import gc
import json
import math
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim import lr_scheduler
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import torchaudio
import torchaudio.transforms as T
import timm

warnings.filterwarnings("ignore")

# Try importing onnxruntime for Perch
try:
    import onnxruntime as ort
    HAS_ORT = True
except ImportError:
    HAS_ORT = False
    print("  WARNING: onnxruntime not found - Perch distillation disabled")


# ================================================================
#  STEP 1: COLLECT PAST YEAR DATA, EXCLUDE 2026 SPECIES
# ================================================================

def _resolve_input_dir(path, slug=None):
    """Resolve Kaggle competition/dataset mount paths across old/new layouts."""
    candidates = []
    if path:
        candidates.append(Path(path))
    if slug:
        candidates.extend([
            Path("/kaggle/input/competitions") / slug,
            Path("/kaggle/input") / slug,
        ])
    for p in candidates:
        if p.exists():
            return str(p)
    root = Path("/kaggle/input")
    if slug and root.exists():
        hits = [p for p in root.rglob(slug) if p.is_dir()]
        if hits:
            return str(sorted(hits)[0])
    return str(candidates[0]) if candidates else ""


def _find_perch_onnx(path):
    if path and str(path).lower() not in {"auto", ""}:
        return str(path)
    root = Path("/kaggle/input")
    candidates = []
    if root.exists():
        candidates.extend(root.rglob("perch_v2_no_dft.onnx"))
        candidates.extend(root.rglob("perch_v2.onnx"))
    if not candidates:
        return ""
    # Prefer no-DFT Perch when both are attached.
    candidates = sorted(candidates, key=lambda p: ("no_dft" not in p.name, str(p)))
    return str(candidates[0])


def _resolve_audio_path(audio_dir, primary_label, filename):
    """Handle both flat and label-subdir BirdCLEF audio layouts.

    BirdCLEF 2021 commonly stores files as train_short_audio/<label>/<basename>,
    while some metadata already includes a label prefix in filename. Try all
    observed layouts before marking a row missing.
    """
    audio_dir = Path(audio_dir)
    filename = str(filename)
    primary_label = str(primary_label)
    candidates = [
        audio_dir / filename,
        audio_dir / primary_label / filename,
        audio_dir / primary_label / Path(filename).name,
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return str(candidates[0])


def _cap_per_group(df, group_col, max_per_group, random_state=42):
    """Pandas-version-stable replacement for groupby.apply sampling."""
    if max_per_group <= 0 or df.empty:
        return df.reset_index(drop=True).copy()
    parts = []
    for _, group in df.groupby(group_col, sort=False):
        if len(group) > max_per_group:
            group = group.sample(n=max_per_group, random_state=random_state)
        parts.append(group)
    if not parts:
        return df.iloc[0:0].reset_index(drop=True).copy()
    return pd.concat(parts, ignore_index=True, sort=False).reset_index(drop=True)


def collect_past_data(data_2026_dir, data_dirs):
    """
    Collect all past year recordings, EXCLUDING species in BirdCLEF 2026.
    No data leakage - pretrain never sees competition species.
    """
    data_2026_dir = _resolve_input_dir(data_2026_dir, "birdclef-2026")

    # Get 2026 species list
    tax_path = os.path.join(data_2026_dir, "taxonomy.csv")
    if os.path.exists(tax_path):
        tax_2026 = pd.read_csv(tax_path)
        species_2026 = set(tax_2026["primary_label"].astype(str).tolist())
    else:
        # Fallback: read from train.csv
        train_2026 = pd.read_csv(os.path.join(data_2026_dir, "train.csv"))
        species_2026 = set(train_2026["primary_label"].astype(str).unique())

    print(f"BirdCLEF 2026 species to EXCLUDE: {len(species_2026)}")

    all_dfs = []
    all_species = set()

    for year, data_dir in sorted(data_dirs.items()):
        data_dir = _resolve_input_dir(data_dir, f"birdclef-{year}")
        if not data_dir or not os.path.exists(data_dir):
            print(f"  {year}: path not found, skipping")
            continue

        # Find CSV
        csv_path = None
        for name in ["train.csv", "train_metadata.csv"]:
            p = os.path.join(data_dir, name)
            if os.path.exists(p):
                csv_path = p
                break
        if csv_path is None:
            print(f"  {year}: no CSV found, skipping")
            continue

        # Find audio directory
        audio_dir = None
        for name in ["train_audio", "train_short_audio"]:
            p = os.path.join(data_dir, name)
            if os.path.exists(p):
                audio_dir = p
                break
        if audio_dir is None:
            print(f"  {year}: no audio dir found, skipping")
            continue

        df = pd.read_csv(csv_path)
        df["primary_label"] = df["primary_label"].astype(str)

        if "filename" not in df.columns:
            print(f"  {year}: no 'filename' column, skipping")
            continue

        year_species = set(df["primary_label"].unique())
        overlap = year_species & species_2026
        non_overlap = year_species - species_2026

        # EXCLUDE 2026 species before path resolution.
        df_filtered = df[~df["primary_label"].isin(species_2026)].copy()
        df_filtered["source_year"] = str(year)

        # Robust path resolution. This fixes BirdCLEF 2021 train_short_audio
        # label-subdirectory layouts that the original notebook missed.
        df_filtered["filepath"] = [
            _resolve_audio_path(audio_dir, row.primary_label, row.filename)
            for row in df_filtered[["primary_label", "filename"]].itertuples(index=False)
        ]
        n_found = int(pd.Series(df_filtered["filepath"]).map(os.path.exists).sum())

        # Ensure secondary_labels column exists
        if "secondary_labels" not in df_filtered.columns:
            df_filtered["secondary_labels"] = "[]"

        print(
            f"  {year}: {len(df)} total -> {len(df_filtered)} after excluding {len(overlap)} overlap species | "
            f"{len(non_overlap)} unique species kept | files resolved {n_found}/{len(df_filtered)}"
        )

        all_dfs.append(df_filtered)
        all_species.update(non_overlap)

    if not all_dfs:
        print("No past year data found!")
        return None, set()

    combined = pd.concat(all_dfs, ignore_index=True)

    # Check file existence
    print(f"\nChecking file existence...")
    combined["exists"] = combined["filepath"].apply(lambda p: os.path.exists(p))
    before = len(combined)
    combined = combined[combined["exists"]].reset_index(drop=True)
    print(f"  Files found: {len(combined)}/{before}")

    # Cap per species to avoid extreme imbalance
    max_per_species = 300
    capped = _cap_per_group(combined, "primary_label", max_per_species, random_state=42)
    capped["source_bucket"] = "base_prior_year"
    capped["source_slug"] = "birdclef-prior-year"

    species_in_data = set(capped["primary_label"].unique())

    print(f"\n{'='*60}")
    print(f"PRETRAIN DATA SUMMARY")
    print(f"{'='*60}")
    print(f"  Total recordings: {len(capped)}")
    print(f"  Total species: {len(species_in_data)}")
    print(f"  2026 species excluded: {len(species_2026)}")
    print(f"  Overlap removed: {len(species_2026 & set(combined['primary_label'].unique()))} (should be 0)")

    # Per-year breakdown
    for y, g in capped.groupby("source_year"):
        print(f"  {y}: {len(g):6d} recordings, {g['primary_label'].nunique()} species")

    # Species distribution
    spc = capped["primary_label"].value_counts()
    print(f"\n  Recordings per species: mean={spc.mean():.0f}, median={spc.median():.0f}, min={spc.min()}, max={spc.max()}")

    return capped, species_in_data



def _norm_text(value):
    return " ".join(str(value or "").strip().lower().split())


def _parse_duration_sec(value):
    text = str(value or "").strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    try:
        if ":" not in text:
            return float(text)
        total = 0.0
        for part in text.split(":"):
            total = total * 60.0 + float(part)
        return total
    except Exception:
        return None


def _clean_label(value):
    text = str(value or "").strip().lower()
    chars = [ch if ch.isalnum() else "_" for ch in text]
    return "_".join("".join(chars).split("_")).strip("_")


def _find_extra_data_dir(path="auto"):
    candidates = []
    if path and str(path).lower() not in {"", "auto"}:
        candidates.append(Path(path))
    candidates.extend([
        Path("/kaggle/input/birdclef2025-1st-place-extra-data"),
        Path("/kaggle/input/datasets/nikitababich/birdclef2025-1st-place-extra-data"),
    ])
    for p in candidates:
        if (p / "birdclef2025_extra_target_data" / "birdclef2025_extra_data.csv").exists():
            return p
    root = Path("/kaggle/input")
    hits = sorted(root.rglob("birdclef2025_extra_data.csv")) if root.exists() else []
    if hits:
        return hits[0].parents[1]
    raise FileNotFoundError("birdclef2025 extra-data root not found")


def _load_2026_maps(data_2026_dir):
    tax = pd.read_csv(Path(data_2026_dir) / "taxonomy.csv")
    labels = {str(v): str(v) for v in tax["primary_label"].astype(str)}
    scientific = {
        _norm_text(r.scientific_name): str(r.primary_label)
        for r in tax[["primary_label", "scientific_name"]].itertuples(index=False)
        if _norm_text(r.scientific_name)
    }
    common = {
        _norm_text(r.common_name): str(r.primary_label)
        for r in tax[["primary_label", "common_name"]].itertuples(index=False)
        if _norm_text(r.common_name)
    }
    return {"primary_label": labels, "scientific_name": scientific, "common_name": common}


def _classify_extra_overlap(row, maps):
    source_label = str(row.get("primary_label", ""))
    sci = _norm_text(f"{row.get('gen', '')} {row.get('sp', '')}")
    common = _norm_text(row.get("en", ""))
    reasons, labels = [], []
    if source_label in maps["primary_label"]:
        reasons.append("primary_label")
        labels.append(maps["primary_label"][source_label])
    if sci in maps["scientific_name"]:
        reasons.append("scientific_name")
        labels.append(maps["scientific_name"][sci])
    if common in maps["common_name"]:
        reasons.append("common_name")
        labels.append(maps["common_name"][common])
    return bool(labels), ";".join(sorted(set(labels))), "+".join(reasons)


def _load_extra_csv(path, audio_root, source_slug, class_prefix, maps, max_duration_sec, max_per_class):
    df = pd.read_csv(path).reset_index(drop=True)
    df["duration_sec_meta"] = df["length"].map(_parse_duration_sec) if "length" in df.columns else None
    if max_duration_sec > 0:
        df = df[df["duration_sec_meta"].isna() | (df["duration_sec_meta"] <= max_duration_sec)].copy()
    if max_per_class > 0:
        q_rank = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "no score": 5}
        df["_q_rank"] = df.get("q", "").astype(str).map(lambda v: q_rank.get(str(v), 9))
        df["_source_order"] = range(len(df))
        df = (
            df.sort_values(["primary_label", "_q_rank", "_source_order"])
            .groupby("primary_label", group_keys=False)
            .head(max_per_class)
            .sort_values("_source_order")
            .copy()
        )
    rows = []
    overlap_rows = []
    for _, row in df.iterrows():
        overlap, target_label, reason = _classify_extra_overlap(row, maps)
        filepath = str(row["filepath"])
        source_label = str(row["primary_label"])
        common_name = str(row.get("en", "") or "")
        scientific_name = f"{row.get('gen', '')} {row.get('sp', '')}".strip()
        base = {
            "source_year": "2025_extra",
            "source_slug": source_slug,
            "source_label": source_label,
            "source_common_name": common_name,
            "source_scientific_name": scientific_name,
            "target_2026_primary_label": target_label,
            "target_2026_overlap_reason": reason,
            "is_2026_overlap": bool(overlap),
            "filename": filepath,
            "filepath": str(audio_root / filepath),
            "secondary_labels": "[]",
            "duration_sec_meta": row.get("duration_sec_meta", None),
        }
        if overlap:
            overlap_rows.append(base | {"primary_label": source_label})
            continue
        rows.append(base | {"primary_label": f"{class_prefix}_{_clean_label(source_label)}"})
    return pd.DataFrame(rows), pd.DataFrame(overlap_rows)


def collect_extra_data(extra_data_dir, data_2026_dir, max_target_duration_sec=180.0, max_species_duration_sec=60.0,
                       max_target_per_class=500, max_species_per_class=200):
    root = _find_extra_data_dir(extra_data_dir)
    maps = _load_2026_maps(data_2026_dir)
    target_root = root / "birdclef2025_extra_target_data"
    species_root = root / "birdclef2025_extra_species_data"
    source_frames, overlap_frames = [], []
    source, overlap = _load_extra_csv(
        target_root / "birdclef2025_extra_data.csv",
        target_root,
        "birdclef2025-extra-target",
        "x2025target",
        maps,
        max_target_duration_sec,
        max_target_per_class,
    )
    source_frames.append(source); overlap_frames.append(overlap)
    source, overlap = _load_extra_csv(
        species_root / "birdclef2025_extra_species_data.csv",
        species_root,
        "birdclef2025-extra-species",
        "x2025extra",
        maps,
        max_species_duration_sec,
        max_species_per_class,
    )
    source_frames.append(source); overlap_frames.append(overlap)
    source_df = pd.concat(source_frames, ignore_index=True, sort=False)
    overlap_df = pd.concat(overlap_frames, ignore_index=True, sort=False)
    source_df["source_bucket"] = source_df["source_slug"].map({
        "birdclef2025-extra-target": "extra_target",
        "birdclef2025-extra-species": "extra_species",
    }).fillna("extra")
    source_df["exists"] = source_df["filepath"].map(lambda p: Path(p).exists())
    before = len(source_df)
    source_df = source_df[source_df["exists"]].reset_index(drop=True)
    print(f"Extra-data source-safe rows: {len(source_df)}/{before}; classes={source_df['primary_label'].nunique()}")
    print(f"Extra-data 2026-overlap rows excluded: {len(overlap_df)}; classes={overlap_df['primary_label'].nunique() if len(overlap_df) else 0}")
    print(source_df.groupby("source_slug")["primary_label"].agg(["size", "nunique"]).to_string())
    return source_df, set(source_df["primary_label"].unique()), overlap_df


def _find_pretrain_checkpoint(path):
    if path and str(path).lower() not in {"", "auto"}:
        return str(path)
    root = Path("/kaggle/input")
    hits = sorted(root.rglob("pretrain_seresnext26t_32x4d_final.pth")) if root.exists() else []
    if not hits:
        raise FileNotFoundError("pretrain_seresnext26t_32x4d_final.pth")
    return str(hits[0])


def _load_source_init(model, init_checkpoint):
    init_checkpoint = _find_pretrain_checkpoint(init_checkpoint)
    ckpt = torch.load(init_checkpoint, map_location="cpu")
    state = {}
    state.update(ckpt.get("backbone_state_dict", {}))
    state.update(ckpt.get("distill_head_state_dict", {}))
    missing, unexpected = model.load_state_dict(state, strict=False)
    loaded = len(state)
    print(f"Loaded source init from {init_checkpoint}: tensors={loaded}, missing={len(missing)}, unexpected={len(unexpected)}")


# ================================================================
#  PERCH TEACHER (optional for pretrain)
# ================================================================

class PerchTeacher:
    def __init__(self, onnx_path, device_str="cuda"):
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "cuda" in device_str else ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(onnx_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.providers = self.session.get_providers()

    def __call__(self, waveforms_np):
        return self.session.run(None, {self.input_name: waveforms_np})[0]


# ================================================================
#  AUDIO PROCESSOR - MUST MATCH V25 EXACTLY
# ================================================================

class AudioProcessor:
    def __init__(self, sr=32000, n_fft=2048, hop_length=512, n_mels=256,
                 fmin=20, fmax=16000, top_db=80):
        self.sr = sr
        self.duration = 5.0
        self.mel_transform = T.MelSpectrogram(
            sample_rate=sr, n_fft=n_fft, hop_length=hop_length,
            n_mels=n_mels, f_min=fmin, f_max=fmax, power=2.0,
        )
        self.db_transform = T.AmplitudeToDB(top_db=top_db)

    def load_audio(self, filepath):
        try:
            audio, sr = torchaudio.load(filepath)
            if sr != self.sr:
                audio = torchaudio.functional.resample(audio, sr, self.sr)
            if audio.shape[0] > 1:
                audio = audio.mean(dim=0, keepdim=True)
            max_samples = int(60.0 * self.sr)
            return audio[:, :max_samples]
        except:
            return torch.zeros(1, int(self.duration * self.sr))

    def augment_waveform(self, audio):
        # Gain jitter
        if random.random() < 0.5:
            audio = audio * (10 ** (random.uniform(-6, 6) / 20))
        # Gaussian noise
        if random.random() < 0.5:
            signal_power = (audio ** 2).mean()
            if signal_power > 1e-10:
                snr_db = random.uniform(10, 30)
                noise_power = signal_power / (10 ** (snr_db / 10))
                audio = audio + torch.randn_like(audio) * torch.sqrt(noise_power)
        return audio

    def make_input(self, audio_segment):
        """Raw mel, z-score normalization - matches V25 exactly."""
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


# ================================================================
#  DATASET - Simple, random 5s crop, focal-focal mixup only
# ================================================================

class PretrainDataset(Dataset):
    def __init__(self, df, label_map, audio_proc, mode="train"):
        self.df = df.reset_index(drop=True)
        self.label_map = label_map
        self.num_classes = len(label_map)
        self.audio_proc = audio_proc
        self.mode = mode
        self.seg_len = int(5.0 * 32000)

    def __len__(self):
        return len(self.df)

    def _build_target(self, row):
        target = np.zeros(self.num_classes, dtype=np.float32)
        primary = str(row["primary_label"])
        if primary in self.label_map:
            target[self.label_map[primary]] = 1.0
        # Secondary labels
        sec = row.get("secondary_labels", "[]")
        if isinstance(sec, str):
            sec = sec.strip("[] '\"")
            sec = [s.strip().strip("'\"") for s in sec.split(",") if s.strip()] if sec else []
        for lbl in (sec if isinstance(sec, list) else []):
            if lbl in self.label_map and lbl != "":
                target[self.label_map[lbl]] = 1.0
        return torch.tensor(target, dtype=torch.float32)

    def _load_random_segment(self, idx):
        """Load a random 5s segment from recording."""
        row = self.df.iloc[idx]
        audio = self.audio_proc.load_audio(row["filepath"])
        total = audio.shape[-1]
        if total < self.seg_len:
            audio = F.pad(audio, (0, self.seg_len - total))
            total = self.seg_len
        start = random.randint(0, total - self.seg_len)
        segment = audio[:, start:start + self.seg_len]
        target = self._build_target(row)
        return segment, target

    def __getitem__(self, idx):
        try:
            segment, target = self._load_random_segment(idx)
            wav_raw = segment.squeeze(0).numpy().copy()

            # Focal-focal mixup (50% chance)
            if self.mode == "train" and random.random() < 0.5:
                j = random.randint(0, len(self.df) - 1)
                mix_seg, mix_tgt = self._load_random_segment(j)
                lam = np.random.beta(0.4, 0.4)
                segment = (lam * segment + (1 - lam) * mix_seg).float()
                target = torch.max(target, mix_tgt)  # hard union

            # Waveform augmentation
            if self.mode == "train":
                segment = self.audio_proc.augment_waveform(segment)

            # Raw mel, z-score (matches V25)
            mel = self.audio_proc.make_input(segment)

            # SpecAugment
            if self.mode == "train":
                mel = T.FrequencyMasking(10)(mel)
                for _ in range(2):
                    mel = T.TimeMasking(10)(mel)

        except Exception:
            mel = torch.zeros(1, 256, 313, dtype=torch.float32)
            target = torch.zeros(self.num_classes, dtype=torch.float32)
            wav_raw = np.zeros(self.seg_len, dtype=np.float32)

        return {"melspec": mel, "target": target, "waveform": wav_raw}


def build_source_sampler(df, base_weight, extra_species_weight, extra_target_weight, epoch_samples):
    requested = {
        "base_prior_year": float(base_weight),
        "extra_species": float(extra_species_weight),
        "extra_target": float(extra_target_weight),
    }
    counts = df["source_bucket"].value_counts().to_dict()
    usable = {bucket: weight for bucket, weight in requested.items() if weight > 0 and counts.get(bucket, 0) > 0}
    missing = {bucket: weight for bucket, weight in requested.items() if weight > 0 and counts.get(bucket, 0) == 0}
    if not usable:
        raise RuntimeError(f"No source buckets available for requested weights: {requested}")

    total_weight = sum(usable.values())
    normalized = {bucket: weight / total_weight for bucket, weight in usable.items()}
    row_weights = df["source_bucket"].map(lambda bucket: normalized.get(bucket, 0.0) / counts.get(bucket, 1)).astype(float)
    if (row_weights <= 0).any():
        bad = sorted(df.loc[row_weights <= 0, "source_bucket"].astype(str).unique())
        raise RuntimeError(f"Rows have no positive sampling weight for buckets: {bad}")

    num_samples = int(epoch_samples) if int(epoch_samples) > 0 else len(df)
    sampler = WeightedRandomSampler(
        torch.as_tensor(row_weights.to_numpy(), dtype=torch.double),
        num_samples=num_samples,
        replacement=True,
    )
    summary = {
        "requested_weights": requested,
        "normalized_weights": normalized,
        "missing_requested_buckets": missing,
        "row_counts": counts,
        "epoch_samples": num_samples,
        "expected_epoch_counts": {bucket: round(num_samples * weight) for bucket, weight in normalized.items()},
    }
    return sampler, summary


# ================================================================
#  MODEL - MUST MATCH V25 SED ARCHITECTURE EXACTLY
# ================================================================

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
    def __init__(self, model_name, num_classes, perch_embed_dim=1536, use_perch=True, timm_pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            model_name, pretrained=timm_pretrained, in_chans=1,
            drop_rate=0.0, drop_path_rate=0.1,
            num_classes=0, global_pool="",
        )
        with torch.no_grad():
            dummy = torch.randn(1, 1, 256, 313)
            out = self.backbone(dummy)
            backbone_dim = out.shape[1]
        self.backbone_dim = backbone_dim

        # Perch distillation head
        if use_perch:
            self.distill_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                nn.Linear(backbone_dim, perch_embed_dim),
            )
        else:
            self.distill_head = None

        # SED head - matches V25 exactly
        self.gem_pool = GeMFreqPool(p_init=3.0)
        self.pre_drop = nn.Dropout(0.25)
        self.neck = nn.Sequential(
            nn.Linear(backbone_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )
        self.att_head = AttentionBlock(512, num_classes)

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


# ================================================================
#  TRAINING LOOP - Simple, with optional Perch distill
# ================================================================

def train_one_epoch(model, loader, optimizer, criterion, device, epoch,
                    perch_teacher=None, alpha_distill=1.0, max_batches=0):
    model.train()
    losses, cls_losses, distill_losses = [], [], []
    pbar = tqdm(loader, desc=f"Pretrain E{epoch+1}", mininterval=5.0)

    for batch_idx, batch in enumerate(pbar):
        if max_batches and batch_idx >= max_batches:
            break
        mel = batch["melspec"].to(device)
        targets = batch["target"].to(device)

        feat = model(mel, return_feat_map=True)["feat_map"]

        # Perch distillation
        d_loss = torch.tensor(0.0, device=device)
        if perch_teacher is not None and model.distill_head is not None:
            waveforms = batch["waveform"].numpy()
            with torch.no_grad():
                perch_emb = torch.tensor(perch_teacher(waveforms), device=device)
            distill_pred = model.distill_head(feat)
            d_loss = F.mse_loss(distill_pred, perch_emb)

        # SED classification (stop-gradient)
        x = model.gem_pool(feat.detach())
        x = model.pre_drop(x)
        x = x.permute(0, 2, 1)
        x = model.neck(x)
        x = x.permute(0, 2, 1)
        clip_logits, frame_logits = model.att_head(x)
        frame_max = frame_logits.max(dim=1)[0]

        cls_loss = 0.5 * criterion(clip_logits, targets) + 0.5 * criterion(frame_max, targets)

        loss = cls_loss + alpha_distill * d_loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()

        losses.append(loss.item())
        cls_losses.append(cls_loss.item())
        if d_loss.item() > 0:
            distill_losses.append(d_loss.item())

        if batch_idx % 50 == 0 or batch_idx + 1 == len(loader):
            pbar.set_postfix(
                loss=f"{np.mean(losses[-20:]):.4f}",
                cls=f"{np.mean(cls_losses[-20:]):.4f}",
                dist=f"{np.mean(distill_losses[-20:]):.4f}" if distill_losses else "0")

    return np.mean(losses)


# ================================================================
#  MAIN
# ================================================================

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_2026", type=str, required=True)
    parser.add_argument("--data_2021", type=str, default="")
    parser.add_argument("--data_2022", type=str, default="")
    parser.add_argument("--data_2023", type=str, default="")
    parser.add_argument("--data_2024", type=str, default="")
    parser.add_argument("--data_2025", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="outputs/exp176_regnety032_exp79_merged_pretrain")
    parser.add_argument("--model", type=str, default="regnety_032")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--bs", type=int, default=48)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--perch_onnx", type=str, default="auto")
    parser.add_argument("--no_perch", action="store_true")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--extra_data", type=str, default="")
    parser.add_argument("--old_data_mode", choices=["include", "skip"], default="include")
    parser.add_argument("--init_checkpoint", type=str, default="")
    parser.add_argument("--extra_max_target_duration_sec", type=float, default=180.0)
    parser.add_argument("--extra_max_species_duration_sec", type=float, default=60.0)
    parser.add_argument("--extra_max_target_per_class", type=int, default=500)
    parser.add_argument("--extra_max_species_per_class", type=int, default=200)
    parser.add_argument("--base_weight", type=float, default=0.70)
    parser.add_argument("--extra_species_weight", type=float, default=0.25)
    parser.add_argument("--extra_target_weight", type=float, default=0.05)
    parser.add_argument("--epoch_samples", type=int, default=0,
                        help="Samples per epoch after weighted source sampling; 0 uses manifest row count.")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--max_batches_per_epoch", type=int, default=0,
                        help="Debug/smoke-test limit. 0 means full epoch.")
    parser.add_argument("--no_timm_pretrained", action="store_true")
    parser.add_argument("--run_label", type=str, default="exp176 RegNetY-032")
    parser.add_argument(
        "--run_strategy",
        type=str,
        default="train on prior-year + source-safe extra data, EXCLUDE 2026 species",
    )
    args = parser.parse_args()

    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"BirdCLEF 2026 - {args.run_label} Exp79-style merged pretrain")
    print(f"{'='*60}")
    print(f"Strategy: {args.run_strategy}")
    print(f"Architecture: {args.model} + V25/exp79 5s frontend (raw mel, 1ch, z-score, SED)")
    print(f"Sampling target: base={args.base_weight:.3f}, extra_species={args.extra_species_weight:.3f}, extra_target={args.extra_target_weight:.3f}")
    print(f"{'='*60}\n")

    # -- Collect old and/or source-safe extra data --
    args.data_2026 = _resolve_input_dir(args.data_2026, "birdclef-2026")
    if not os.path.exists(args.data_2026):
        raise FileNotFoundError(f"BirdCLEF 2026 data not found: {args.data_2026}")

    combined_parts = []
    if args.old_data_mode != "skip":
        data_dirs = {}
        for year, path in [("2021", args.data_2021), ("2022", args.data_2022),
                           ("2023", args.data_2023), ("2024", args.data_2024),
                           ("2025", args.data_2025)]:
            resolved = _resolve_input_dir(path, f"birdclef-{year}")
            if resolved and os.path.exists(resolved):
                data_dirs[year] = resolved
            else:
                print(f"  {year}: resolved path not found: {resolved}")
        if data_dirs:
            old_df, _old_species = collect_past_data(args.data_2026, data_dirs)
            if old_df is not None and len(old_df):
                combined_parts.append(old_df)
        else:
            print("No old-year data found or requested.")

    overlap_df = pd.DataFrame()
    if args.extra_data:
        extra_df, _extra_species, overlap_df = collect_extra_data(
            args.extra_data,
            args.data_2026,
            max_target_duration_sec=args.extra_max_target_duration_sec,
            max_species_duration_sec=args.extra_max_species_duration_sec,
            max_target_per_class=args.extra_max_target_per_class,
            max_species_per_class=args.extra_max_species_per_class,
        )
        if len(extra_df):
            combined_parts.append(extra_df)

    if not combined_parts:
        raise RuntimeError("No data to pretrain on!")
    combined_df = pd.concat(combined_parts, ignore_index=True, sort=False).reset_index(drop=True)
    if "source_bucket" not in combined_df.columns:
        combined_df["source_bucket"] = "base_prior_year"
    combined_df["source_bucket"] = combined_df["source_bucket"].fillna("base_prior_year").astype(str)
    if "source_slug" not in combined_df.columns:
        combined_df["source_slug"] = combined_df["source_bucket"]
    combined_df["source_slug"] = combined_df["source_slug"].fillna(combined_df["source_bucket"]).astype(str)
    pretrain_species = set(combined_df["primary_label"].unique())
    if len(overlap_df):
        overlap_path = os.path.join(args.output_dir, "extra_2025_overlap_2026_candidates.csv")
        os.makedirs(args.output_dir, exist_ok=True)
        overlap_df.to_csv(overlap_path, index=False)
        print(f"Saved excluded 2026-overlap extra-data manifest: {overlap_path}")

    manifest_cols = [
        c for c in [
            "source_bucket", "source_slug", "source_year", "primary_label",
            "source_label", "filename", "filepath", "duration_sec_meta",
        ] if c in combined_df.columns
    ]
    combined_df[manifest_cols].to_csv(os.path.join(args.output_dir, "pretrain_source_manifest.csv"), index=False)
    print(f"Saved source manifest: {os.path.join(args.output_dir, 'pretrain_source_manifest.csv')}")
    print("\nSource rows:")
    print(combined_df.groupby("source_bucket")["primary_label"].agg(["size", "nunique"]).to_string())

    # -- Build label map for pretrain species --
    pretrain_labels = sorted(combined_df["primary_label"].unique())
    label_map = {lbl: idx for idx, lbl in enumerate(pretrain_labels)}
    num_classes = len(label_map)
    print(f"\nPretrain classes: {num_classes}")

    # -- Dataset & Loader --
    audio_proc = AudioProcessor()
    dataset = PretrainDataset(combined_df, label_map, audio_proc, mode="train")
    sampler, sampling_summary = build_source_sampler(
        combined_df,
        base_weight=args.base_weight,
        extra_species_weight=args.extra_species_weight,
        extra_target_weight=args.extra_target_weight,
        epoch_samples=args.epoch_samples,
    )
    sampling_path = os.path.join(args.output_dir, "source_sampling_summary.json")
    with open(sampling_path, "w") as f:
        json.dump(sampling_summary, f, indent=2, sort_keys=True)
    print("\nWeighted source sampler:")
    print(json.dumps(sampling_summary, indent=2, sort_keys=True))
    print(f"Saved source sampling summary: {sampling_path}")

    loader_kwargs = {
        "batch_size": args.bs,
        "sampler": sampler,
        "num_workers": args.num_workers,
        "pin_memory": True,
        "drop_last": True,
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    loader = DataLoader(dataset, **loader_kwargs)

    # -- Model --
    args.perch_onnx = _find_perch_onnx(args.perch_onnx)
    use_perch = (not args.no_perch) and HAS_ORT and args.perch_onnx and os.path.exists(args.perch_onnx)
    if not use_perch:
        raise RuntimeError(
            "Perch distillation is required for this pretrain. "
            f"HAS_ORT={HAS_ORT} perch_onnx={args.perch_onnx!r} exists={os.path.exists(args.perch_onnx) if args.perch_onnx else False}"
        )
    if torch.cuda.is_available() and "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError(f"onnxruntime has no CUDAExecutionProvider: {ort.get_available_providers()}")

    model = BirdSEDModel(
        args.model,
        num_classes,
        use_perch=use_perch,
        timm_pretrained=(not args.no_timm_pretrained),
    ).to(device)
    if args.init_checkpoint:
        _load_source_init(model, args.init_checkpoint)

    # Perch teacher
    perch_teacher = PerchTeacher(args.perch_onnx, device)
    print(f"  Perch teacher loaded: {args.perch_onnx}")
    print(f"  Perch session providers: {perch_teacher.providers}")
    print(f"  ORT providers: {ort.get_available_providers()}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    scheduler = lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    print(f"\n  Model: {args.model}")
    print(f"  Pretrain classes: {num_classes} (non-overlapping with 2026)")
    print(f"  Recordings: {len(combined_df)}")
    print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Epochs: {args.epochs} | BS: {args.bs} | LR: {args.lr}")
    print(f"  Steps/epoch: {len(loader)} | Workers: {args.num_workers}")
    print(f"  Timm pretrained: {not args.no_timm_pretrained}")
    print(f"  Perch: {'ON' if perch_teacher else 'OFF'} (alpha={args.alpha})")
    print(f"  Device: {device}")

    # -- Train --
    print(f"\n{'='*60}")
    print("PRETRAINING - learning general bird features")
    print(f"{'='*60}\n")

    for epoch in range(args.epochs):
        loss = train_one_epoch(model, loader, optimizer, criterion, device, epoch,
                               perch_teacher, args.alpha, args.max_batches_per_epoch)
        scheduler.step()
        lr = optimizer.param_groups[0]['lr']
        print(f"  E{epoch+1}/{args.epochs}: loss={loss:.4f}, lr={lr:.2e}")

        # Save checkpoint every 5 epochs
        if (epoch + 1) % args.save_every == 0 or epoch == args.epochs - 1:
            save_path = os.path.join(args.output_dir, f"pretrain_{args.model.replace('.','_')}_e{epoch+1}.pth")
            torch.save({
                "backbone_state_dict": {k: v for k, v in model.state_dict().items()
                                         if k.startswith("backbone.")},
                "distill_head_state_dict": {k: v for k, v in model.state_dict().items()
                                             if k.startswith("distill_head.")} if model.distill_head else {},
                "full_state_dict": model.state_dict(),
                "model_name": args.model,
                "pretrain_classes": num_classes,
                "pretrain_label_map": label_map,
                "epochs_trained": epoch + 1,
                "total_recordings": len(combined_df),
                "species_count": num_classes,
                "data_sources": combined_df["source_year"].value_counts().to_dict(),
                "source_bucket_counts": combined_df["source_bucket"].value_counts().to_dict(),
                "source_sampling": sampling_summary,
                "timm_pretrained": not args.no_timm_pretrained,
            }, save_path)
            print(f"  Saved: Saved: {save_path}")

    # -- Final save --
    final_path = os.path.join(args.output_dir, f"pretrain_{args.model.replace('.','_')}_final.pth")
    torch.save({
        "backbone_state_dict": {k: v for k, v in model.state_dict().items()
                                 if k.startswith("backbone.")},
        "distill_head_state_dict": {k: v for k, v in model.state_dict().items()
                                     if k.startswith("distill_head.")} if model.distill_head else {},
        "model_name": args.model,
        "pretrain_classes": num_classes,
        "epochs_trained": args.epochs,
        "total_recordings": len(combined_df),
        "species_count": num_classes,
        "source_bucket_counts": combined_df["source_bucket"].value_counts().to_dict(),
        "source_sampling": sampling_summary,
        "timm_pretrained": not args.no_timm_pretrained,
    }, final_path)

    print(f"\n{'='*60}")
    print(f"PRETRAIN COMPLETE!")
    print(f"{'='*60}")
    print(f"  Saved: {final_path}")
    print(f"  Backbone keys: {sum(1 for k in model.state_dict() if k.startswith('backbone.'))}")
    if model.distill_head:
        print(f"  Distill head keys: {sum(1 for k in model.state_dict() if k.startswith('distill_head.'))}")

    print(f"""
NEXT STEP - Fine-tune on BirdCLEF 2026:
  In V25 training script, after creating model:

    ckpt = torch.load("{final_path}", map_location=device)
    
    # Load pretrained backbone
    backbone_state = {{k.replace("backbone.", ""): v 
                       for k, v in ckpt["backbone_state_dict"].items()}}
    model.backbone.load_state_dict(backbone_state, strict=False)
    
    # Load pretrained distill head (if available)
    if model.distill_head and "distill_head_state_dict" in ckpt:
        distill_state = {{k.replace("distill_head.", ""): v 
                          for k, v in ckpt["distill_head_state_dict"].items()}}
        model.distill_head.load_state_dict(distill_state, strict=False)
    
    print("OK: Loaded pretrained backbone + distill head!")
    # SED head (gem, neck, attention) stays random - learns from scratch
    # This is correct: SED head learns OUR 234 species, backbone already knows birds
""")


if __name__ == "__main__":
    main()
