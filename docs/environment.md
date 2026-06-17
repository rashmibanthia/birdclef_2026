# Environment setup (training / reproduction)

This sets up the environment to **train / reproduce the members** (M1, M4,
teachers, pseudo-labels, the proto branch). Final-submission *inference* is a
separate Kaggle CPU notebook (TensorFlow 2.20 + ONNX + OpenVINO) and is **not**
needed here — see [`datasets.md`](datasets.md).

> **Shortcut:** after the prerequisites (steps 1–2: system packages + `uv`),
> `bash reproduce.sh setup` runs steps 3–6 for you (venv → torch cu128 → requirements
> → verify). The manual steps below are kept for transparency / when you need to deviate.

## Target hardware / OS

We test on a single **NVIDIA RTX 5090** (Blackwell, **CUDA 12.8**), Linux,
**Python 3.12**. That is the only configuration we verify, so this guide pins the
**CUDA 12.8 PyTorch build**. On a different GPU/driver you must swap the torch
wheel index (step 4) for one that matches your CUDA — everything else is the same.

## 1. System packages

```bash
sudo apt-get update && sudo apt-get install -y libsndfile1 ffmpeg
```
`libsndfile1` + `ffmpeg` are the audio backends for `soundfile` / `librosa`.

## 2. Install uv

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# then ensure it is on PATH (e.g. ~/.local/bin)
```

## 3. Create the venv (Python 3.12)

```bash
uv venv bcenv --python 3.12
```
We call it `bcenv`; any path works. It is git-ignored.

## 4. Install PyTorch — CUDA 12.8 build (required for the 5090)

```bash
uv pip install --python bcenv/bin/python \
  --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.11.0+cu128 torchaudio==2.11.0+cu128 torchvision==0.26.0+cu128
```
A plain `pip install torch` may pull a CUDA build that will **not** run on
Blackwell — use the `cu128` index above.

> **Large CUDA wheels:** if `uv` reports `UV_HTTP_TIMEOUT` at this step, raise the
> cap and retry: `export UV_HTTP_TIMEOUT=600`. A timeout here cascades — a later
> `uv pip install -r requirements.txt` would pull a non-CUDA torch to satisfy
> `timm` and leave `torchaudio` uninstalled.

## 5. Install the rest

```bash
uv pip install --python bcenv/bin/python -r requirements.txt
```

## 6. Verify

```bash
bcenv/bin/python - <<'PY'
import torch, torchaudio, timm, cv2, h5py, onnxruntime, librosa, soundfile
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
PY
```
Expected: `torch 2.11.0+cu128 | cuda True | NVIDIA GeForce RTX 5090`.

## Data

This is a **code-only** repo — the datasets and weights live on Kaggle. From your
data root, `bash reproduce.sh download` fetches them and arranges everything into
`input/` + `outputs/`. This requires the Kaggle CLI to be authenticated via
`~/.kaggle/kaggle.json` (`chmod 600`) or `KAGGLE_USERNAME` / `KAGGLE_KEY`; you must
also accept the BirdCLEF competition rules before competition downloads work. Add
`--sed` to also retrain the SED students (pulls the ~120 GB waveform cache + unlabeled
list + pseudo-labels), or `--full` to also redo the from-scratch backbone pretrain
(prior-year BirdCLEF + Nikita; accept those competition rules too). Source list and
provenance: [`datasets.md`](datasets.md).

## Run

Everything runs through [`../reproduce.sh`](../reproduce.sh) from the repo root — it
`cd`s to your **data root** (the dir with `input/` + `outputs/`) and defaults
`PYTHON_BIN` to `bcenv/bin/python`, so no activation or prefixing is needed:

```bash
bash reproduce.sh smoke        # 1-2 epochs/stage; prints PASS/FAIL
bash reproduce.sh m1           # full retrain of M1 (or: m4 / teacher / pretrain / all)
```

Full runbook + smoke-test details: [`reproduce.md`](reproduce.md).
