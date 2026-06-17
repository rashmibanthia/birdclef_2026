#!/usr/bin/env bash
# Build the bcenv virtualenv for training / reproduction
# (CUDA 12.8 / RTX 5090, Python 3.12). This mirrors docs/environment.md.
#
# Run from your data root (creates ./bcenv there), or via:  bash reproduce.sh setup
#
# Prerequisites you install yourself (need sudo / change your PATH):
#   sudo apt-get update && sudo apt-get install -y libsndfile1 ffmpeg
#   curl -LsSf https://astral.sh/uv/install.sh | sh        # then add ~/.local/bin to PATH
set -euo pipefail

VENV="${VENV:-bcenv}"
PYVER="${PYVER:-3.12}"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"   # big CUDA wheels; avoid a timeout cascade

command -v uv >/dev/null || {
  echo "ERROR: 'uv' not found. Install it first, then re-run:" >&2
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh   (then add ~/.local/bin to PATH)" >&2
  exit 1
}
command -v ffmpeg >/dev/null || \
  echo "WARN: ffmpeg not found — 'sudo apt-get install -y libsndfile1 ffmpeg' (runtime audio backend)."

if [ -x "$VENV/bin/python" ]; then
  echo "[skip] venv already exists at $VENV/ (rm -rf $VENV to rebuild)"
else
  echo "[venv] uv venv $VENV --python $PYVER"
  uv venv "$VENV" --python "$PYVER"
fi

echo "[torch] CUDA 12.8 build (required for the 5090)"
uv pip install --python "$VENV/bin/python" --index-url "$TORCH_INDEX" \
  torch==2.11.0+cu128 torchaudio==2.11.0+cu128 torchvision==0.26.0+cu128

echo "[deps] requirements.txt"
uv pip install --python "$VENV/bin/python" -r requirements.txt

echo "[verify]"
"$VENV/bin/python" - <<'PY'
import torch, torchaudio, timm, cv2, h5py, onnxruntime, librosa, soundfile
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
PY

echo "Done. venv -> $VENV/   (PYTHON_BIN=$VENV/bin/python)"
