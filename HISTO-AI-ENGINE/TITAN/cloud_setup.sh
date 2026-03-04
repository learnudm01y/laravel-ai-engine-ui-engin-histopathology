#!/usr/bin/env bash
# ==============================================================
# TITAN Clinical AI — Google Cloud Server Setup Script
# ==============================================================
# Run this script ONCE on a fresh Google Cloud Compute Engine VM
# or inside a Cloud Run Dockerfile to set up the full environment.
#
# Usage:
#   chmod +x cloud_setup.sh
#   ./cloud_setup.sh
#
# Environment variables you can override:
#   GCS_BUCKET   — GCS URI where weights are stored
#   HF_TOKEN     — HuggingFace token (if models are gated)
#   PYTHON       — Python binary (default: python3)
#   PORT         — FastAPI port (default: 8080)
# ==============================================================

set -euo pipefail

GCS_BUCKET="${GCS_BUCKET:-}"
HF_TOKEN="${HF_TOKEN:-}"
PYTHON="${PYTHON:-python3}"
PORT="${PORT:-8080}"
WORKDIR="$(cd "$(dirname "$0")" && pwd)"

echo "======================================================"
echo "  TITAN Clinical AI — Cloud Setup"
echo "  Working dir : $WORKDIR"
echo "  Python      : $PYTHON"
echo "  Port        : $PORT"
echo "======================================================"

# ── Step 1 : System dependencies ──────────────────────────────
echo ""
echo "[1/6] Installing system packages …"
sudo apt-get update -y
sudo apt-get install -y \
    python3-pip python3-venv \
    openslide-tools libopenslide-dev \
    libgl1-mesa-glx libglib2.0-0 \
    wget curl git \
    build-essential

# ── Step 2 : Python virtual environment ───────────────────────
echo ""
echo "[2/6] Creating Python virtual environment …"
if [ ! -d "$WORKDIR/venv" ]; then
    $PYTHON -m venv "$WORKDIR/venv"
fi
source "$WORKDIR/venv/bin/activate"
pip install --upgrade pip wheel setuptools

# ── Step 3 : Install Python requirements ──────────────────────
echo ""
echo "[3/6] Installing Python packages …"
pip install -r "$WORKDIR/requirements_cloud.txt"

# Install the TITAN package itself (editable)
pip install -e "$WORKDIR"

# ── Step 4 : Download model weights ───────────────────────────
echo ""
echo "[4/6] Downloading model weights …"

if [ -n "$GCS_BUCKET" ]; then
    # Prefer pulling from GCS (fast, no HuggingFace rate limits)
    echo "  → Pulling weights from GCS: $GCS_BUCKET"
    HF_TOKEN="$HF_TOKEN" python "$WORKDIR/download_weights.py" \
        --from-gcs \
        --bucket "$GCS_BUCKET"
else
    # Download from HuggingFace directly
    echo "  → Downloading from HuggingFace (this may take a while) …"
    HF_TOKEN="$HF_TOKEN" python "$WORKDIR/download_weights.py"
fi

# ── Step 5 : Copy titan_config & verify files ─────────────────
echo ""
echo "[5/6] Verifying installation …"
$PYTHON - <<'EOF'
import sys
from pathlib import Path
base = Path(__file__).parent if '__file__' in dir() else Path('.')

checks = [
    "weights/titan/local_saved",
    "weights/sam/sam_vit_h_4b8939.pth",
    "model_weights/conch_v1_5_pytorch_model.bin",
    "web_api/main.py",
    "titan_config.py",
]
ok = True
for c in checks:
    p = base / c
    exists = p.exists()
    status = "✓" if exists else "✗ MISSING"
    print(f"  [{status}] {c}")
    if not exists:
        ok = False

if not ok:
    print("\n[WARN] Some files are missing — check the output above.")
else:
    print("\n[OK] All required files present.")
EOF

# ── Step 6 : Start the FastAPI server ─────────────────────────
echo ""
echo "[6/6] Starting TITAN FastAPI server on port $PORT …"
echo "      Press Ctrl-C to stop."
echo ""
cd "$WORKDIR"
exec uvicorn web_api.main:app \
    --host 0.0.0.0 \
    --port "$PORT" \
    --workers 1 \
    --log-level info
