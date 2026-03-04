#!/usr/bin/env python3
"""
==============================================================
TITAN Clinical AI — Weight Download Script
==============================================================
Downloads all required model weights from HuggingFace Hub and
places them in the correct directory structure expected by the
TITAN pipeline.

Usage (local or Google Cloud VM):
    python download_weights.py

Environment variables (optional):
    HF_TOKEN          — HuggingFace access token (if needed)
    WEIGHTS_BASE_DIR  — Override default weights directory
    GCS_BUCKET        — If set, copies weights to GCS after download

Directory layout produced:
    weights/
    ├── titan/
    │   └── local_saved/            ← TITAN vision-language model
    └── sam/
        └── sam_vit_h_4b8939.pth    ← SAM segmentation model
    model_weights/
    └── conch_v1_5_pytorch_model.bin ← CONCH pathology encoder
==============================================================
"""

import os
import sys
import shutil
import hashlib
import subprocess
from pathlib import Path

try:
    from huggingface_hub import snapshot_download, hf_hub_download
    from tqdm import tqdm
except ImportError:
    print("[ERROR] Run: pip install huggingface_hub tqdm")
    sys.exit(1)

# ── Configuration ─────────────────────────────────────────────
BASE_DIR = Path(os.environ.get("WEIGHTS_BASE_DIR", Path(__file__).parent))

WEIGHTS_DIR       = BASE_DIR / "weights"
TITAN_WEIGHT_DIR  = WEIGHTS_DIR / "titan"
SAM_WEIGHT_DIR    = WEIGHTS_DIR / "sam"
CONCH_WEIGHT_DIR  = BASE_DIR / "model_weights"

GCS_BUCKET = os.environ.get("GCS_BUCKET", "")          # e.g. "gs://your-bucket"
HF_TOKEN   = os.environ.get("HF_TOKEN", None)

# ── Model Definitions ─────────────────────────────────────────
MODELS = {
    "TITAN": {
        "repo_id":   "MahmoodLab/TITAN",
        "dest":      TITAN_WEIGHT_DIR / "local_saved",
        "type":      "snapshot",          # full repo download
        "desc":      "TITAN Vision-Language pathology model (~4 GB)",
        "required":  True,
    },
    "CONCH_v1.5": {
        "repo_id":   "MahmoodLab/conch",
        "filename":  "pytorch_model.bin",
        "dest":      CONCH_WEIGHT_DIR / "conch_v1_5_pytorch_model.bin",
        "type":      "file",
        "desc":      "CONCH v1.5 pathology encoder (~1.2 GB)",
        "required":  True,
    },
    "SAM_ViT-H": {
        "url":       "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        "dest":      SAM_WEIGHT_DIR / "sam_vit_h_4b8939.pth",
        "sha256":    "a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e",
        "type":      "url",
        "desc":      "SAM ViT-H segmentation model (~2.6 GB)",
        "required":  True,
    },
}

# ── Helpers ───────────────────────────────────────────────────

def make_dirs(*dirs):
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)
        print(f"  [DIR]  {d}")


def sha256_check(filepath: Path, expected: str) -> bool:
    """Verify file integrity via SHA-256."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest() == expected


def download_url(url: str, dest: Path, sha256: str = ""):
    """Download a file from a plain URL with progress bar."""
    try:
        import urllib.request
    except ImportError:
        pass

    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and sha256:
        print(f"  [SKIP] {dest.name} already exists — verifying checksum …")
        if sha256_check(dest, sha256):
            print(f"  [OK]   Checksum verified.")
            return
        else:
            print(f"  [WARN] Checksum mismatch — re-downloading.")
            dest.unlink()
    elif dest.exists():
        print(f"  [SKIP] {dest.name} already exists.")
        return

    print(f"  [DOWN] {url}")

    # Prefer wget / curl when available (better resume support)
    if shutil.which("wget"):
        subprocess.run(["wget", "-c", "-O", str(dest), url], check=True)
    elif shutil.which("curl"):
        subprocess.run(["curl", "-L", "-C", "-", "-o", str(dest), url], check=True)
    else:
        # Python fallback
        import urllib.request
        with urllib.request.urlopen(url) as response:
            total = int(response.headers.get("Content-Length", 0))
            with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
                while chunk := response.read(65536):
                    f.write(chunk)
                    bar.update(len(chunk))

    if sha256 and not sha256_check(dest, sha256):
        raise RuntimeError(f"SHA-256 mismatch for {dest.name}!")
    print(f"  [DONE] {dest.name}")


def download_hf_snapshot(repo_id: str, dest: Path):
    """Download a full HuggingFace repo snapshot."""
    dest.mkdir(parents=True, exist_ok=True)
    # Check if already downloaded
    if any(dest.iterdir()) if dest.exists() else False:
        print(f"  [SKIP] {dest} is not empty — skipping snapshot download.")
        return
    print(f"  [HF]   Downloading snapshot: {repo_id}")
    local = snapshot_download(
        repo_id=repo_id,
        local_dir=str(dest),
        token=HF_TOKEN,
        ignore_patterns=["*.msgpack", "flax_model*", "tf_model*", "rust_model*"],
    )
    print(f"  [DONE] Saved to {local}")


def download_hf_file(repo_id: str, filename: str, dest: Path):
    """Download a single file from a HuggingFace repo."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"  [SKIP] {dest.name} already exists.")
        return
    print(f"  [HF]   Downloading: {repo_id}/{filename}")
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(dest.parent),
        token=HF_TOKEN,
    )
    # Rename to expected filename if needed
    downloaded = Path(path)
    if downloaded != dest:
        shutil.move(str(downloaded), str(dest))
    print(f"  [DONE] {dest.name}")


def copy_to_gcs(local_root: Path, bucket: str):
    """Upload the weights directory to Google Cloud Storage."""
    if not shutil.which("gsutil"):
        print("  [WARN] gsutil not found — skipping GCS upload.")
        return
    gcs_path = f"{bucket.rstrip('/')}/weights/"
    print(f"\n[GCS]  Uploading weights → {gcs_path}")
    subprocess.run(
        ["gsutil", "-m", "cp", "-r", str(local_root), gcs_path],
        check=True,
    )
    print("[GCS]  Upload complete.")


def download_from_gcs(bucket: str, local_root: Path):
    """
    Pull weights FROM Google Cloud Storage.
    Use this on the Cloud Run / Compute Engine instance at startup:
        python download_weights.py --from-gcs
    """
    if not shutil.which("gsutil"):
        print("[ERROR] gsutil not found. Install Google Cloud SDK.")
        sys.exit(1)
    gcs_path = f"{bucket.rstrip('/')}/weights/"
    print(f"[GCS]  Downloading weights from {gcs_path} → {local_root}")
    local_root.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["gsutil", "-m", "cp", "-r", gcs_path, str(local_root)],
        check=True,
    )
    print("[GCS]  Download complete.")


# ── Main ──────────────────────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="TITAN weight downloader")
    parser.add_argument("--from-gcs", action="store_true",
                        help="Pull weights from GCS bucket instead of HuggingFace")
    parser.add_argument("--push-gcs", action="store_true",
                        help="After downloading from HF, also push to GCS bucket")
    parser.add_argument("--bucket",  default=GCS_BUCKET,
                        help="GCS bucket URI, e.g. gs://histo-titan-weights")
    args = parser.parse_args()

    print("=" * 60)
    print("  TITAN Clinical AI — Weight Downloader")
    print("=" * 60)

    # ── Pull from GCS (for cloud deployment startup) ──────────
    if args.from_gcs:
        if not args.bucket:
            print("[ERROR] Provide --bucket gs://your-bucket-name")
            sys.exit(1)
        download_from_gcs(args.bucket, WEIGHTS_DIR)
        print("\n[OK] All weights ready from GCS.")
        return

    # ── Create directories ────────────────────────────────────
    print("\n[1/3] Creating weight directories …")
    make_dirs(TITAN_WEIGHT_DIR / "local_saved", SAM_WEIGHT_DIR, CONCH_WEIGHT_DIR)

    # ── Download each model ───────────────────────────────────
    for name, cfg in MODELS.items():
        print(f"\n[>>>] {name} — {cfg['desc']}")
        try:
            if cfg["type"] == "snapshot":
                download_hf_snapshot(cfg["repo_id"], cfg["dest"])

            elif cfg["type"] == "file":
                download_hf_file(cfg["repo_id"], cfg["filename"], cfg["dest"])

            elif cfg["type"] == "url":
                download_url(cfg["url"], cfg["dest"], cfg.get("sha256", ""))

        except Exception as exc:
            print(f"  [ERR] Failed to download {name}: {exc}")
            if cfg.get("required"):
                print("  [FATAL] Required model — aborting.")
                sys.exit(1)

    # ── Push to GCS ───────────────────────────────────────────
    if args.push_gcs:
        if not args.bucket:
            print("[ERROR] Provide --bucket gs://your-bucket-name")
        else:
            copy_to_gcs(WEIGHTS_DIR, args.bucket)
            copy_to_gcs(CONCH_WEIGHT_DIR, args.bucket.rstrip("/") + "/model_weights")

    print("\n" + "=" * 60)
    print("  All weights downloaded successfully.")
    print("  Expected layout:")
    print(f"    {TITAN_WEIGHT_DIR}/local_saved/")
    print(f"    {SAM_WEIGHT_DIR}/sam_vit_h_4b8939.pth")
    print(f"    {CONCH_WEIGHT_DIR}/conch_v1_5_pytorch_model.bin")
    print("=" * 60)


if __name__ == "__main__":
    main()
