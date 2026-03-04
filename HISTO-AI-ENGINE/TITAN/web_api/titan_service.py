"""
TITAN Service — wraps the existing TITAN + CONCH pipeline
for use inside the FastAPI server.

Models are loaded ONCE at startup and reused for all requests.
This is the key performance advantage over Laravel/PHP.
"""

import os
import sys
import subprocess
from pathlib import Path
from typing import Dict, Any


class TITANService:
    """
    Wrapper around the TITAN clinical pipeline.
    Loads CONCH + TITAN models once and exposes methods
    that the FastAPI routes can call.
    """

    def __init__(self, base_dir: Path):
        self.base_dir   = Path(base_dir)
        self.clam_dir   = self.base_dir / "CLAM"
        self.titan_core = self.base_dir / "TITAN_CORE"
        self.weights    = self.base_dir / "weights"

        # Lazy-load heavy models only when first inference is requested
        self._titan_model  = None
        self._conch_loaded = False

    # ── Internal Helpers ──────────────────────────────────────────────────

    def _ensure_titan_loaded(self):
        if self._titan_model is not None:
            return
        import torch
        from transformers import AutoModel

        titan_path = self.weights / "titan" / "models--MahmoodLab--TITAN"
        # Resolve local snapshot if downloaded via huggingface_hub
        snapshots = list((titan_path / "snapshots").glob("*")) if (titan_path / "snapshots").exists() else []
        model_dir = str(snapshots[0]) if snapshots else str(self.weights / "titan")

        print(f"Loading TITAN from: {model_dir}")
        self._titan_model = AutoModel.from_pretrained(
            model_dir,
            trust_remote_code=True,
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._titan_model = self._titan_model.to(device).eval()
        self._device = device
        print(f"✅ TITAN loaded on {device}")

    # ── Pipeline Steps ────────────────────────────────────────────────────

    def patch_wsi(self, wsi_path: str, output_dir: str) -> None:
        """Step 1: CLAM tissue segmentation + patching."""
        wsi_dir = str(Path(wsi_path).parent)
        preset  = str(self.clam_dir / "presets" / "bwh_biopsy.csv")
        script  = str(self.clam_dir / "create_patches_fp.py")

        cmd = [
            sys.executable, script,
            "--source",     wsi_dir,
            "--save_dir",   output_dir,
            "--patch_size", "256",
            "--step_size",  "256",
            "--patch_level","0",
            "--seg", "--patch", "--stitch",
            "--preset",     preset,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Patching failed:\n{result.stderr}")

    def extract_features(self, patch_dir: str, wsi_dir: str, feat_dir: str) -> None:
        """Step 2: CONCH v1.5 feature extraction via CLAM."""
        import glob
        csv_files = glob.glob(os.path.join(patch_dir, "*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV found in {patch_dir}")

        script = str(self.clam_dir / "extract_features_fp.py")
        cmd = [
            sys.executable, script,
            "--data_h5_dir",       patch_dir,
            "--data_slide_dir",    wsi_dir,
            "--csv_path",          csv_files[0],
            "--feat_dir",          feat_dir,
            "--model_name",        "conch_v1_5",
            "--batch_size",        "256",
            "--target_patch_size", "448",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"Feature extraction failed:\n{result.stderr}")

    def aggregate_and_predict(self, feat_dir: str, slide_name: str) -> Dict[str, Any]:
        """Step 3: TITAN aggregation + clinical prediction."""
        self._ensure_titan_loaded()

        import torch, glob

        pt_files = glob.glob(os.path.join(feat_dir, "pt_files", "*.pt"))
        if not pt_files:
            raise FileNotFoundError(f"No .pt feature files in {feat_dir}/pt_files/")

        features = torch.load(pt_files[0], map_location=self._device)
        if isinstance(features, dict):
            features = features.get("features", list(features.values())[0])

        with torch.no_grad():
            output = self._titan_model(features.unsqueeze(0))

        # Parse output — adapt to actual TITAN output structure
        if hasattr(output, "logits"):
            logits = output.logits.cpu().float()
        elif isinstance(output, (list, tuple)):
            logits = output[0].cpu().float()
        else:
            logits = output.cpu().float()

        probs = torch.softmax(logits, dim=-1).squeeze().tolist()
        if isinstance(probs, float):
            probs = [probs]

        return {
            "slide": slide_name,
            "probabilities": probs,
            "predicted_class": int(torch.argmax(logits).item()),
            "model": "TITAN + CONCH v1.5",
        }
