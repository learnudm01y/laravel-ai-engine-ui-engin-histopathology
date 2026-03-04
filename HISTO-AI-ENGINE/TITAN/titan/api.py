from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from titan.stage2 import refine_patch_with_gradcam
from titan.vit_utils import attention_rollout


def extract_attention_map(image_tensor: torch.Tensor, extractor, image_size: Tuple[int, int], patch_size: int = 128) -> np.ndarray:
    """Stage 1 API: extract patch-level attention map from model extractor."""
    return extractor.extract_attention_map(image_tensor, image_size=image_size, patch_size=patch_size)


def attention_rollout_api(attentions: List[torch.Tensor], start_layer: int = 0, head_fusion: str = "mean") -> torch.Tensor:
    """Stage 1 API: rollout aggregated attention over ViT layers."""
    return attention_rollout(attentions=attentions, start_layer=start_layer, head_fusion=head_fusion)


def refine_patch_with_gradcam_api(
    model: torch.nn.Module,
    patch_tensor: torch.Tensor,
    target_class: Optional[int] = None,
) -> np.ndarray:
    """Stage 2 API: local patch refinement using Grad-CAM."""
    return refine_patch_with_gradcam(model=model, patch_tensor=patch_tensor, target_class=target_class)


def segment_roi(
    roi_image: np.ndarray,
    model: torch.nn.Module,
    device: str,
    patch_size: int = 512,
    overlap: int = 128,
) -> np.ndarray:
    """
    Stage 3 API placeholder for segmentation refinement.

    Sprint 1 keeps this as API contract only.
    """
    raise NotImplementedError("segment_roi is planned for Sprint 3")


def fuse_multiscale(
    scores_low: np.ndarray,
    scores_mid: np.ndarray,
    scores_high: np.ndarray,
    weights: Sequence[float] = (0.5, 0.3, 0.2),
) -> np.ndarray:
    """Fuse multi-scale maps after resizing to high-resolution shape."""
    if len(weights) != 3:
        raise ValueError("weights must contain exactly 3 values")

    target_h, target_w = scores_high.shape[:2]
    low_r = cv2.resize(scores_low.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    mid_r = cv2.resize(scores_mid.astype(np.float32), (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    high_r = scores_high.astype(np.float32)

    fused = weights[0] * low_r + weights[1] * mid_r + weights[2] * high_r
    fmin = float(fused.min())
    fmax = float(fused.max())
    if fmax > fmin:
        fused = (fused - fmin) / (fmax - fmin)
    else:
        fused = np.zeros_like(fused)

    return fused
