from typing import Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _find_last_conv_like_module(model: torch.nn.Module) -> Tuple[str, torch.nn.Module]:
    candidate = None
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            candidate = (name, module)
    if candidate is None:
        # fallback for ViT-like blocks (feature maps may still be 2D in some wrappers)
        for name, module in model.named_modules():
            if hasattr(module, "weight") and getattr(module.weight, "ndim", 0) in {2, 4}:
                candidate = (name, module)
    if candidate is None:
        raise RuntimeError("No suitable target layer found for Grad-CAM")
    return candidate


def refine_patch_with_gradcam(
    model: torch.nn.Module,
    patch_tensor: torch.Tensor,
    target_class: Optional[int] = None,
    target_layer: Optional[str] = None,
    smooth_sigma: Optional[float] = None,
) -> np.ndarray:
    """
    Compute Grad-CAM heatmap at patch resolution.

    Args:
        model: PyTorch model.
        patch_tensor: [1, C, H, W] input tensor.
        target_class: Optional class index. If None, use argmax.
        target_layer: Optional module name for CAM target.
        smooth_sigma: Optional gaussian smoothing sigma.

    Returns:
        heatmap: np.ndarray [H, W] normalized to [0, 1].
    """
    if patch_tensor.ndim != 4 or patch_tensor.shape[0] != 1:
        raise ValueError("patch_tensor must have shape [1, C, H, W]")

    model.eval()
    activations = {}
    gradients = {}

    if target_layer is not None:
        module = dict(model.named_modules()).get(target_layer, None)
        if module is None:
            raise ValueError(f"target_layer '{target_layer}' not found in model")
        layer_name = target_layer
    else:
        layer_name, module = _find_last_conv_like_module(model)

    def fwd_hook(_, __, output):
        activations["value"] = output

    def bwd_hook(_, grad_input, grad_output):
        gradients["value"] = grad_output[0]

    h1 = module.register_forward_hook(fwd_hook)
    h2 = module.register_full_backward_hook(bwd_hook)

    try:
        logits = model(patch_tensor)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        if logits.ndim > 2:
            logits = logits.mean(dim=1)

        if logits.ndim == 1:
            logits = logits.unsqueeze(0)

        if target_class is None:
            target_class = int(torch.argmax(logits, dim=1).item())

        score = logits[:, target_class].sum()

        model.zero_grad(set_to_none=True)
        score.backward(retain_graph=False)

        feat = activations.get("value", None)
        grad = gradients.get("value", None)
        if feat is None or grad is None:
            raise RuntimeError(f"Failed to capture activations/gradients from layer '{layer_name}'")

        if feat.ndim == 4:
            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = (weights * feat).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(cam, size=patch_tensor.shape[-2:], mode="bilinear", align_corners=False)
            cam = cam.squeeze().detach().cpu().numpy().astype(np.float32)
        elif feat.ndim == 3:
            # token-like output [B, N, C] -> approximate spatial map
            token_grad = grad.mean(dim=-1)
            token_act = feat.mean(dim=-1)
            token_cam = F.relu(token_grad * token_act)
            token_cam = token_cam[:, 1:] if token_cam.shape[1] > 1 else token_cam
            n = token_cam.shape[1]
            side = int(np.sqrt(n))
            if side * side != n:
                cam = token_cam.squeeze(0).detach().cpu().numpy()
                cam = cv2.resize(cam.reshape(1, -1), (patch_tensor.shape[-1], patch_tensor.shape[-2]))
            else:
                cam = token_cam[:, : side * side].reshape(1, 1, side, side)
                cam = F.interpolate(cam, size=patch_tensor.shape[-2:], mode="bilinear", align_corners=False)
                cam = cam.squeeze().detach().cpu().numpy().astype(np.float32)
        else:
            raise RuntimeError("Unsupported feature shape for Grad-CAM")

        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        if smooth_sigma is not None and smooth_sigma > 0:
            from scipy.ndimage import gaussian_filter
            cam = gaussian_filter(cam, sigma=smooth_sigma)
            cam = cam - cam.min()
            if cam.max() > 0:
                cam = cam / cam.max()

        return cam

    finally:
        h1.remove()
        h2.remove()
