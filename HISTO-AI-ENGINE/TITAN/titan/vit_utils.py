from typing import List

import torch


def attention_rollout(
    attentions: List[torch.Tensor],
    start_layer: int = 0,
    head_fusion: str = "mean",
    discard_ratio: float = 0.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Aggregate ViT attentions across layers into rollout matrix.

    Args:
        attentions: List of tensors, each shape [B, H, N, N].
        start_layer: Layer index to start rollout from.
        head_fusion: "mean" or "max" fusion across heads.
        discard_ratio: Fraction of lowest attention values to zero out per row.
        eps: Numerical stability epsilon.

    Returns:
        rollout: Tensor [B, N, N] with aggregated attention.
    """
    if not attentions:
        raise ValueError("attentions list is empty")
    if start_layer < 0 or start_layer >= len(attentions):
        raise ValueError("start_layer is out of range")
    if head_fusion not in {"mean", "max"}:
        raise ValueError("head_fusion must be 'mean' or 'max'")

    fused_layers = []
    for layer_attn in attentions[start_layer:]:
        if layer_attn.ndim != 4:
            raise ValueError("each attention tensor must have shape [B, H, N, N]")

        if head_fusion == "mean":
            fused = layer_attn.mean(dim=1)
        else:
            fused = layer_attn.max(dim=1).values

        bsz, tokens, _ = fused.shape
        eye = torch.eye(tokens, device=fused.device, dtype=fused.dtype).unsqueeze(0).expand(bsz, -1, -1)
        fused = fused + eye

        if discard_ratio > 0:
            flat = fused.view(bsz, -1)
            keep = int(flat.shape[1] * (1.0 - discard_ratio))
            keep = max(1, keep)
            thresh = torch.topk(flat, k=keep, dim=1).values[:, -1].view(bsz, 1, 1)
            fused = torch.where(fused >= thresh, fused, torch.zeros_like(fused))

        fused = fused / (fused.sum(dim=-1, keepdim=True) + eps)
        fused_layers.append(fused)

    rollout = fused_layers[0]
    for layer_mat in fused_layers[1:]:
        rollout = layer_mat @ rollout

    return rollout


def cls_to_patch_scores(
    attentions: List[torch.Tensor],
    start_layer: int = 0,
    head_fusion: str = "mean",
) -> torch.Tensor:
    """
    Convert rollout to CLS->patch scores.

    Returns:
        scores: Tensor [B, N-1], excluding CLS->CLS.
    """
    rollout = attention_rollout(attentions, start_layer=start_layer, head_fusion=head_fusion)
    return rollout[:, 0, 1:]
