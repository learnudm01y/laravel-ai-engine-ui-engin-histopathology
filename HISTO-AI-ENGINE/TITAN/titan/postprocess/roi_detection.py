from typing import Dict, List, Tuple

import cv2
import numpy as np


def nms_boxes(boxes: List[Tuple[int, int, int, int]], scores: List[float], iou_threshold: float = 0.3) -> List[int]:
    """Simple NMS, returns kept indices."""
    if not boxes:
        return []

    boxes_arr = np.array(boxes, dtype=np.float32)
    x1 = boxes_arr[:, 0]
    y1 = boxes_arr[:, 1]
    x2 = x1 + boxes_arr[:, 2]
    y2 = y1 + boxes_arr[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = np.argsort(np.array(scores))[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


def detect_rois_from_heatmap(
    heatmap: np.ndarray,
    threshold: float = 0.6,
    threshold_percentile: float = 95.0,
    min_area: int = 500,
    max_regions: int = 10,
    kernel_size: int = 7,
    iou_threshold: float = 0.3,
    min_solidity: float = 0.10,
    min_extent: float = 0.08,
) -> List[Dict]:
    """
    Detect ROI candidates from a heatmap using threshold+morphology+contours+NMS.

    Returns:
        List of dicts: {bbox, contour, score, area}
    """
    if heatmap.size == 0:
        return []

    hmap = heatmap.astype(np.float32)
    hmin = float(hmap.min())
    hmax = float(hmap.max())
    if hmax > hmin:
        hmap = (hmap - hmin) / (hmax - hmin)
    else:
        return []

    if threshold_percentile is not None:
        p = float(np.clip(threshold_percentile, 0.0, 100.0))
        threshold = max(float(threshold), float(np.percentile(hmap, p)))

    otsu_input = (hmap * 255).astype(np.uint8)
    otsu_val, _ = cv2.threshold(otsu_input, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = max(threshold, min(0.78, 0.85 * float(otsu_val) / 255.0))

    bin_mask = (hmap >= threshold).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    clean = cv2.morphologyEx(bin_mask, cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    proposals = []
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue

        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = area / (hull_area + 1e-6)

        x, y, w, h = cv2.boundingRect(cnt)
        extent = area / float((w * h) + 1e-6)
        if solidity < min_solidity or extent < min_extent:
            continue

        local_mask = np.zeros((h, w), dtype=np.uint8)
        shifted = cnt.copy()
        shifted[:, 0, 0] -= x
        shifted[:, 0, 1] -= y
        cv2.drawContours(local_mask, [shifted], -1, 1, thickness=-1)
        local_vals = hmap[y:y + h, x:x + w][local_mask > 0]
        if local_vals.size == 0:
            continue

        score = float(0.7 * float(local_vals.mean()) + 0.3 * float(local_vals.max()))
        proposals.append({
            "bbox": (int(x), int(y), int(w), int(h)),
            "contour": cnt,
            "score": score,
            "area": area,
            "solidity": float(solidity),
            "extent": float(extent),
            "threshold": float(threshold),
        })

    if not proposals:
        return []

    boxes = [p["bbox"] for p in proposals]
    scores = [p["score"] for p in proposals]
    keep = nms_boxes(boxes, scores, iou_threshold=iou_threshold)

    selected = [proposals[i] for i in keep]
    selected = sorted(selected, key=lambda r: r["score"], reverse=True)[:max_regions]
    return selected
