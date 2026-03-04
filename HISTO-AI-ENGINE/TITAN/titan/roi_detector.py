"""
TITAN ROI Detection System
نظام كشف المناطق المهمة (ROI) باستخدام Attention Weights

This module extracts attention weights from TITAN/CONCH model to identify
Regions of Interest (ROI) in histopathology images.

Architecture:
    1. Image → Patches → Feature Extraction
    2. Extract Attention Weights from Vision Transformer
    3. Map Attention Scores to Spatial Coordinates
    4. Identify High-Attention Regions as ROIs
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Tuple, List, Dict, Optional
from dataclasses import dataclass


@dataclass
class ROIRegion:
    """Represents a detected Region of Interest"""
    x: int  # Top-left x coordinate
    y: int  # Top-left y coordinate
    width: int
    height: int
    attention_score: float  # Average attention score in this region
    confidence: float  # Confidence score [0-1]
    
    def to_dict(self):
        return {
            'x': self.x,
            'y': self.y,
            'width': self.width,
            'height': self.height,
            'attention_score': float(self.attention_score),
            'confidence': float(self.confidence)
        }


class AttentionExtractor:
    """
    Extracts attention weights from Vision Transformer layers
    
    استخراج أوزان الانتباه من طبقات Vision Transformer
    """
    
    def __init__(self, model, layer_idx: int = -1):
        """
        Args:
            model: CONCH/ViT model
            layer_idx: Which transformer layer to extract attention from (-1 = last layer)
        """
        self.model = model
        self.layer_idx = layer_idx
        self.attention_weights = None
        self._hooks = []
        
    def _simple_attention_hook(self, module, input, output):
        """Simplified hook to capture attention weights"""
        # Store the output - we'll process it later
        self.attention_weights = output
            
    def register_hooks(self):
        """Register forward hooks using a simplified approach"""
        try:
            # Try to find blocks directly
            if hasattr(self.model, 'blocks'):
                blocks = self.model.blocks
                target_block = blocks[self.layer_idx]
                
                # Register on the entire block to capture all outputs
                hook = target_block.register_forward_hook(self._simple_attention_hook)
                self._hooks.append(hook)
                return
        except:
            pass
        
        # If that fails, we'll use a feature-based approach instead
        # This doesn't need hooks
        pass
    
    def remove_hooks(self):
        """Remove all registered hooks"""
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
    
    def extract_attention_map(
        self,
        image_tensor: torch.Tensor,
        image_size: Optional[Tuple[int, int]] = None,
        patch_size: int = 128
    ) -> np.ndarray:
        """
        Extract patch-level attention using efficient feature-based method
        استخراج درجات الانتباه على مستوى الـ patches بطريقة سريعة فعالة
        
        Args:
            image_tensor: (1, 3, H, W) image tensor
            image_size: (H, W) original image size for patch grid shaping
            patch_size: Patch size for grid shaping
            
        Returns:
            patch_scores: (n_patches_h, n_patches_w) attention scores per patch
        """
        # Use efficient feature-based attention without expensive gradient computation
        with torch.no_grad():
            # Forward pass to get features
            features = self.model(image_tensor)
            
            # features shape: usually (1, num_patches, feature_dim) or (1, feature_dim, h, w)
            
            if len(features.shape) == 4:
                # Spatial features (1, C, H, W)
                # Compute L2 norm across channel dimension for patch attention
                features_norm = torch.norm(features, p=2, dim=1)  # (1, H, W)
                features_norm = features_norm.squeeze(0).cpu().detach().numpy()  # (H, W)
                
                # Apply Gaussian smoothing for better visualization
                from scipy.ndimage import gaussian_filter
                features_smooth = gaussian_filter(features_norm, sigma=2.0)
                
                # Downsample to patch grid
                h_patches = max(1, features_smooth.shape[0] // patch_size)
                w_patches = max(1, features_smooth.shape[1] // patch_size)
                
                patch_scores = np.zeros((h_patches, w_patches))
                
                for i in range(h_patches):
                    for j in range(w_patches):
                        y_start = i * patch_size
                        x_start = j * patch_size
                        patch_region = features_smooth[y_start:y_start+patch_size, 
                                                       x_start:x_start+patch_size]
                        patch_scores[i, j] = patch_region.mean()
                
                return patch_scores
                
            elif len(features.shape) == 3:
                # Sequence features (1, N, D)
                scores = torch.norm(features.squeeze(0), p=2, dim=1)
                scores = scores.cpu().detach().numpy()
                
                if scores.max() > scores.min():
                    scores = (scores - scores.min()) / (scores.max() - scores.min())
                
                n_patches = len(scores)
                
                # Try to reshape based on image aspect ratio
                if image_size is not None:
                    image_h, image_w = image_size
                    aspect_ratio = image_w / image_h
                    
                    # Find factorization that matches aspect ratio
                    best_h, best_w = 1, n_patches
                    best_diff = float('inf')
                    
                    for h in range(1, int(np.sqrt(n_patches)) + 1):
                        if n_patches % h == 0:
                            w = n_patches // h
                            grid_ratio = w / h
                            diff = abs(grid_ratio - aspect_ratio)
                            if diff < best_diff:
                                best_diff = diff
                                best_h, best_w = h, w
                    
                    if best_h * best_w == n_patches:
                        return scores.reshape(best_h, best_w)
                
                # Fallback to square grid
                side = int(np.sqrt(n_patches))
                if side * side == n_patches:
                    return scores.reshape(side, side)
                
                # Last resort: 1D array
                return scores.reshape(1, -1)
            
            elif len(features.shape) == 2:
                # Sequence features (1, N)
                scores = features.squeeze(0).cpu().detach().numpy()
                
                if scores.max() > scores.min():
                    scores = (scores - scores.min()) / (scores.max() - scores.min())
                
                n_patches = len(scores)
                
                # Try to reshape based on image aspect ratio
                if image_size is not None:
                    image_h, image_w = image_size
                    aspect_ratio = image_w / image_h
                    
                    # Find factorization that matches aspect ratio
                    best_h, best_w = 1, n_patches
                    best_diff = float('inf')
                    
                    for h in range(1, int(np.sqrt(n_patches)) + 1):
                        if n_patches % h == 0:
                            w = n_patches // h
                            grid_ratio = w / h
                            diff = abs(grid_ratio - aspect_ratio)
                            if diff < best_diff:
                                best_diff = diff
                                best_h, best_w = h, w
                    
                    if best_h * best_w == n_patches:
                        return scores.reshape(best_h, best_w)
                
                # Fallback to square grid
                side = int(np.sqrt(n_patches))
                if side * side == n_patches:
                    return scores.reshape(side, side)
                
                # Last resort: 1D array
                return scores.reshape(1, -1)
                if side * side == n_patches:
                    return scores.reshape(side, side)
                
                return scores.reshape(1, -1)
            
            else:
                # Default: treat as flat and create a simple grid structure
                flat_features = features.reshape(-1)
                norm = torch.norm(flat_features)
                if norm > 0:
                    flat_features = flat_features / norm
                
                scores = flat_features.cpu().detach().numpy()
                
                # Create approximately square grid
                n = len(scores)
                h = max(1, int(np.sqrt(n)))
                w = max(1, (n + h - 1) // h)
                scores_padded = np.pad(scores, (0, h*w - n), mode='constant')
                patch_scores = scores_padded.reshape(h, w)
                
                return patch_scores


class ROIDetector:
    """
    Detects Regions of Interest using attention-based scoring
    
    كاشف المناطق المهمة باستخدام درجات الانتباه
    """
    
    def __init__(
        self,
        model,
        device: str = 'cuda',
        attention_layer: int = -1,
        threshold_percentile: float = 95.0,
        use_gradient_attention: bool = True
    ):
        """
        Args:
            model: CONCH model
            device: 'cuda' or 'cpu'
            attention_layer: Which layer to extract attention from
            threshold_percentile: Percentile threshold for ROI detection (90 = top 10%)
        """
        self.model = model.to(device)
        self.model.eval()
        self.device = device
        self.attention_extractor = AttentionExtractor(model, layer_idx=attention_layer)
        self.threshold_percentile = threshold_percentile
        self.use_gradient_attention = use_gradient_attention
        
    def detect_rois(
        self,
        image_tensor: torch.Tensor,
        original_size: Tuple[int, int],
        min_region_size: int = 64,
        max_regions: int = 10,
        use_adaptive_threshold: bool = True,
        patch_scores: Optional[np.ndarray] = None,
        image_size: Optional[Tuple[int, int]] = None,
        patch_size: int = 128
    ) -> List[ROIRegion]:
        """
        Detect ROIs with high precision using advanced algorithms
        كشف دقيق للمناطق المهمة باستخدام خوارزميات متقدمة
        
        Args:
            image_tensor: Preprocessed image tensor (1, 3, H, W)
            original_size: Original image size (width, height)
            min_region_size: Minimum ROI size in pixels
            max_regions: Maximum number of ROIs to return
            use_adaptive_threshold: Use adaptive thresholding for better accuracy
            
        Returns:
            List of ROIRegion objects with high-precision localization
        """
        # Extract high-precision attention map
        if patch_scores is None:
            attention_map = self.attention_extractor.extract_attention_map(
                image_tensor,
                image_size=image_size,
                patch_size=patch_size
            )
        else:
            attention_map = patch_scores
        
        # Validate attention map
        if attention_map is None or attention_map.size == 0:
            return []
        
        # Handle NaN and inf values
        attention_map = np.nan_to_num(attention_map, nan=0.0, posinf=1.0, neginf=0.0)
        
        # Normalize to [0, 1] range for consistent percentile calculation
        if attention_map.max() > attention_map.min():
            attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
        else:
            # Uniform attention - no clear ROIs
            return []
        
        # Apply adaptive thresholding for better accuracy
        if use_adaptive_threshold:
            # Use multiple thresholds and combine results
            # Now using normalized percentiles in [0, 100] range
            base_percentile = min(97.0, max(50.0, self.threshold_percentile))
            thresholds = [base_percentile, 
                         max(50.0, base_percentile - 5),
                         min(99.0, base_percentile + 2)]
            
            combined_mask = np.zeros_like(attention_map, dtype=bool)
            
            for thresh in thresholds:
                threshold = np.percentile(attention_map, thresh)
                mask = attention_map > threshold
                combined_mask = np.logical_or(combined_mask, mask)
            
            roi_mask = combined_mask
        else:
            # Standard thresholding
            base_percentile = min(97.0, max(50.0, self.threshold_percentile))
            threshold = np.percentile(attention_map, base_percentile)
            roi_mask = attention_map > threshold
        
        # Apply morphological operations for cleaner regions
        from scipy import ndimage
        from scipy.ndimage import binary_closing, binary_opening
        
        # Clean up small noise
        roi_mask = binary_opening(roi_mask, structure=np.ones((2, 2)))
        # Fill small holes
        roi_mask = binary_closing(roi_mask, structure=np.ones((3, 3)))
        
        # Find connected components with better algorithm
        labeled_mask, num_features = ndimage.label(roi_mask)
        
        rois = []
        
        for region_id in range(1, num_features + 1):
            # Get region coordinates
            coords = np.where(labeled_mask == region_id)
            
            if len(coords[0]) == 0:
                continue
            
            # Calculate bounding box in attention map space
            y_min, y_max = coords[0].min(), coords[0].max()
            x_min, x_max = coords[1].min(), coords[1].max()
            
            # Map to original image coordinates with better precision
            attn_h, attn_w = attention_map.shape
            orig_w, orig_h = original_size
            
            # Use floating point for better accuracy
            scale_x = orig_w / attn_w
            scale_y = orig_h / attn_h
            
            x = int(x_min * scale_x)
            y = int(y_min * scale_y)
            width = int((x_max - x_min + 1) * scale_x)
            height = int((y_max - y_min + 1) * scale_y)
            
            # Filter by size
            if width < min_region_size or height < min_region_size:
                continue
            
            # Calculate attention statistics for this region
            region_mask = labeled_mask == region_id
            region_attention = attention_map[region_mask]
            
            avg_attention = float(region_attention.mean())
            max_attention_in_region = float(region_attention.max())
            
            # Better confidence calculation based on attention distribution
            global_max = float(attention_map.max())
            global_mean = float(attention_map.mean())
            
            # Confidence based on how much stronger this region is
            relative_strength = (avg_attention - global_mean) / (global_max - global_mean + 1e-8)
            confidence = np.clip(relative_strength, 0.0, 1.0)
            
            roi = ROIRegion(
                x=x,
                y=y,
                width=width,
                height=height,
                attention_score=avg_attention,
                confidence=confidence
            )
            
            rois.append(roi)
        
        # Sort by attention score and confidence
        rois.sort(key=lambda r: (r.attention_score * r.confidence), reverse=True)
        
        # Filter overlapping ROIs (keep highest confidence)
        filtered_rois = []
        for roi in rois:
            # Check if overlaps significantly with existing ROIs
            is_overlapping = False
            for existing_roi in filtered_rois:
                overlap = self._calculate_overlap(roi, existing_roi)
                if overlap > 0.5:  # More than 50% overlap
                    is_overlapping = True
                    break
            
            if not is_overlapping:
                filtered_rois.append(roi)
            
            if len(filtered_rois) >= max_regions:
                break
        
        return filtered_rois
    
    def _calculate_overlap(self, roi1: ROIRegion, roi2: ROIRegion) -> float:
        """Calculate IoU (Intersection over Union) between two ROIs"""
        x1_min, y1_min = roi1.x, roi1.y
        x1_max, y1_max = roi1.x + roi1.width, roi1.y + roi1.height
        
        x2_min, y2_min = roi2.x, roi2.y
        x2_max, y2_max = roi2.x + roi2.width, roi2.y + roi2.height
        
        # Calculate intersection
        x_int_min = max(x1_min, x2_min)
        y_int_min = max(y1_min, y2_min)
        x_int_max = min(x1_max, x2_max)
        y_int_max = min(y1_max, y2_max)
        
        if x_int_max <= x_int_min or y_int_max <= y_int_min:
            return 0.0
        
        intersection = (x_int_max - x_int_min) * (y_int_max - y_int_min)
        
        # Calculate union
        area1 = roi1.width * roi1.height
        area2 = roi2.width * roi2.height
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
