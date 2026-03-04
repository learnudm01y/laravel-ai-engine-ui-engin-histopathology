"""
TITAN Patch-Level Heatmap Visualization System
نظام تصور Heatmap على مستوى الـ Patches للدقة السريرية

This module generates clinically-accurate patch-level heatmaps where each patch
is colored individually based on its attention score, then reassembled.

Features:
    - Patch-level coloring for clinical precision
    - Preserves spatial patch information
    - Medical-grade colormaps (hot, YlOrRd, Reds)
    - Individual patch selection visualization
    - High-resolution output
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib import cm
from PIL import Image
from typing import Tuple, List, Optional, Dict
from pathlib import Path


class PatchHeatmapGenerator:
    """
    Generates clinically-accurate patch-level heatmaps.
    Each patch is colored individually based on attention score.
    
    مولّد heatmaps دقيق على مستوى الـ patches للاستخدام السريري
    """
    
    def __init__(
        self,
        patch_size: int = 256,
        colormap: str = 'hot',
        alpha: float = 0.6
    ):
        """
        Args:
            patch_size: Size of each patch (default 256x256 for CONCH)
            colormap: Matplotlib colormap name ('hot', 'YlOrRd', 'Reds')
            alpha: Transparency of heatmap overlay [0-1]
        """
        self.patch_size = patch_size
        self.colormap = colormap
        self.alpha = alpha
        self.cmap = plt.cm.get_cmap(colormap)
    
    def generate_patch_heatmap(
        self,
        original_image: np.ndarray,
        patch_scores: np.ndarray,
        image_h: int,
        image_w: int,
        normalize: bool = True,
        enhance_contrast: bool = True
    ) -> np.ndarray:
        """
        Generate patch-level heatmap by coloring individual patches.
        
        Each patch receives its own color based on attention score,
        creating clinically-accurate visualization that preserves
        patch-level spatial information.
        
        Args:
            original_image: Original RGB image (H, W, 3)
            patch_scores: (n_patches_h, n_patches_w) attention scores
            image_h: Original image height
            image_w: Original image width
            normalize: Normalize scores to [0, 1]
            enhance_contrast: Apply contrast enhancement
            
        Returns:
            heatmap_overlay: (H, W, 3) colored image with patch-level coloring
        """
        # Normalize patch scores
        if normalize:
            # Use percentile clipping for better contrast
            p1, p99 = np.percentile(patch_scores, [1, 99])
            patch_scores_clipped = np.clip(patch_scores, p1, p99)
            
            scores_min = patch_scores_clipped.min()
            scores_max = patch_scores_clipped.max()
            
            if scores_max > scores_min:
                patch_scores_norm = (patch_scores_clipped - scores_min) / (scores_max - scores_min)
            else:
                patch_scores_norm = np.zeros_like(patch_scores)
        else:
            patch_scores_norm = patch_scores
        
        # Apply contrast enhancement
        if enhance_contrast:
            gamma = 0.7  # Enhance high-attention patches
            patch_scores_norm = np.power(patch_scores_norm, gamma)
        
        # Create heatmap by coloring individual patches
        heatmap = np.zeros((image_h, image_w, 3), dtype=np.uint8)
        
        n_patches_h, n_patches_w = patch_scores_norm.shape
        
        # Calculate actual patch size from image dimensions
        actual_patch_h = image_h / n_patches_h
        actual_patch_w = image_w / n_patches_w
        
        # Color each patch based on its attention score
        for i in range(n_patches_h):
            for j in range(n_patches_w):
                # Get patch coordinates
                y_start = int(i * actual_patch_h)
                y_end = int((i + 1) * actual_patch_h)
                x_start = int(j * actual_patch_w)
                x_end = int((j + 1) * actual_patch_w)
                
                # Get color for this patch from colormap
                score = patch_scores_norm[i, j]
                rgba = self.cmap(score)
                # Convert RGB to BGR for OpenCV
                bgr = (int(rgba[2] * 255), int(rgba[1] * 255), int(rgba[0] * 255))
                
                # Fill entire patch with solid color
                heatmap[y_start:y_end, x_start:x_end] = bgr
        
        # Blend with original image
        heatmap_overlay = cv2.addWeighted(
            original_image, 1 - self.alpha,
            heatmap, self.alpha,
            0
        )
        
        return heatmap_overlay
    
    def draw_patch_grid(
        self,
        image: np.ndarray,
        patch_scores: np.ndarray,
        image_h: int,
        image_w: int,
        grid_color: Tuple[int, int, int] = (0, 255, 0),
        grid_thickness: int = 2,
        show_scores: bool = True,
        score_font_size: float = 0.3
    ) -> np.ndarray:
        """
        Draw patch grid and attention scores on image.
        
        Args:
            image: Original image
            patch_scores: Patch attention scores
            image_h: Image height
            image_w: Image width
            grid_color: BGR grid color
            grid_thickness: Line thickness
            show_scores: Whether to show individual patch scores
            score_font_size: Font size for score text
            
        Returns:
            image_with_grid: Image with patch grid overlay
        """
        result = image.copy()
        n_patches_h, n_patches_w = patch_scores.shape
        
        actual_patch_h = image_h / n_patches_h
        actual_patch_w = image_w / n_patches_w
        
        # Normalize scores for display
        scores_min = patch_scores.min()
        scores_max = patch_scores.max()
        if scores_max > scores_min:
            scores_norm = (patch_scores - scores_min) / (scores_max - scores_min)
        else:
            scores_norm = np.zeros_like(patch_scores)
        
        # Draw horizontal grid lines
        for i in range(n_patches_h + 1):
            y = int(i * actual_patch_h)
            cv2.line(result, (0, y), (image_w, y), grid_color, grid_thickness)
        
        # Draw vertical grid lines
        for j in range(n_patches_w + 1):
            x = int(j * actual_patch_w)
            cv2.line(result, (x, 0), (x, image_h), grid_color, grid_thickness)
        
        # Add score text if requested
        if show_scores:
            for i in range(n_patches_h):
                for j in range(n_patches_w):
                    y_center = int((i + 0.5) * actual_patch_h)
                    x_center = int((j + 0.5) * actual_patch_w)
                    
                    score_text = f"{scores_norm[i, j]:.2f}"
                    
                    # Get text size
                    (text_w, text_h), baseline = cv2.getTextSize(
                        score_text, cv2.FONT_HERSHEY_SIMPLEX, score_font_size, 1
                    )
                    
                    # Draw text background
                    cv2.rectangle(
                        result,
                        (x_center - text_w//2 - 3, y_center - text_h//2 - 3),
                        (x_center + text_w//2 + 3, y_center + text_h//2 + 3),
                        (0, 0, 0),
                        -1
                    )
                    
                    # Draw text in white
                    cv2.putText(
                        result,
                        score_text,
                        (x_center - text_w//2, y_center + text_h//2),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        score_font_size,
                        (255, 255, 255),
                        1,
                        cv2.LINE_AA
                    )
        
        return result
    
    def draw_high_attention_patches(
        self,
        image: np.ndarray,
        patch_scores: np.ndarray,
        image_h: int,
        image_w: int,
        threshold: float = 0.5,
        box_color: Tuple[int, int, int] = (0, 0, 255),
        box_thickness: int = 3
    ) -> np.ndarray:
        """
        Highlight high-attention patches with bounding boxes.
        
        Args:
            image: Original image
            patch_scores: Patch attention scores
            image_h: Image height
            image_w: Image width
            threshold: Score threshold for highlighting (0-1)
            box_color: BGR box color
            box_thickness: Box line thickness
            
        Returns:
            image_with_boxes: Image with highlighted patches
        """
        result = image.copy()
        n_patches_h, n_patches_w = patch_scores.shape
        
        # Normalize scores
        scores_min = patch_scores.min()
        scores_max = patch_scores.max()
        if scores_max > scores_min:
            scores_norm = (patch_scores - scores_min) / (scores_max - scores_min)
        else:
            return result
        
        actual_patch_h = image_h / n_patches_h
        actual_patch_w = image_w / n_patches_w
        
        # Draw boxes around high-attention patches
        for i in range(n_patches_h):
            for j in range(n_patches_w):
                if scores_norm[i, j] >= threshold:
                    y_start = int(i * actual_patch_h)
                    y_end = int((i + 1) * actual_patch_h)
                    x_start = int(j * actual_patch_w)
                    x_end = int((j + 1) * actual_patch_w)
                    
                    cv2.rectangle(
                        result,
                        (x_start, y_start),
                        (x_end, y_end),
                        box_color,
                        box_thickness
                    )
        
        return result

    def create_roi_contour_overlay(
        self,
        image: np.ndarray,
        patch_scores: np.ndarray,
        image_h: int,
        image_w: int,
        threshold_percentile: float = 97.5,
        min_area: int = 2000,
        contour_color: Tuple[int, int, int] = (255, 0, 0),
        contour_thickness: int = 4
    ) -> np.ndarray:
        """
        Create a precise ROI outline by thresholding patch scores and
        drawing contours around the most important regions.
        
        Args:
            image: Original image
            patch_scores: Patch attention scores
            image_h: Image height
            image_w: Image width
            threshold_percentile: Percentile threshold for ROI mask
            min_area: Minimum contour area to keep
            contour_color: BGR color for ROI outline (blue by default)
            contour_thickness: Line thickness
            
        Returns:
            image_with_contours: Image with ROI contours drawn
        """
        result = image.copy()
        scores_min = patch_scores.min()
        scores_max = patch_scores.max()
        if scores_max > scores_min:
            scores_norm = (patch_scores - scores_min) / (scores_max - scores_min)
        else:
            return result
        
        threshold = np.percentile(scores_norm, threshold_percentile)
        mask_grid = (scores_norm >= threshold).astype(np.uint8) * 255
        
        mask_img = cv2.resize(mask_grid, (image_w, image_h), interpolation=cv2.INTER_NEAREST)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        mask_img = cv2.morphologyEx(mask_img, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask_img = cv2.morphologyEx(mask_img, cv2.MORPH_OPEN, kernel, iterations=1)
        
        contours, _ = cv2.findContours(mask_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) >= min_area]
        
        if contours:
            cv2.drawContours(result, contours, -1, contour_color, contour_thickness)
        
        return result
    
    def create_comparison_figure(
        self,
        original_image: np.ndarray,
        patch_heatmap: np.ndarray,
        patch_scores: np.ndarray,
        image_h: int,
        image_w: int,
        grid_overlay: Optional[np.ndarray] = None,
        roi_contour_overlay: Optional[np.ndarray] = None,
        save_path: Optional[str] = None,
        dpi: int = 150
    ) -> plt.Figure:
        """
        Create multi-panel comparison figure with patch-level visualization.
        
        Args:
            original_image: Original image
            patch_heatmap: Patch-colored heatmap
            patch_scores: Patch attendance scores
            image_h: Image height
            image_w: Image width
            grid_overlay: Optional image with grid overlay
            save_path: Path to save figure
            dpi: Figure DPI
            
        Returns:
            fig: Matplotlib figure
        """
        n_cols = 3
        if grid_overlay is not None:
            n_cols += 1
        if roi_contour_overlay is not None:
            n_cols += 1
        fig, axes = plt.subplots(1, n_cols, figsize=(5*n_cols, 5), dpi=dpi)
        
        axes = np.ravel(axes)
        
        # Original image
        axes[0].imshow(cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB))
        axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Patch score heatmap (colormap view)
        scores_min = patch_scores.min()
        scores_max = patch_scores.max()
        if scores_max > scores_min:
            scores_norm = (patch_scores - scores_min) / (scores_max - scores_min)
        else:
            scores_norm = patch_scores
        
        im = axes[1].imshow(scores_norm, cmap=self.colormap, interpolation='nearest')
        axes[1].set_title('Patch Scores (Grid View)', fontsize=12, fontweight='bold')
        axes[1].axis('off')
        cbar = plt.colorbar(im, ax=axes[1], fraction=0.046)
        cbar.set_label('Score', rotation=270, labelpad=15)
        
        # Patch-colored heatmap overlay
        axes[2].imshow(cv2.cvtColor(patch_heatmap, cv2.COLOR_BGR2RGB))
        axes[2].set_title('Patch Heatmap Overlay', fontsize=12, fontweight='bold')
        axes[2].axis('off')
        
        col_idx = 3
        if grid_overlay is not None:
            axes[col_idx].imshow(cv2.cvtColor(grid_overlay, cv2.COLOR_BGR2RGB))
            axes[col_idx].set_title('Patch Grid', fontsize=12, fontweight='bold')
            axes[col_idx].axis('off')
            col_idx += 1
        if roi_contour_overlay is not None:
            axes[col_idx].imshow(cv2.cvtColor(roi_contour_overlay, cv2.COLOR_BGR2RGB))
            axes[col_idx].set_title('ROI Contour', fontsize=12, fontweight='bold')
            axes[col_idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=dpi, bbox_inches='tight', format='png')
        
        return fig
    
    def save_outputs(
        self,
        output_dir: Path,
        image_name: str,
        original_image: np.ndarray,
        patch_heatmap: np.ndarray,
        patch_scores: np.ndarray,
        image_h: int,
        image_w: int,
        grid_overlay: Optional[np.ndarray] = None,
        high_attention_overlay: Optional[np.ndarray] = None,
        roi_contour_overlay: Optional[np.ndarray] = None
    ) -> Dict[str, str]:
        """
        Save all patch-level visualization outputs.
        
        Args:
            output_dir: Output directory
            image_name: Base filename
            original_image: Original image
            patch_heatmap: Patch-colored heatmap
            patch_scores: Patch attention scores
            image_h: Image height
            image_w: Image width
            grid_overlay: Optional grid overlay image
            high_attention_overlay: Optional high-attention boxes image
            roi_contour_overlay: Optional ROI contour overlay image
            
        Returns:
            saved_files: Dictionary of output paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        saved_files = {}
        
        # Save patch heatmap
        heatmap_path = output_dir / f'{image_name}_patch_heatmap.png'
        cv2.imwrite(str(heatmap_path), patch_heatmap)
        saved_files['patch_heatmap'] = str(heatmap_path)
        
        # Save patch scores as colormap visualization
        scores_path = output_dir / f'{image_name}_patch_scores.png'
        scores_min = patch_scores.min()
        scores_max = patch_scores.max()
        if scores_max > scores_min:
            scores_norm = (patch_scores - scores_min) / (scores_max - scores_min)
        else:
            scores_norm = patch_scores
        
        scores_colored = (plt.cm.get_cmap(self.colormap)(scores_norm)[:, :, :3] * 255).astype(np.uint8)
        scores_bgr = cv2.cvtColor(scores_colored, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(scores_path), scores_bgr)
        saved_files['patch_scores'] = str(scores_path)
        
        # Save grid overlay if provided
        if grid_overlay is not None:
            grid_path = output_dir / f'{image_name}_patch_grid.png'
            cv2.imwrite(str(grid_path), grid_overlay)
            saved_files['patch_grid'] = str(grid_path)
        
        # Save high-attention overlay if provided
        if high_attention_overlay is not None:
            attention_path = output_dir / f'{image_name}_high_attention.png'
            cv2.imwrite(str(attention_path), high_attention_overlay)
            saved_files['high_attention'] = str(attention_path)
        
        # Save ROI contour overlay if provided
        if roi_contour_overlay is not None:
            contour_path = output_dir / f'{image_name}_roi_contour.png'
            cv2.imwrite(str(contour_path), roi_contour_overlay)
            saved_files['roi_contour'] = str(contour_path)
        
        # Create and save comparison figure
        comparison_path = output_dir / f'{image_name}_combined_comparison.png'
        fig = self.create_comparison_figure(
            original_image,
            patch_heatmap,
            patch_scores,
            image_h,
            image_w,
            grid_overlay=grid_overlay,
            roi_contour_overlay=roi_contour_overlay,
            save_path=str(comparison_path)
        )
        plt.close(fig)
        saved_files['comparison'] = str(comparison_path)
        
        return saved_files


# Backwards compatibility - alias for old interface
class HeatmapGenerator(PatchHeatmapGenerator):
    """Alias for PatchHeatmapGenerator for backwards compatibility"""
    pass
