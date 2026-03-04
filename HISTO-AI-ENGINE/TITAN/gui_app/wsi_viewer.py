"""
Advanced WSI (Whole Slide Image) Viewer
========================================
Interactive viewer for large pathology images with zoom, pan, and annotation support.
"""

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QSlider, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem,
    QToolBar, QAction
)
from PyQt5.QtCore import Qt, QRectF, QPointF, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage, QPainter, QPen, QColor, QTransform

import numpy as np
from PIL import Image
import cv2

try:
    import openslide
    HAS_OPENSLIDE = True
except ImportError:
    HAS_OPENSLIDE = False


class WSIGraphicsView(QGraphicsView):
    """Custom graphics view with zoom and pan support"""
    
    zoom_changed = pyqtSignal(float)
    
    def __init__(self):
        super().__init__()
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        self.setBackgroundBrush(QColor(53, 53, 53))
        self.setFrameShape(QGraphicsView.NoFrame)
        
        self.zoom_factor = 1.0
        self.min_zoom = 0.1
        self.max_zoom = 10.0
    
    def wheelEvent(self, event):
        """Handle mouse wheel for zooming"""
        # Get the position before scaling
        old_pos = self.mapToScene(event.pos())
        
        # Calculate zoom factor
        zoom_in_factor = 1.15
        zoom_out_factor = 1 / zoom_in_factor
        
        # Zoom
        if event.angleDelta().y() > 0:
            zoom_factor = zoom_in_factor
            self.zoom_factor *= zoom_factor
        else:
            zoom_factor = zoom_out_factor
            self.zoom_factor *= zoom_factor
        
        # Limit zoom
        if self.zoom_factor < self.min_zoom:
            self.zoom_factor = self.min_zoom
            return
        elif self.zoom_factor > self.max_zoom:
            self.zoom_factor = self.max_zoom
            return
        
        # Scale the view
        self.scale(zoom_factor, zoom_factor)
        
        # Get the position after scaling
        new_pos = self.mapToScene(event.pos())
        
        # Move scene to maintain position under cursor
        delta = new_pos - old_pos
        self.translate(delta.x(), delta.y())
        
        # Emit signal
        self.zoom_changed.emit(self.zoom_factor)
    
    def reset_zoom(self):
        """Reset zoom to 1:1"""
        self.resetTransform()
        self.zoom_factor = 1.0
        self.zoom_changed.emit(self.zoom_factor)
    
    def fit_in_view(self):
        """Fit entire image in view"""
        self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)
        # Calculate actual zoom factor
        transform = self.transform()
        self.zoom_factor = transform.m11()
        self.zoom_changed.emit(self.zoom_factor)


class WSIViewer(QWidget):
    """
    Whole Slide Image Viewer Widget
    Supports both regular images and .svs files with multi-level pyramids
    """
    
    def __init__(self):
        super().__init__()
        self.slide = None
        self.current_image = None
        self.current_level = 0
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the user interface"""
        layout = QVBoxLayout()
        
        # Toolbar
        toolbar = self.create_toolbar()
        layout.addWidget(toolbar)
        
        # Graphics view
        self.scene = QGraphicsScene()
        self.view = WSIGraphicsView()
        self.view.setScene(self.scene)
        self.view.zoom_changed.connect(self.on_zoom_changed)
        layout.addWidget(self.view)
        
        # Bottom info panel
        info_layout = QHBoxLayout()
        
        # Zoom info
        self.zoom_label = QLabel("Zoom: 100%")
        info_layout.addWidget(self.zoom_label)
        
        # Image info
        self.info_label = QLabel("No image loaded")
        self.info_label.setStyleSheet("color: #7f8c8d;")
        info_layout.addWidget(self.info_label)
        
        info_layout.addStretch()
        
        # Coordinates
        self.coord_label = QLabel("Position: (0, 0)")
        info_layout.addWidget(self.coord_label)
        
        layout.addLayout(info_layout)
        
        self.setLayout(layout)
    
    def create_toolbar(self) -> QWidget:
        """Create toolbar with controls"""
        toolbar = QToolBar()
        toolbar.setMovable(False)
        
        # Zoom controls
        zoom_in_action = QAction("🔍 Zoom In", self)
        zoom_in_action.triggered.connect(self.zoom_in)
        toolbar.addAction(zoom_in_action)
        
        zoom_out_action = QAction("🔍 Zoom Out", self)
        zoom_out_action.triggered.connect(self.zoom_out)
        toolbar.addAction(zoom_out_action)
        
        reset_zoom_action = QAction("🔄 Reset", self)
        reset_zoom_action.triggered.connect(self.reset_view)
        toolbar.addAction(reset_zoom_action)
        
        fit_action = QAction("📐 Fit", self)
        fit_action.triggered.connect(self.fit_in_view)
        toolbar.addAction(fit_action)
        
        toolbar.addSeparator()
        
        # Level selection (for WSI)
        self.level_label = QLabel(" Level: 0 ")
        toolbar.addWidget(self.level_label)
        
        return toolbar
    
    def load_image(self, image_path: str):
        """Load an image (regular or WSI)"""
        try:
            # Try to open as WSI first
            if image_path.endswith('.svs') and HAS_OPENSLIDE:
                self.load_wsi(image_path)
            else:
                self.load_regular_image(image_path)
            
        except Exception as e:
            print(f"Error loading image: {e}")
    
    def load_wsi(self, wsi_path: str):
        """Load WSI file (.svs)"""
        if not HAS_OPENSLIDE:
            print("OpenSlide not available")
            return
        
        # Close previous slide
        if self.slide is not None:
            self.slide.close()
        
        # Open new slide
        self.slide = openslide.OpenSlide(wsi_path)
        self.current_level = 0
        
        # Get thumbnail for display
        level = min(2, self.slide.level_count - 1)
        dims = self.slide.level_dimensions[level]
        
        # Read region
        region = self.slide.read_region((0, 0), level, dims)
        region = region.convert('RGB')
        
        # Convert to numpy
        image_np = np.array(region)
        
        # Display
        self.display_numpy_image(image_np)
        
        # Update info
        self.info_label.setText(
            f"WSI: {dims[0]}x{dims[1]} | Levels: {self.slide.level_count} | "
            f"Level {level}"
        )
    
    def load_regular_image(self, image_path: str):
        """Load regular image file"""
        image = Image.open(image_path).convert('RGB')
        
        # Resize if too large
        max_size = 2048
        if max(image.size) > max_size:
            image.thumbnail((max_size, max_size), Image.LANCZOS)
        
        image_np = np.array(image)
        self.display_numpy_image(image_np)
        
        self.info_label.setText(f"Image: {image_np.shape[1]}x{image_np.shape[0]}")
    
    def display_numpy_image(self, image: np.ndarray):
        """Display a numpy array image"""
        self.current_image = image
        
        # Clear scene
        self.scene.clear()
        
        # Convert to QPixmap
        height, width = image.shape[:2]
        if len(image.shape) == 2:  # Grayscale
            bytes_per_line = width
            q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_Grayscale8)
        else:  # RGB
            bytes_per_line = 3 * width
            q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGB888)
        
        pixmap = QPixmap.fromImage(q_image)
        
        # Add to scene
        self.scene.addPixmap(pixmap)
        self.scene.setSceneRect(QRectF(pixmap.rect()))
        
        # Fit in view
        self.view.fit_in_view()
    
    def display_with_overlay(self, image: np.ndarray, mask: np.ndarray, color=(255, 0, 0), alpha=0.4):
        """Display image with overlay mask"""
        # Create overlay
        overlay = image.copy()
        overlay[mask > 0] = (overlay[mask > 0] * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)
        
        self.display_numpy_image(overlay)
    
    def zoom_in(self):
        """Zoom in"""
        self.view.scale(1.15, 1.15)
        self.view.zoom_factor *= 1.15
        self.view.zoom_changed.emit(self.view.zoom_factor)
    
    def zoom_out(self):
        """Zoom out"""
        self.view.scale(1/1.15, 1/1.15)
        self.view.zoom_factor /= 1.15
        self.view.zoom_changed.emit(self.view.zoom_factor)
    
    def reset_view(self):
        """Reset view to original"""
        self.view.reset_zoom()
    
    def fit_in_view(self):
        """Fit image in view"""
        self.view.fit_in_view()
    
    def on_zoom_changed(self, zoom: float):
        """Handle zoom change"""
        self.zoom_label.setText(f"Zoom: {zoom*100:.0f}%")
    
    def clear(self):
        """Clear the viewer"""
        self.scene.clear()
        self.current_image = None
        if self.slide is not None:
            self.slide.close()
            self.slide = None
        self.info_label.setText("No image loaded")
        self.zoom_label.setText("Zoom: 100%")
    
    def closeEvent(self, event):
        """Handle close event"""
        if self.slide is not None:
            self.slide.close()
        event.accept()


# Standalone test
if __name__ == "__main__":
    import sys
    from PyQt5.QtWidgets import QApplication
    
    app = QApplication(sys.argv)
    viewer = WSIViewer()
    viewer.setWindowTitle("WSI Viewer")
    viewer.resize(1200, 800)
    viewer.show()
    
    sys.exit(app.exec_())
