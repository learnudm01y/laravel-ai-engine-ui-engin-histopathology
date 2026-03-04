"""
TITAN + SAM Medical Diagnosis Application
==========================================
Desktop application for pathology image analysis using TITAN and SAM models.
"""

import sys
import os
from pathlib import Path
from typing import Optional, Dict
import json

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QProgressBar, QTabWidget,
    QTextEdit, QSplitter, QGroupBox, QScrollArea, QGridLayout
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QSize
from PyQt5.QtGui import QPixmap, QImage, QFont, QIcon

# Import optimized configuration
try:
    from titan_config import MODE_CONFIG, ACTIVE_MODE
    print(f"✅ Using optimized config mode: {ACTIVE_MODE}")
    TEMPERATURE = MODE_CONFIG['temperature']
    TOPK_RATIO = MODE_CONFIG['topk_ratio']
    MAX_PATCHES = MODE_CONFIG['max_patches']
except ImportError:
    print("⚠️ Using default config")
    TEMPERATURE = 0.3  # Optimized from 0.75
    TOPK_RATIO = 0.5   # Optimized from 0.35
    MAX_PATCHES = 200  # Optimized from 100

import cv2
import numpy as np
from PIL import Image

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import TITAN+SAM engine
from scripts.titan_sam_diagnosis import (
    TITANDiagnosisEngine,
    SAMSegmentationEngine,
    load_disease_config,
    parse_custom_head_classes
)


class DiagnosisWorker(QThread):
    """Background worker for running TITAN+SAM diagnosis"""
    
    progress = pyqtSignal(str)  # Progress message
    finished = pyqtSignal(dict)  # Results
    error = pyqtSignal(str)  # Error message
    
    def __init__(self, image_path: str, config: Dict):
        super().__init__()
        self.image_path = image_path
        self.config = config
        self.is_running = True
    
    def run(self):
        """Run diagnosis pipeline"""
        try:
            import torch
            
            # Initialize TITAN
            self.progress.emit("⚙️ Loading TITAN model...")
            device = "cuda" if torch.cuda.is_available() else "cpu"
            titan = TITANDiagnosisEngine(device=device)
            
            # Extract patches
            self.progress.emit(f"📸 Extracting patches from image (max {MAX_PATCHES})...")
            patches, coords, attention_scores = titan.extract_patches_with_attention(
                self.image_path,
                max_patches=MAX_PATCHES
            )
            
            # Diagnosis
            self.progress.emit(f"🔬 Running TITAN diagnosis (temp={TEMPERATURE}, topk={TOPK_RATIO})...")
            diagnosis = titan.diagnose_image(
                patches, 
                coords, 
                self.config,
                attention_scores=attention_scores,
                temperature=TEMPERATURE,
                topk_ratio=TOPK_RATIO
            )
            
            # ROI detection
            self.progress.emit("📍 Detecting regions of interest...")
            roi_hints = titan.get_roi_hints(coords, attention_scores, top_k=10)
            
            # Initialize SAM
            self.progress.emit("⚙️ Loading SAM model...")
            sam = SAMSegmentationEngine(
                model_type="vit_b",
                checkpoint_path=None,
                device=device
            )
            
            # Load image for SAM
            self.progress.emit("🎯 Running SAM segmentation...")
            try:
                import openslide
                if self.image_path.endswith('.svs'):
                    slide = openslide.OpenSlide(self.image_path)
                    level = min(3, slide.level_count - 1)
                    image_pil = slide.read_region((0, 0), level, slide.level_dimensions[level])
                    image_pil = image_pil.convert('RGB')
                    slide.close()
                    if max(image_pil.size) > 1024:
                        image_pil.thumbnail((1024, 1024), Image.LANCZOS)
                    image_np = np.array(image_pil)
                else:
                    image_pil = Image.open(self.image_path).convert('RGB')
                    if max(image_pil.size) > 1024:
                        image_pil.thumbnail((1024, 1024), Image.LANCZOS)
                    image_np = np.array(image_pil)
            except:
                image_pil = Image.open(self.image_path).convert('RGB')
                if max(image_pil.size) > 1024:
                    image_pil.thumbnail((1024, 1024), Image.LANCZOS)
                image_np = np.array(image_pil)
            
            # SAM segmentation
            mask, individual_masks = sam.segment_from_hints(image_np, roi_hints, use_boxes=True)
            
            # Create overlay visualization
            self.progress.emit("🎨 Creating visualization...")
            overlay = image_np.copy()
            overlay[mask] = (overlay[mask] * 0.6 + np.array([255, 0, 0]) * 0.4).astype(np.uint8)
            
            # Prepare results
            results = {
                "diagnosis": diagnosis,
                "image": image_np,
                "mask": mask,
                "overlay": overlay,
                "attention_scores": attention_scores,
                "coords": coords,
                "roi_hints": roi_hints,
                "segmentation_stats": {
                    "total_pixels": int(mask.sum()),
                    "coverage_percent": float(mask.sum() / mask.size * 100)
                }
            }
            
            self.progress.emit("✅ Diagnosis complete!")
            self.finished.emit(results)
            
        except Exception as e:
            self.error.emit(f"Error: {str(e)}")
    
    def stop(self):
        """Stop the worker"""
        self.is_running = False


class MedicalImageViewer(QWidget):
    """Widget for displaying medical images with zoom and pan"""
    
    def __init__(self):
        super().__init__()
        self.setup_ui()
        self.current_image = None
        
    def setup_ui(self):
        """Setup the UI"""
        layout = QVBoxLayout()
        
        # Image display
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 2px solid #ccc; background-color: #f0f0f0;")
        self.image_label.setMinimumSize(800, 600)
        
        # Scroll area
        scroll = QScrollArea()
        scroll.setWidget(self.image_label)
        scroll.setWidgetResizable(True)
        
        layout.addWidget(scroll)
        self.setLayout(layout)
    
    def display_image(self, image: np.ndarray):
        """Display a numpy image"""
        self.current_image = image
        
        # Convert to QImage
        if len(image.shape) == 2:  # Grayscale
            height, width = image.shape
            bytes_per_line = width
            q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_Grayscale8)
        else:  # RGB
            height, width, channels = image.shape
            bytes_per_line = 3 * width
            q_image = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGB888)
        
        # Display
        pixmap = QPixmap.fromImage(q_image)
        self.image_label.setPixmap(pixmap)
        self.image_label.resize(pixmap.size())
    
    def clear(self):
        """Clear the display"""
        self.current_image = None
        self.image_label.clear()


class DiagnosisPanel(QWidget):
    """Panel for displaying diagnosis results"""
    
    def __init__(self):
        super().__init__()
        self.setup_ui()
    
    def setup_ui(self):
        """Setup the UI"""
        layout = QVBoxLayout()
        
        # Title
        title = QLabel("Diagnosis Results")
        title.setFont(QFont("Arial", 16, QFont.Bold))
        title.setStyleSheet("color: #2c3e50; padding: 10px;")
        layout.addWidget(title)
        
        # Results area
        self.results_text = QTextEdit()
        self.results_text.setReadOnly(True)
        self.results_text.setFont(QFont("Courier", 10))
        self.results_text.setStyleSheet("""
            QTextEdit {
                background-color: #ffffff;
                border: 2px solid #3498db;
                border-radius: 5px;
                padding: 10px;
            }
        """)
        layout.addWidget(self.results_text)
        
        self.setLayout(layout)
    
    def display_results(self, diagnosis: Dict, segmentation_stats: Dict):
        """Display diagnosis results"""
        
        # Format results
        text = f"""
╔══════════════════════════════════════════════╗
║          TITAN + SAM DIAGNOSIS REPORT        ║
╚══════════════════════════════════════════════╝

🔬 PREDICTED DISEASE:
   {diagnosis['predicted_disease']}

📊 CONFIDENCE:
   {diagnosis['confidence']:.2f}%

🏆 TOP 5 PREDICTIONS:
"""
        
        for i, pred in enumerate(diagnosis['top_5'], 1):
            bar_length = int(pred['confidence'] / 2)
            bar = '█' * bar_length + '░' * (50 - bar_length)
            text += f"\n   {i}. {pred['disease']:20s} {pred['confidence']:6.2f}%\n      {bar}"
        
        text += f"""

📍 TUMOR SEGMENTATION:
   Segmented area: {segmentation_stats['total_pixels']:,} pixels
   Coverage: {segmentation_stats['coverage_percent']:.2f}%

════════════════════════════════════════════════
"""
        
        self.results_text.setPlainText(text)
    
    def clear(self):
        """Clear results"""
        self.results_text.clear()


class MainWindow(QMainWindow):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("TITAN + SAM Medical Diagnosis System")
        self.setGeometry(100, 100, 1600, 900)
        
        # Load disease config
        config_path = Path(__file__).parent.parent / "datasets" / "config_tcga-ot.yaml"
        if config_path.exists():
            self.disease_config = load_disease_config(str(config_path))
        else:
            self.disease_config = None
        
        self.worker = None
        self.current_results = None
        
        self.setup_ui()
        self.apply_styles()
    
    def setup_ui(self):
        """Setup the user interface"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QVBoxLayout()
        
        # Top control panel
        control_panel = self.create_control_panel()
        main_layout.addWidget(control_panel)
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.progress_bar.setTextVisible(True)
        main_layout.addWidget(self.progress_bar)
        
        # Status label
        self.status_label = QLabel("Ready. Please load an image to begin.")
        self.status_label.setStyleSheet("color: #7f8c8d; padding: 5px; font-size: 12px;")
        main_layout.addWidget(self.status_label)
        
        # Main content area (splitter)
        splitter = QSplitter(Qt.Horizontal)
        
        # Left side - Image viewers
        left_panel = self.create_image_panel()
        splitter.addWidget(left_panel)
        
        # Right side - Diagnosis panel
        self.diagnosis_panel = DiagnosisPanel()
        splitter.addWidget(self.diagnosis_panel)
        
        # Set splitter sizes (70% left, 30% right)
        splitter.setSizes([1120, 480])
        
        main_layout.addWidget(splitter)
        
        central_widget.setLayout(main_layout)
    
    def create_control_panel(self) -> QWidget:
        """Create top control panel"""
        panel = QGroupBox("Control Panel")
        layout = QHBoxLayout()
        
        # Load Image button
        self.load_btn = QPushButton("📁 Load Image")
        self.load_btn.setMinimumSize(150, 40)
        self.load_btn.clicked.connect(self.load_image)
        layout.addWidget(self.load_btn)
        
        # Run Diagnosis button
        self.diagnose_btn = QPushButton("🔬 Run Diagnosis")
        self.diagnose_btn.setMinimumSize(150, 40)
        self.diagnose_btn.setEnabled(False)
        self.diagnose_btn.clicked.connect(self.run_diagnosis)
        layout.addWidget(self.diagnose_btn)
        
        # Save Results button
        self.save_btn = QPushButton("💾 Save Results")
        self.save_btn.setMinimumSize(150, 40)
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self.save_results)
        layout.addWidget(self.save_btn)
        
        layout.addStretch()
        
        # Info label
        info_label = QLabel("TITAN + SAM v1.0")
        info_label.setStyleSheet("color: #95a5a6; font-size: 11px;")
        layout.addWidget(info_label)
        
        panel.setLayout(layout)
        return panel
    
    def create_image_panel(self) -> QWidget:
        """Create image viewing panel"""
        panel = QWidget()
        layout = QVBoxLayout()
        
        # Tab widget for different views
        self.tabs = QTabWidget()
        
        # Original image viewer
        self.original_viewer = MedicalImageViewer()
        self.tabs.addTab(self.original_viewer, "📄 Original Image")
        
        # Results visualization viewer
        self.results_viewer = MedicalImageViewer()
        self.tabs.addTab(self.results_viewer, "🎯 Analysis Results")
        
        layout.addWidget(self.tabs)
        panel.setLayout(layout)
        return panel
    
    def apply_styles(self):
        """Apply modern styling"""
        self.setStyleSheet("""
            QMainWindow {
                background-color: #ecf0f1;
            }
            QPushButton {
                background-color: #3498db;
                color: white;
                border: none;
                border-radius: 5px;
                padding: 8px;
                font-size: 13px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #2980b9;
            }
            QPushButton:pressed {
                background-color: #21618c;
            }
            QPushButton:disabled {
                background-color: #bdc3c7;
            }
            QGroupBox {
                font-weight: bold;
                border: 2px solid #bdc3c7;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
            QTabWidget::pane {
                border: 2px solid #bdc3c7;
                border-radius: 5px;
            }
            QTabBar::tab {
                background-color: #bdc3c7;
                padding: 8px 20px;
                margin-right: 2px;
                border-top-left-radius: 5px;
                border-top-right-radius: 5px;
            }
            QTabBar::tab:selected {
                background-color: #3498db;
                color: white;
            }
            QProgressBar {
                border: 2px solid #bdc3c7;
                border-radius: 5px;
                text-align: center;
            }
            QProgressBar::chunk {
                background-color: #2ecc71;
            }
        """)
    
    def load_image(self):
        """Load medical image"""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Medical Image",
            "",
            "Images (*.png *.jpg *.jpeg *.tif *.tiff *.svs);;All Files (*.*)"
        )
        
        if file_path:
            try:
                # Load and display image
                self.current_image_path = file_path
                
                # Load image
                if file_path.endswith('.svs'):
                    try:
                        import openslide
                        slide = openslide.OpenSlide(file_path)
                        # Get thumbnail
                        level = min(2, slide.level_count - 1)
                        thumbnail = slide.read_region((0, 0), level, slide.level_dimensions[level])
                        thumbnail = thumbnail.convert('RGB')
                        slide.close()
                        if max(thumbnail.size) > 1024:
                            thumbnail.thumbnail((1024, 1024), Image.LANCZOS)
                        image_np = np.array(thumbnail)
                    except:
                        self.status_label.setText("⚠️ OpenSlide not available for .svs files")
                        return
                else:
                    image = Image.open(file_path).convert('RGB')
                    if max(image.size) > 1024:
                        image.thumbnail((1024, 1024), Image.LANCZOS)
                    image_np = np.array(image)
                
                self.original_viewer.display_image(image_np)
                self.diagnose_btn.setEnabled(True)
                self.status_label.setText(f"✅ Loaded: {Path(file_path).name}")
                
            except Exception as e:
                self.status_label.setText(f"❌ Error loading image: {str(e)}")
    
    def run_diagnosis(self):
        """Run TITAN+SAM diagnosis"""
        if not hasattr(self, 'current_image_path'):
            return
        
        if self.disease_config is None:
            self.status_label.setText("❌ Disease configuration not found")
            return
        
        # Disable buttons
        self.load_btn.setEnabled(False)
        self.diagnose_btn.setEnabled(False)
        
        # Show progress
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)  # Indeterminate
        
        # Start worker
        self.worker = DiagnosisWorker(self.current_image_path, self.disease_config)
        self.worker.progress.connect(self.on_progress)
        self.worker.finished.connect(self.on_diagnosis_complete)
        self.worker.error.connect(self.on_error)
        self.worker.start()
    
    def on_progress(self, message: str):
        """Handle progress updates"""
        self.status_label.setText(message)
    
    def on_diagnosis_complete(self, results: Dict):
        """Handle diagnosis completion"""
        self.current_results = results
        
        # Hide progress
        self.progress_bar.setVisible(False)
        
        # Display results
        self.results_viewer.display_image(results['overlay'])
        self.diagnosis_panel.display_results(
            results['diagnosis'],
            results['segmentation_stats']
        )
        
        # Switch to results tab
        self.tabs.setCurrentIndex(1)
        
        # Re-enable buttons
        self.load_btn.setEnabled(True)
        self.diagnose_btn.setEnabled(True)
        self.save_btn.setEnabled(True)
        
        self.status_label.setText("✅ Diagnosis completed successfully!")
    
    def on_error(self, error_msg: str):
        """Handle errors"""
        self.progress_bar.setVisible(False)
        self.load_btn.setEnabled(True)
        self.diagnose_btn.setEnabled(True)
        self.status_label.setText(f"❌ {error_msg}")
    
    def save_results(self):
        """Save diagnosis results"""
        if self.current_results is None:
            return
        
        # Select save directory
        save_dir = QFileDialog.getExistingDirectory(
            self,
            "Select Save Directory"
        )
        
        if save_dir:
            try:
                save_path = Path(save_dir)
                
                # Save overlay image
                overlay_path = save_path / "diagnosis_overlay.png"
                Image.fromarray(self.current_results['overlay']).save(overlay_path)
                
                # Save mask
                mask_path = save_path / "tumor_mask.png"
                mask_img = (self.current_results['mask'] * 255).astype(np.uint8)
                Image.fromarray(mask_img).save(mask_path)
                
                # Save JSON results
                json_path = save_path / "diagnosis_results.json"
                json_data = {
                    "diagnosis": self.current_results['diagnosis'],
                    "segmentation_stats": self.current_results['segmentation_stats']
                }
                with open(json_path, 'w') as f:
                    json.dump(json_data, f, indent=2)
                
                self.status_label.setText(f"✅ Results saved to: {save_path}")
                
            except Exception as e:
                self.status_label.setText(f"❌ Error saving results: {str(e)}")


def main():
    """Main application entry point"""
    app = QApplication(sys.argv)
    app.setApplicationName("TITAN + SAM Medical Diagnosis")
    
    # Set application icon if available
    # app.setWindowIcon(QIcon("icon.png"))
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
