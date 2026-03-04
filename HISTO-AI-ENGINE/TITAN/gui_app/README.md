# GUI Application Package

## Overview

This package contains the desktop GUI application for TITAN + SAM medical diagnosis.

## Files

- **`main_app.py`** - Main application entry point
- **`wsi_viewer.py`** - Whole Slide Image viewer widget
- **`test_gui.py`** - Test suite and diagnostics
- **`__init__.py`** - Package initialization

## Quick Start

### Run Application

```bash
# From TITAN root directory
python gui_app/main_app.py
```

### Test Installation

```bash
python gui_app/test_gui.py
```

## Usage

```python
from gui_app.main_app import MainWindow
from PyQt5.QtWidgets import QApplication
import sys

app = QApplication(sys.argv)
window = MainWindow()
window.show()
sys.exit(app.exec_())
```

## Components

### MainWindow
Main application window with:
- Control panel (Load, Diagnose, Save buttons)
- Image viewer (Original and Results tabs)
- Diagnosis panel (Shows predictions and confidence)
- Progress indicators

### MedicalImageViewer
Display widget for medical images with:
- Zoom and pan support
- Image display from numpy arrays
- Clear/reset functionality

### DiagnosisPanel
Results display panel showing:
- Predicted disease
- Confidence scores
- Top 5 predictions with bars
- Segmentation statistics

### WSIViewer
Interactive viewer for Whole Slide Images:
- Multi-level pyramid support
- Zoom controls (wheel, buttons)
- Pan with drag
- WSI (.svs) file support via OpenSlide

## Dependencies

See `../requirements_gui.txt` for full list:
- PyQt5 (GUI framework)
- PyTorch (Model backend)
- OpenCV (Image processing)
- NumPy (Array operations)
- Pillow (Image I/O)

## Documentation

See parent directory for complete documentation:
- `../QUICK_START_GUI.md` - Quick start guide
- `../GUI_README.md` - Complete README
- `../GUI_APPLICATION_GUIDE.md` - Developer guide
- `../DOCUMENTATION_INDEX.md` - Full documentation index

## Development

### Adding New Features

1. Create new widget in this directory
2. Import in `main_app.py`
3. Add to layout
4. Connect signals/slots

### Modifying Styles

Edit `main_app.py` → `apply_styles()` method

### Custom Viewers

Extend `MedicalImageViewer` or `WSIViewer` classes

## Testing

```bash
# Run all tests
python test_gui.py

# Individual tests
python -c "from main_app import MainWindow; print('OK')"
```

## Troubleshooting

### ImportError: No module named PyQt5
```bash
pip install PyQt5
```

### ImportError: Cannot import TITAN
```bash
# Ensure you're in the TITAN root directory
cd ..
python gui_app/main_app.py
```

### Application won't start
```bash
# Check dependencies
python test_gui.py
```

## License

See parent directory LICENSE file.
