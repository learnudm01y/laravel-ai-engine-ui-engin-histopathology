"""
Quick Test Script for TITAN + SAM GUI Application
==================================================
Tests all components without running the full GUI
"""

import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

def test_imports():
    """Test if all required packages are installed"""
    print("Testing imports...")
    
    try:
        import torch
        print(f"  ✅ PyTorch {torch.__version__}")
        print(f"     CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"     GPU: {torch.cuda.get_device_name(0)}")
    except ImportError as e:
        print(f"  ❌ PyTorch: {e}")
        return False
    
    try:
        import PyQt5
        print(f"  ✅ PyQt5")
    except ImportError as e:
        print(f"  ❌ PyQt5: {e}")
        return False
    
    try:
        from transformers import AutoModel
        print(f"  ✅ Transformers")
    except ImportError as e:
        print(f"  ❌ Transformers: {e}")
        return False
    
    try:
        import cv2
        print(f"  ✅ OpenCV")
    except ImportError as e:
        print(f"  ❌ OpenCV: {e}")
        return False
    
    try:
        from PIL import Image
        print(f"  ✅ Pillow")
    except ImportError as e:
        print(f"  ❌ Pillow: {e}")
        return False
    
    try:
        import numpy as np
        print(f"  ✅ NumPy {np.__version__}")
    except ImportError as e:
        print(f"  ❌ NumPy: {e}")
        return False
    
    try:
        import yaml
        print(f"  ✅ PyYAML")
    except ImportError as e:
        print(f"  ❌ PyYAML: {e}")
        return False
    
    # Optional: OpenSlide
    try:
        import openslide
        print(f"  ✅ OpenSlide")
    except ImportError:
        print(f"  ⚠️  OpenSlide not available (.svs support disabled)")
    
    # Optional: SAM
    try:
        from segment_anything import sam_model_registry
        print(f"  ✅ Segment Anything")
    except ImportError:
        print(f"  ⚠️  SAM not installed (will auto-install on first run)")
    
    return True


def test_file_structure():
    """Test if all required files exist"""
    print("\nTesting file structure...")
    
    required_files = {
        "gui_app/main_app.py": "Main application",
        "gui_app/wsi_viewer.py": "WSI viewer",
        "gui_app/__init__.py": "Package init",
        "scripts/titan_sam_diagnosis.py": "TITAN+SAM engine",
        "datasets/config_tcga-ot.yaml": "Disease config",
        "requirements_gui.txt": "GUI requirements",
        "build_exe.py": "Build script",
    }
    
    all_exist = True
    for file_path, description in required_files.items():
        full_path = Path(__file__).parent.parent / file_path
        if full_path.exists():
            print(f"  ✅ {description}: {file_path}")
        else:
            print(f"  ❌ Missing: {file_path}")
            all_exist = False
    
    return all_exist


def test_titan_model():
    """Test TITAN model loading"""
    print("\nTesting TITAN model...")
    
    try:
        from transformers import AutoModel
        import torch
        
        print("  Loading TITAN model (this may take a minute)...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModel.from_pretrained('MahmoodLab/TITAN', trust_remote_code=True)
        model = model.to(device)
        
        print(f"  ✅ TITAN model loaded successfully on {device}")
        
        # Test CONCH encoder
        conch, transform = model.return_conch()
        print(f"  ✅ CONCH encoder ready")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Error loading TITAN: {e}")
        return False


def test_gui_components():
    """Test GUI components can be imported"""
    print("\nTesting GUI components...")
    
    try:
        from gui_app.main_app import MainWindow, DiagnosisPanel, MedicalImageViewer
        print(f"  ✅ Main application components")
    except Exception as e:
        print(f"  ❌ Error importing main_app: {e}")
        return False
    
    try:
        from gui_app.wsi_viewer import WSIViewer, WSIGraphicsView
        print(f"  ✅ WSI viewer components")
    except Exception as e:
        print(f"  ❌ Error importing wsi_viewer: {e}")
        return False
    
    return True


def main():
    """Run all tests"""
    print("=" * 70)
    print("  TITAN + SAM GUI Application Test Suite")
    print("=" * 70)
    print()
    
    results = {
        "Imports": test_imports(),
        "File Structure": test_file_structure(),
        "GUI Components": test_gui_components(),
    }
    
    # Optional: Test TITAN model (commented out to save time)
    # Uncomment the line below to test model loading
    # results["TITAN Model"] = test_titan_model()
    
    print("\n" + "=" * 70)
    print("  Test Results")
    print("=" * 70)
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {test_name}: {status}")
    
    all_passed = all(results.values())
    
    print("\n" + "=" * 70)
    if all_passed:
        print("  ✅ All tests passed! You can run the application.")
        print("  Run: python gui_app/main_app.py")
    else:
        print("  ❌ Some tests failed. Please fix the issues above.")
        print("  Run: pip install -r requirements_gui.txt")
    print("=" * 70)
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
