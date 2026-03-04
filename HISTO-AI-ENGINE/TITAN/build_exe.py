"""
Build Script for TITAN + SAM Medical Diagnosis EXE
===================================================
This script builds a standalone Windows executable using PyInstaller.
"""

import os
import sys
import shutil
from pathlib import Path
import PyInstaller.__main__

# Configuration
APP_NAME = "TITAN_SAM_Diagnosis"
MAIN_SCRIPT = "gui_app/main_app.py"
ICON_FILE = None  # Set to icon path if available

# Paths
ROOT_DIR = Path(__file__).parent
BUILD_DIR = ROOT_DIR / "build"
DIST_DIR = ROOT_DIR / "dist"


def clean_build():
    """Clean previous build artifacts"""
    print("🧹 Cleaning previous build artifacts...")
    
    if BUILD_DIR.exists():
        shutil.rmtree(BUILD_DIR)
    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    
    # Remove spec file
    spec_file = ROOT_DIR / f"{APP_NAME}.spec"
    if spec_file.exists():
        spec_file.unlink()
    
    print("   ✅ Clean complete")


def build_exe():
    """Build the executable"""
    print(f"\n🔨 Building {APP_NAME}.exe...")
    
    # PyInstaller arguments
    args = [
        str(ROOT_DIR / MAIN_SCRIPT),
        '--name', APP_NAME,
        '--onefile',  # Single executable file
        '--windowed',  # No console window
        '--clean',
        
        # Add data files
        '--add-data', f'{ROOT_DIR / "datasets"};datasets',
        '--add-data', f'{ROOT_DIR / "weights"};weights',
        
        # Hidden imports
        '--hidden-import', 'torch',
        '--hidden-import', 'torchvision',
        '--hidden-import', 'transformers',
        '--hidden-import', 'PIL',
        '--hidden-import', 'cv2',
        '--hidden-import', 'numpy',
        '--hidden-import', 'openslide',
        '--hidden-import', 'segment_anything',
        '--hidden-import', 'PyQt5',
        '--hidden-import', 'yaml',
        '--hidden-import', 'timm',
        
        # Collect submodules
        '--collect-all', 'torch',
        '--collect-all', 'transformers',
        '--collect-all', 'timm',
        
        # Optimization
        '--noupx',  # Don't use UPX compression (can cause issues)
        
        # Output directory
        '--distpath', str(DIST_DIR),
        '--workpath', str(BUILD_DIR),
        '--specpath', str(ROOT_DIR),
    ]
    
    # Add icon if available
    if ICON_FILE and Path(ICON_FILE).exists():
        args.extend(['--icon', str(ICON_FILE)])
    
    # Run PyInstaller
    PyInstaller.__main__.run(args)
    
    print(f"\n✅ Build complete!")
    print(f"📦 Executable location: {DIST_DIR / (APP_NAME + '.exe')}")


def create_release_package():
    """Create a release package with readme and required files"""
    print("\n📦 Creating release package...")
    
    release_dir = DIST_DIR / f"{APP_NAME}_Release"
    release_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy executable
    exe_src = DIST_DIR / f"{APP_NAME}.exe"
    exe_dst = release_dir / f"{APP_NAME}.exe"
    if exe_src.exists():
        shutil.copy2(exe_src, exe_dst)
    
    # Copy necessary data files
    datasets_src = ROOT_DIR / "datasets" / "config_tcga-ot.yaml"
    datasets_dst = release_dir / "datasets"
    datasets_dst.mkdir(parents=True, exist_ok=True)
    if datasets_src.exists():
        shutil.copy2(datasets_src, datasets_dst / "config_tcga-ot.yaml")
    
    # Create README
    readme_content = f"""
TITAN + SAM Medical Diagnosis System
=====================================

Version: 1.0
Build Date: {str(Path(exe_src).stat().st_mtime) if exe_src.exists() else 'N/A'}

SYSTEM REQUIREMENTS
-------------------
- Windows 10/11 (64-bit)
- NVIDIA GPU with CUDA support (recommended)
- Minimum 8GB RAM (16GB+ recommended)
- 5GB free disk space

INSTALLATION
------------
1. Extract all files to a folder
2. Ensure you have NVIDIA GPU drivers installed
3. Run {APP_NAME}.exe

USAGE
-----
1. Click "Load Image" to select a pathology image (.png, .jpg, .tiff, .svs)
2. Click "Run Diagnosis" to analyze the image
3. View results in the diagnosis panel
4. Click "Save Results" to export the analysis

SUPPORTED FORMATS
-----------------
- Standard Images: PNG, JPG, JPEG, TIFF
- Whole Slide Images: SVS (requires OpenSlide)

FEATURES
--------
✓ Zero-shot disease classification using TITAN model
✓ Precise tumor segmentation using SAM model
✓ Interactive WSI viewer with zoom and pan
✓ Comprehensive diagnosis reports
✓ Export results in multiple formats

TROUBLESHOOTING
---------------
- If GPU is not detected, the application will fall back to CPU (slower)
- For large WSI files, processing may take several minutes
- Ensure sufficient disk space for temporary files

TECHNICAL DETAILS
-----------------
Models:
- TITAN: MahmoodLab/TITAN (Vision-Language Foundation Model)
- SAM: Segment Anything Model (vit_b)

Processing Pipeline:
1. Patch extraction from input image
2. Feature extraction using TITAN
3. Disease classification with confidence scores
4. ROI detection using attention maps
5. Precise segmentation using SAM
6. Visualization and report generation

LICENSE
-------
This software uses open-source models and libraries.
Please refer to individual model licenses for commercial use.

CONTACT
-------
For issues or questions, please contact the development team.

═══════════════════════════════════════════════════════════════
© {Path.cwd().parts[-1]} - Medical AI Diagnostics
═══════════════════════════════════════════════════════════════
"""
    
    readme_path = release_dir / "README.txt"
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(readme_content)
    
    print(f"   ✅ Release package created: {release_dir}")
    print(f"\n📋 Package contents:")
    print(f"   - {APP_NAME}.exe")
    print(f"   - datasets/config_tcga-ot.yaml")
    print(f"   - README.txt")


def main():
    """Main build process"""
    print("═" * 70)
    print(f"  BUILDING {APP_NAME}")
    print("═" * 70)
    
    # Step 1: Clean
    clean_build()
    
    # Step 2: Build EXE
    build_exe()
    
    # Step 3: Create release package
    create_release_package()
    
    print("\n" + "═" * 70)
    print("  BUILD COMPLETE!")
    print("═" * 70)
    print(f"\n📂 Distribution folder: {DIST_DIR}")
    print("\n💡 Next steps:")
    print("   1. Test the executable")
    print("   2. Ensure CUDA drivers are installed on target machine")
    print("   3. Distribute the release package")
    print("\n" + "═" * 70)


if __name__ == "__main__":
    main()
