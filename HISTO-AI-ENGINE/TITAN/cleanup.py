"""
Cleanup Script for TITAN + SAM Project
=======================================
Removes build artifacts, cache files, and temporary data
"""

import os
import shutil
from pathlib import Path


def remove_directory(path: Path, description: str):
    """Remove directory if it exists"""
    if path.exists() and path.is_dir():
        try:
            shutil.rmtree(path)
            print(f"  ✅ Removed {description}: {path.name}")
            return True
        except Exception as e:
            print(f"  ❌ Failed to remove {description}: {e}")
            return False
    return False


def remove_file(path: Path, description: str):
    """Remove file if it exists"""
    if path.exists() and path.is_file():
        try:
            path.unlink()
            print(f"  ✅ Removed {description}: {path.name}")
            return True
        except Exception as e:
            print(f"  ❌ Failed to remove {description}: {e}")
            return False
    return False


def remove_pattern(root: Path, pattern: str, description: str):
    """Remove files matching pattern"""
    count = 0
    for path in root.rglob(pattern):
        if path.is_file():
            try:
                path.unlink()
                count += 1
            except:
                pass
        elif path.is_dir():
            try:
                shutil.rmtree(path)
                count += 1
            except:
                pass
    
    if count > 0:
        print(f"  ✅ Removed {count} {description}")
    return count


def main():
    """Main cleanup process"""
    print("=" * 70)
    print("  TITAN + SAM Cleanup")
    print("=" * 70)
    print()
    
    root_dir = Path(__file__).parent
    
    # Build artifacts
    print("Cleaning build artifacts...")
    remove_directory(root_dir / "build", "build directory")
    remove_directory(root_dir / "dist", "distribution directory")
    remove_file(root_dir / "TITAN_SAM_Diagnosis.spec", "PyInstaller spec")
    print()
    
    # Python cache
    print("Cleaning Python cache...")
    remove_pattern(root_dir, "__pycache__", "__pycache__ directories")
    remove_pattern(root_dir, "*.pyc", ".pyc files")
    remove_pattern(root_dir, "*.pyo", ".pyo files")
    print()
    
    # Egg info
    print("Cleaning egg-info...")
    remove_directory(root_dir / "titan.egg-info", "egg-info directory")
    print()
    
    # Log files
    print("Cleaning logs and temp files...")
    remove_pattern(root_dir, "*.log", "log files")
    remove_pattern(root_dir, "*.tmp", "temp files")
    remove_pattern(root_dir, ".DS_Store", "macOS metadata")
    print()
    
    # Output directories (optional - comment out if you want to keep results)
    print("Cleaning output directories...")
    # remove_directory(root_dir / "titan_sam_results", "SAM results")
    # remove_directory(root_dir / "titan_enhanced_output", "enhanced output")
    # remove_directory(root_dir / "zeroshot_diagnosis", "zero-shot diagnosis")
    print("  ℹ️  Keeping result directories (comment out lines in script to remove)")
    print()
    
    # Test outputs
    print("Cleaning test outputs...")
    remove_file(root_dir / "model_debug_output.txt", "debug output")
    remove_file(root_dir / "model_analysis_report.json", "analysis report")
    remove_file(root_dir / "titan_test_result.png", "test result")
    print()
    
    print("=" * 70)
    print("  Cleanup Complete!")
    print("=" * 70)
    print()
    print("What was cleaned:")
    print("  ✓ Build artifacts (build/, dist/)")
    print("  ✓ Python cache (__pycache__, *.pyc)")
    print("  ✓ Log files (*.log)")
    print("  ✓ Temporary files (*.tmp)")
    print("  ✓ Package metadata (egg-info)")
    print()
    print("What was kept:")
    print("  ✓ Model weights (weights/)")
    print("  ✓ Datasets (datasets/)")
    print("  ✓ Result directories")
    print("  ✓ Source code")
    print("=" * 70)


if __name__ == "__main__":
    main()
