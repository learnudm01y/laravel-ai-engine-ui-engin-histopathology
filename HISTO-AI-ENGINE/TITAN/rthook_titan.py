"""
PyInstaller runtime hook — runs BEFORE the app starts, inside the frozen EXE.
Fixes Qt platform plugin path and enables HiDPI before QApplication is created.
"""
import os
import sys

# ── Fix Qt plugin search path ─────────────────────────────────────────────
# In a frozen (PyInstaller) context sys._MEIPASS is the temp extraction dir.
# Qt needs to know where its 'platforms', 'styles', 'imageformats' folders are.
if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
    meipass = sys._MEIPASS
    # PyQt5 bundles plugins next to its package directory
    qt_plugin_path = os.path.join(meipass, "PyQt5", "Qt5", "plugins")
    if not os.path.isdir(qt_plugin_path):
        # Older PyInstaller layout
        qt_plugin_path = os.path.join(meipass, "PyQt5", "plugins")
    if os.path.isdir(qt_plugin_path):
        os.environ["QT_PLUGIN_PATH"] = qt_plugin_path
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = os.path.join(qt_plugin_path, "platforms")

    # Write a qt.conf next to the EXE so Qt can find its own directories
    exe_dir = os.path.dirname(sys.executable)
    qt_conf = os.path.join(exe_dir, "qt.conf")
    if not os.path.exists(qt_conf):
        try:
            with open(qt_conf, "w") as f:
                f.write("[Paths]\nPrefix = .\n")
        except OSError:
            pass

# ── Enable Per-Monitor HiDPI BEFORE QApplication is instantiated ──────────
# These env vars are read by Qt at startup; they work even if the manifest
# is not yet in effect (belt-and-suspenders approach).
os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
os.environ.setdefault("QT_SCALE_FACTOR_ROUNDING_POLICY", "PassThrough")
os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR",  "1")
