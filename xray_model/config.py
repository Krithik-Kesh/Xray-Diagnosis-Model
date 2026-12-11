"""Project paths and shared labels; independent of the current working directory."""
import os
import sys
from pathlib import Path

# PyInstaller keeps read-only bundled resources under _MEIPASS. Runtime caches
# belong in the user's profile, not beside a potentially read-only executable.
FROZEN = getattr(sys, "frozen", False)
ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
CACHE = (Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "XrayExplorer/cache"
         if FROZEN else ROOT / ".cache")
CLASSES = frozenset({"normal", "pneumonia", "tuberculosis"})
SPLITS = frozenset({"train", "val", "test"})
MANIFEST = ROOT / "data/splits/manifest_pixels.csv"
PREPARED = ROOT / "data/prepared_three_class"
RUNS = ROOT / "runs/classify"
PRETRAINED = ROOT / "models/pretrained/yolo26n-cls.pt"
# Keep the completed experiment as the default; never substitute smoke-test weights.
TRAINED_WEIGHTS = RUNS / "chest_xray_02ebf2b9/weights/best.pt"

def configure_runtime():
    # A packaged app must use its bundled dependencies, never invoke pip itself.
    if FROZEN:
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(CACHE / "ultralytics"))
    if not FROZEN:
        PRETRAINED.parent.mkdir(parents=True, exist_ok=True)
