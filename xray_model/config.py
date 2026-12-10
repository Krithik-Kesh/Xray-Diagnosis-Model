"""Project paths and shared labels; independent of the current working directory."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = frozenset({"normal", "pneumonia", "tuberculosis"})
SPLITS = frozenset({"train", "val", "test"})
MANIFEST = ROOT / "data/splits/manifest_pixels.csv"
PREPARED = ROOT / "data/prepared_three_class"
RUNS = ROOT / "runs/classify"
PRETRAINED = ROOT / "models/pretrained/yolo26n-cls.pt"

def configure_runtime():
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    PRETRAINED.parent.mkdir(parents=True, exist_ok=True)
