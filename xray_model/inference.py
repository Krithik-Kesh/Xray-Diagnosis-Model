"""Single-image predictions with matching preprocessing."""
import json
from pathlib import Path
from threading import Lock

from .config import CLASSES
from .preprocessing import square_image


class XrayPredictor:
    """Load once and share the same preprocessing between CLI and web requests."""

    def __init__(self, weights, device="cpu"):
        from ultralytics import YOLO

        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(f"Trained checkpoint not found: {weights}")
        self.model = YOLO(str(weights))
        if self.model.task != "classify" or set(self.model.names.values()) != CLASSES:
            raise ValueError("Weights must be a trained three-class chest X-ray classifier")
        self.device = device
        self.size = self.model.overrides.get("imgsz", 320)
        # The HTTP server handles concurrent requests; YOLO prediction state is shared.
        self.lock = Lock()

    def predict_image(self, image, size=None):
        size = size or self.size
        prepared = square_image(image, size)
        with self.lock:
            result = self.model.predict(prepared, imgsz=size, device=self.device, verbose=False)[0]
        scores = {result.names[i]: float(score) for i, score in enumerate(result.probs.data.cpu())}
        return {"research_only": True, "predicted_class": max(scores, key=scores.get),
                "scores": scores, "note": "Scores are not calibrated disease probabilities."}


def predict(args):
    from PIL import Image

    predictor = XrayPredictor(args.weights, args.device)
    with Image.open(args.image) as image:
        print(json.dumps(predictor.predict_image(image, args.size), indent=2))

