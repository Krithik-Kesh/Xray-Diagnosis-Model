"""Single-image predictions with matching preprocessing."""
import json

from .config import CLASSES
from .preprocessing import square_image


def predict(args):
    from PIL import Image
    from ultralytics import YOLO

    model = YOLO(args.weights)
    if model.task != "classify" or set(model.names.values()) != CLASSES:
        raise ValueError("Weights must be a trained three-class chest X-ray classifier")
    # Match the stored training input size unless an explicit size is supplied.
    size = args.size or model.overrides.get("imgsz", 320)
    with Image.open(args.image) as image:
        prepared = square_image(image, size)
    result = model.predict(prepared, imgsz=size, device=args.device, verbose=False)[0]
    scores = {result.names[i]: float(score) for i, score in enumerate(result.probs.data.cpu())}
    print(json.dumps({"research_only": True, "predicted_class": max(scores, key=scores.get),
                      "scores": scores, "note": "Scores are not calibrated disease probabilities."}, indent=2))

