"""Full training and small pipeline smoke runs."""
import json
import shutil
from pathlib import Path

from .config import CLASSES, RUNS
from .dataset import dataset_size


def train(args):
    data, size = dataset_size(args.data)
    run_training(args, data, size)



def run_training(args, data, size):
    from ultralytics import YOLO
    from .transforms import FullImageTrainer

    model = YOLO(args.model)
    if model.task != "classify":
        raise ValueError("Choose a classification checkpoint ending in -cls.pt")
    # Use full-image transforms and validation-only checkpoint selection. The
    # held-out test split is evaluated separately after choosing training settings.
    model.train(
        trainer=FullImageTrainer, data=str(data), epochs=args.epochs, imgsz=size, batch=args.batch,
        device=args.device, workers=args.workers, seed=42, deterministic=True,
        project=str(RUNS), name=args.name, patience=15,
        fliplr=0.0, flipud=0.0, degrees=0.0, translate=0.0,
        scale=0.0, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        auto_augment=None, erasing=0.0,
    )



def smoke(args):
    """Exercise training on a small train/val subset; never read held-out test images."""
    data, _ = dataset_size(args.data)
    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError(f"Smoke subset exists: {output}; choose a new --output directory")
    records = json.loads((data / "audit.json").read_text())
    selected = []
    for split, limit in (("train", 12), ("val", 6)):
        # Sample distinct groups, not adjacent images of the same patient/duplicate.
        for label in sorted(CLASSES):
            seen = set()
            for row in records:
                if row["split"] != split or row["label"] != label or row["group_id"] in seen:
                    continue
                seen.add(row["group_id"])
                target = output / row["prepared_path"]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(data / row["prepared_path"], target)
                selected.append(row)
                if len(seen) == limit:
                    break
            if len(seen) < limit:
                raise ValueError(f"Not enough unique groups in {split}/{label} for smoke test")
    (output / "audit.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    args.epochs = 1
    run_training(args, output, 64)

