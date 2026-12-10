"""Held-out evaluation and a saved per-class report."""
import json
from pathlib import Path

from .config import CLASSES, RUNS
from .dataset import dataset_size


def evaluate(args):
    from ultralytics import YOLO
    from .transforms import FullImageValidator

    data, size = dataset_size(args.data)
    # Test is explicit, never used to choose training hyperparameters.
    model = YOLO(args.weights)
    if model.task != "classify" or set(model.names.values()) != CLASSES:
        raise ValueError("Weights must be a trained three-class chest X-ray classifier")
    def save_report(validator):
        # Ultralytics stores predicted classes in rows and true classes in columns.
        matrix = validator.confusion_matrix.matrix.astype(int).tolist()
        names = [validator.names[i] for i in range(len(validator.names))]
        total = sum(sum(row) for row in matrix)
        per_class = {}
        for i, label in enumerate(names):
            tp = matrix[i][i]
            support = sum(row[i] for row in matrix)
            predicted = sum(matrix[i])
            fn, fp = support - tp, predicted - tp
            tn = total - tp - fn - fp
            precision = tp / predicted if predicted else 0.0
            recall = tp / support if support else 0.0
            per_class[label] = {
                "support": support, "correct": tp, "precision": precision,
                "sensitivity_recall": recall,
                "specificity": tn / (tn + fp) if tn + fp else 0.0,
                "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            }
        report = {
            "split": "test", "data": str(data), "weights": str(Path(args.weights).resolve()),
            "images": total, "accuracy": sum(matrix[i][i] for i in range(len(names))) / total,
            "class_order": names, "matrix_orientation": "rows=predicted, columns=true",
            "confusion_matrix": matrix, "per_class": per_class,
            "limitations": "Internal test split; patient independence remains unverified. Not clinical validation.",
        }
        destination = validator.save_dir / "test_report.json"
        destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved test report: {destination}")
    model.add_callback("on_val_end", save_report)
    results = model.val(data=str(data), split="test", imgsz=size, device=args.device,
                        workers=0, plots=True, validator=FullImageValidator,
                        project=str(RUNS), name="test_evaluation")
    print(json.dumps(results.results_dict, indent=2))

