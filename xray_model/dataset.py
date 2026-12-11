"""Materialize prepared datasets from checked split assignments."""
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import CLASSES, SPLITS
from .manifest import read_manifest
from .preprocessing import square_image


def prepare(args):
    from PIL import Image

    output = Path(args.output).resolve()
    if output.exists():
        raise ValueError("Output already exists; choose a new directory to avoid stale images")
    records = read_manifest(args.manifest)
    # Publish a prepared dataset only after every image and audit record is saved.
    # A failed/interrupted write remains visibly incomplete instead of trainable.
    staging = output.with_name(output.name + ".incomplete")
    if staging.exists():
        raise ValueError(f"Previous partial preparation exists: {staging}; inspect it or choose a new output")
    staging.mkdir(parents=True)
    def write_image(item):
        index, row = item
        destination = staging / row["split"] / row["label"] / f"{index:07d}.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(row["resolved_path"]) as image:
            square_image(image, args.size).save(destination)
        row["prepared_path"] = str(destination.relative_to(staging))
    with ThreadPoolExecutor(max_workers=4) as executor:
        for index, _ in enumerate(executor.map(write_image, enumerate(records)), 1):
            if index % 500 == 0:
                print(f"Prepared {index}/{len(records)} images", flush=True)
    # This local audit contains paths and patient IDs: do not publish it.
    (staging / "audit.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (staging / "preprocessing.json").write_text(json.dumps({"size": args.size, "classes": sorted(CLASSES)}), encoding="utf-8")
    shutil.copy2(args.manifest, staging / "source_manifest.csv")
    staging.rename(output)
    print(f"Prepared {len(records)} images in {output}")



def dataset_size(data):
    data = Path(data).resolve()
    if not (data / "audit.json").is_file():
        raise ValueError("Use the prepare command before training or evaluation")
    config = json.loads((data / "preprocessing.json").read_text())
    if set(config.get("classes", [])) != CLASSES:
        raise ValueError("Prepared data must contain exactly the three supported classes")
    for split in SPLITS:
        folders = {p.name for p in (data / split).iterdir() if p.is_dir()}
        if folders != CLASSES:
            raise ValueError(f"Unexpected class folders in {split}: {folders}")
    return data, config["size"]

