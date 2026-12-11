"""Validate source metadata, patient/group separation, and image identity."""
import csv
import hashlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .config import CLASSES, SPLITS


def read_manifest(path):
    """Validate all records before writing anything; keep patients and duplicates together."""
    from PIL import Image, ImageOps

    path = Path(path).resolve()
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"path", "label", "patient_id", "patient_id_status", "source", "split", "group_id", "sha256"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Manifest requires columns: {sorted(required)}")
        records = list(reader)
    if not records:
        raise ValueError("Manifest is empty")
    # Missing patient IDs remain missing. Connected group IDs still keep known
    # filename relatives and duplicates together without inventing patient identity.
    patients, groups, hashes, paths = {}, {}, {}, set()
    for line, row in enumerate(records, 2):
        row.update({key: row[key].strip() for key in required})
        if any(not row[key] for key in required - {"patient_id"}):
            raise ValueError(f"Line {line}: required values cannot be empty")
        if row["label"] not in CLASSES or row["split"] not in SPLITS:
            raise ValueError(f"Line {line}: unsupported label or split")
        image_path = (path.parent / row["path"]).resolve()
        if image_path in paths:
            raise ValueError(f"Line {line}: repeated image path: {image_path}")
        paths.add(image_path)
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            raise ValueError(f"Line {line}: convert images to PNG/JPEG first")
        if row["patient_id_status"] not in {"filename_inferred_unverified", "unavailable", "verified"}:
            raise ValueError(f"Line {line}: invalid patient_id_status")
        if bool(row["patient_id"]) != (row["patient_id_status"] != "unavailable"):
            raise ValueError(f"Line {line}: patient ID and status disagree")
        if groups.setdefault(row["group_id"], row["split"]) != row["split"]:
            raise ValueError(f"Line {line}: connected group appears in multiple splits")
        patient = row["patient_id"]
        if patient and patients.setdefault(patient, row["split"]) != row["split"]:
            raise ValueError(f"Line {line}: patient appears in multiple splits")
        row["resolved_path"] = str(image_path)
    counts = Counter((row["split"], row["label"]) for row in records)
    missing = [(s, c) for s in sorted(SPLITS) for c in sorted(CLASSES) if not counts[s, c]]
    if missing:
        raise ValueError(f"Every split must include every class; missing: {missing}")

    def inspect(row):
        # File hashes detect edits after splitting; pixel hashes also catch the
        # same image re-encoded with different metadata or compression settings.
        image_path = Path(row["resolved_path"])
        with image_path.open("rb") as handle:
            actual_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual_hash.lower() != row["sha256"].lower():
            raise ValueError(f"Image changed since split audit: {image_path}")
        with Image.open(image_path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()

    with ThreadPoolExecutor(max_workers=4) as executor:
        # Bound decoding concurrency so large source X-rays do not exhaust memory.
        for index, (row, digest) in enumerate(zip(records, executor.map(inspect, records)), 1):
            previous = hashes.setdefault(digest, (row["split"], row["label"]))
            if previous != (row["split"], row["label"]):
                raise ValueError(f"Line {index + 1}: duplicate pixels cross splits or labels")
            row["pixel_sha256"] = digest
            if index % 500 == 0:
                print(f"Validated {index}/{len(records)} images", flush=True)
    return records

