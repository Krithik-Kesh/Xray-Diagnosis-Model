# Chest X-ray classification

Research classifier for **normal, pneumonia, and tuberculosis** using Ultralytics YOLO.
The completed 50-epoch run achieved **97.61% accuracy on 2,091 internal test images**.
Patient independence is not verified; these results do not establish clinical reliability.

## Project structure

```text
xray_model/             Active Python package
  config.py             Shared labels, project paths, runtime configuration
  cli.py                Command parsing and dispatch
  manifest.py           Metadata, identity and split checks
  preprocessing.py      Shared image padding
  dataset.py            Prepared dataset creation and checks
  training.py           Training and smoke tests
  evaluation.py         Held-out evaluation and reports
  inference.py          Single-image predictions
  transforms.py         Ultralytics dataset/trainer/validator adapters
scripts/                Dataset auditing and split maintenance tools
examples/               Illustrative manifest schema
notebooks/              Original experimental notebook
archive/                Original starter script, preserved unchanged
models/pretrained/      Downloaded pretrained YOLO checkpoint (ignored)
tests/                  Manifest, preprocessing, and CLI regression tests
data/                   Original images, split provenance, prepared images (ignored)
runs/                   Trained weights, reports, and launch logs (ignored)
xray.py                 Thin compatibility entry point
xray_transforms.py      Compatibility imports for older checkpoints/code
```

The CLI delegates to focused modules. Data validation and preprocessing do not import
PyTorch; model dependencies load only for training, evaluation, and prediction.
Default paths resolve from the project directory. Explicit user paths remain relative
to the command's working directory. Historical data paths are retained so saved
manifests and trained-run records remain valid.

## Environment

Use Python 3.12 and select `.venv/Scripts/python.exe` in VS Code.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
```

`requirements.txt` declares the direct dependencies; `requirements.lock.txt` records
the tested Windows CPU environment. The installed PyTorch build is CPU-only.
The RTX 2070 needs compatible CUDA-enabled PyTorch before using `--device 0`.

## Use the trained model

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m xray_model predict --weights runs/classify/chest_xray_02ebf2b9/weights/best.pt --image path/to/xray.png
.\.venv\Scripts\python.exe -m xray_model evaluate --weights runs/classify/chest_xray_02ebf2b9/weights/best.pt --device cpu
```

`python xray.py ...` remains supported. Prediction pads the full image and uses the
checkpoint's training size. Scores are not calibrated clinical disease probabilities.
The model returns one of three classes even for unrelated images.

Existing artifacts:
- Best trained checkpoint: `runs/classify/chest_xray_02ebf2b9/weights/best.pt`
- Final checkpoint: `runs/classify/chest_xray_02ebf2b9/weights/last.pt`
- Test report: `runs/classify/test_evaluation/test_report.json`
- Confusion matrix: `runs/classify/test_evaluation/confusion_matrix.png`

The documented evaluation classified 2,041 of 2,091 images correctly. Class recall:
normal 97.09%, pneumonia 97.35%, tuberculosis 98.56%. There were 50 errors,
including 17 pneumonia and 7 tuberculosis images classified as normal.
The test set should not be repeatedly used to choose training settings.

## Prepare or retrain

The dataset is already prepared; preparation is only needed to recreate it.
Existing prepared outputs are never overwritten.

```powershell
.\.venv\Scripts\python.exe -m xray_model prepare
.\.venv\Scripts\python.exe -m xray_model smoke
.\.venv\Scripts\python.exe -m xray_model train --epochs 50 --device cpu
```

Preparation reads `data/splits/manifest_pixels.csv` and writes padded 320x320 PNGs to
`data/prepared_three_class`. It checks current file hashes, group separation, and
identical decoded pixels across splits. Metadata stays in the prepared audit.json.
A partial preparation is retained under `.incomplete` for inspection.

| Class | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| normal | 3842 | 823 | 824 |
| pneumonia | 2991 | 641 | 641 |
| tuberculosis | 2949 | 622 | 626 |
| Total | 9782 | 2086 | 2091 |

UNKNOWN and COVID-19 are excluded. Original images remain under `data/data`;
**do not train directly from those old split folders**. The corrected CSV is active.
Duplicate files and source-scoped filename hints are kept in one split. Patient IDs
are unverified where inferred, and unavailable for 7,303 images. Near-duplicates,
unnamed patient overlap, and source/population confounding remain limitations.
Original split metadata and repair reports remain in `data/splits` and `data/audit`.

A smoke test trains for one epoch using 36 training and 18 validation images at
64 pixels; it does not assess diagnostic performance. Its output can be regenerated.
Use `--output data/smoke_next` to choose a fresh smoke subset folder. Full training
uses batch 16, seed 42, and early stopping patience 15. Flips, cropping, random
scaling, color jitter, automatic augmentation, and erasing are disabled. New runs
use fresh output directories; existing trained checkpoints are preserved.

Dataset maintenance tools, used to produce the saved provenance:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/audit-data.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/split-data.ps1
.\.venv\Scripts\python.exe scripts/repair-pixel-splits.py
```

Split generation/repair refuse to overwrite existing outputs. The example manifest
in `examples/manifest.example.csv` illustrates the schema; its paths and hashes are
placeholders. The notebook in `notebooks/` and starter in `archive/` are historical
references, not the current pipeline.

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests exercise patient/group leakage, changed files, decoded duplicates, padding,
preparation metadata, CLI routing, and working-directory-independent defaults.
Checkpoint loading and inference are also checked during architecture changes.
The original completed run and test report are retained; refactoring does not retrain.

Keep image data and patient metadata private. Data, environments, caches, model
weights, and runs are ignored by Git. Review source dataset and Ultralytics licenses
before distributing the project.

References:
- https://docs.ultralytics.com/tasks/classify/
- https://www.kaggle.com/datasets/rifatulmajumder23/combined-unknown-pneumonia-and-tuberculosis
