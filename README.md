<div align="center">

<img src="docs/assets/readme-banner.svg" alt="X-ray Explorer | a local research workspace for chest X-ray classification" width="100%">

# X-ray Explorer

**A focused desktop workspace for exploring chest X-ray predictions.**

Upload an image. Inspect the prediction. Understand the model's output.

[Quick start](#quick-start) &nbsp; | &nbsp; [Results](#evaluation-results) &nbsp; | &nbsp; [Development](#development) &nbsp; | &nbsp; [Build for Windows](#build-for-windows) &nbsp; | &nbsp; [Architecture](#architecture)

</div>

---

X-ray Explorer brings a trained YOLO classifier into its own native desktop window.
It classifies chest X-rays as **normal**, **pneumonia**, or **tuberculosis**, with an
image preview and a complete breakdown of the model's scores. A packaged Windows
launcher includes the model and runtime, so the desktop build runs without a
separate Python installation.

| Desktop experience | Model | Internal test accuracy | Test set |
| :--- | :--- | :--- | :--- |
| Windows native application | YOLO26n classification | **97.61%** | **2,091 images** |

> **Research software.** Predictions are not medical diagnoses. Patient independence
> remains unverified, and the model has not been clinically validated.

## Highlights

- **A clear prediction workflow** - drag in a PNG or JPEG, preview it, and inspect all three class scores.
- **Local image processing** - uploads are handled in memory and are not saved by the app.
- **Full-image preprocessing** - aspect-preserving padding retains the complete image instead of cropping lung edges.
- **A self-contained Windows build** - the launcher opens the interface and loads the bundled trained checkpoint.
- **An auditable experiment** - split metadata, duplicate checks, training artifacts, and a per-class test report are retained locally.
- **A modular Python pipeline** - shared inference logic powers both the interface and command-line tools.

## Quick start

### Windows desktop

1. Open `dist/XrayExplorer/` in File Explorer.
2. Double-click **`XrayExplorer.exe`**.
3. The application opens in its own window, with the model ready to use.
4. Choose or drop an image, then select **Run prediction**.

The executable opens a dedicated application window using an embedded WebView2
renderer. It does not launch an external browser or console window. Close the
application window to stop both the interface and its local inference service.

**Share the entire `XrayExplorer` folder, including `_internal`.** The executable
is part of a folder bundle; copying only the `.exe` will not work. PyTorch and its
native libraries account for most of the bundle's size.

<details>
<summary><strong>Desktop launch options</strong></summary>

Check bundled assets and run a prediction through the local API:

```powershell
.\dist\XrayExplorer\XrayExplorer.exe --self-test path\to\xray.png
```

The self-test exits when complete. To test the actual native window, use
`--gui-self-test path/to/xray.png`. Add `--result-file result.json` to save diagnostic
results when running the windowed executable. Startup errors are recorded in
`%LOCALAPPDATA%/XrayExplorer/application.log`. Runtime caches are stored under
`%LOCALAPPDATA%/XrayExplorer/cache`; uploaded images are not stored there.

</details>

### Native application from source

Install the desktop window dependencies and launch the native application:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt
.\.venv\Scripts\python.exe desktop.py
```

The Windows build uses Microsoft Edge WebView2 Runtime. It is present on the tested
Windows 11 machine and must also be available on the destination computer.

The native application can also be opened through the project CLI:

```powershell
.\.venv\Scripts\python.exe -m xray_model app
```

**Image support:** PNG and JPEG | up to 12 MB | up to 20 megapixels.

## Evaluation results

The completed experiment trained for **50 epochs** and classified **2,041 of 2,091**
held-out test images correctly. These results describe the project's internal test
split, rather than performance on an independently collected clinical population.

| Class | Test images | Correct predictions | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Normal | 824 | 800 | 97.09% | 97.09% | 97.09% |
| Pneumonia | 641 | 624 | 97.65% | 97.35% | 97.50% |
| Tuberculosis | 626 | 617 | 98.25% | 98.56% | 98.41% |
| **Overall** | **2,091** | **2,041** | | | | | | |

There were **50 misclassifications**, including **17 pneumonia** and **7 tuberculosis**
images predicted as normal. Model scores are not calibrated probabilities of disease.
The classifier always chooses one of its three classes, even for unrelated images.

<details>
<summary><strong>Saved model and evaluation artifacts</strong></summary>

| Artifact | Local path |
| :--- | :--- |
| Best validation checkpoint | `runs/classify/chest_xray_02ebf2b9/weights/best.pt` |
| Final training checkpoint | `runs/classify/chest_xray_02ebf2b9/weights/last.pt` |
| Detailed test report | `runs/classify/test_evaluation/test_report.json` |
| Confusion matrix | `runs/classify/test_evaluation/confusion_matrix.png` |

These artifacts exist in the local workspace and are ignored by Git. They are not
included automatically when cloning the source repository. The desktop build bundles
the best checkpoint and recorded test summary; it does not bundle the datasets.

</details>

## Development

### Set up Python

The tested environment uses **Python 3.12** and **CPU PyTorch**. Run these commands
from the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
```

Select `.venv/Scripts/python.exe` as the interpreter in your editor.
`requirements.txt` declares direct dependencies; `requirements.lock.txt` records the
tested Windows CPU environment. A compatible CUDA-enabled PyTorch build is required
before selecting an NVIDIA GPU with `--device 0`.

### Predict an image

```powershell
.\.venv\Scripts\python.exe -m xray_model predict --weights runs/classify/chest_xray_02ebf2b9/weights/best.pt --image path/to/xray.png
```

### Evaluate the saved checkpoint

```powershell
.\.venv\Scripts\python.exe -m xray_model evaluate --weights runs/classify/chest_xray_02ebf2b9/weights/best.pt --device cpu
```

Evaluation explicitly uses the prepared **test** split and saves plots plus a JSON
report containing class-level precision, recall, specificity, and F1. Use validation
data to choose settings; repeated tuning against test results compromises the test set.

### Run the test suite

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

**24 tests passed** in the latest verification. Coverage includes split leakage,
changed files, decoded-image duplicates, image padding, metadata preservation,
CLI dispatch, native-window lifecycle and failure cleanup, packaged resource paths,
HTTP routes, and upload validation.
The API self-tests cover PNG and JPEG predictions. The native window also has an
automated upload-and-predict test that exercises the actual interface.

## Build for Windows

Install the build tooling in the project environment, then run PyInstaller:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-build.txt
.\.venv\Scripts\python.exe -m PyInstaller XrayExplorer.spec
```

**Output:** `dist/XrayExplorer/XrayExplorer.exe`

The spec bundles the interface, completed checkpoint, evaluation summary, Python
runtime, embedded window integration, and required native libraries. Building requires the trained checkpoint
and test report at the artifact paths above; training images are not required.
The desktop launcher is an inference application, while data preparation and training
remain available through the source CLI.

## Architecture

```text
xray-model/
|-- xray_model/            Model pipeline and application modules
|   |-- desktop/           Native application boundary
|   |   |-- application.py Lifecycle and dependency composition
|   |   |-- window.py      WebView2 presentation
|   |   |-- runtime.py     Windowed startup logging and error handling
|   |   `-- diagnostics.py Explicit API/window verification
|   `-- adapters/http.py   Internal UI-to-inference transport
|-- ui/                    HTML, CSS, and JavaScript used by the native window
|-- tests/                 Pipeline, CLI, upload, and desktop packaging tests
|-- scripts/               Dataset auditing and split maintenance
|-- docs/assets/           Documentation artwork
|-- examples/              Example manifest schema
|-- notebooks/             Original experimental notebook
|-- archive/               Preserved original starter
|-- models/                Pretrained weights (local)
|-- data/                  Images and split provenance (local)
|-- runs/                  Trained checkpoints and evaluation artifacts (local)
|-- desktop.py             Native application entry point
|-- XrayExplorer.spec      PyInstaller configuration
|-- requirements-desktop.txt
|-- xray.py                Compatible CLI entry point
`-- xray_transforms.py     Compatibility imports for older checkpoints
```

The native window is the only graphical launch mode. Desktop composition owns the
internal inference server's lifecycle and stops it when the window closes or fails
to initialize. The HTTP adapter does not own window startup; diagnostic automation
is separate from presentation and normal application flow.

The window and command-line prediction tool share the same predictor and preprocessing. Model imports
remain lazy, keeping data tools independent of PyTorch initialization. Default paths
resolve from the project or bundle location, rather than the current working directory.

## Dataset and training

The active manifest is **`data/splits/manifest_pixels.csv`**. It excludes `UNKNOWN`
and COVID-19 and assigns 13,959 images across three corrected splits.

| Class | Training | Validation | Test |
| :--- | ---: | ---: | ---: |
| Normal | 3,842 | 823 | 824 |
| Pneumonia | 2,991 | 641 | 641 |
| Tuberculosis | 2,949 | 622 | 626 |
| **Total** | **9,782** | **2,086** | **2,091** |

Known duplicates and source-scoped filename groups stay in one split. Preparation
rechecks file hashes and decoded pixels. Original metadata and repair records remain
in `data/splits/` and `data/audit/` for provenance.

**Patient identity remains a limitation:** filename-derived IDs are unverified, and
7,303 images have no identifiable patient ID. Near-duplicates, unnamed patient overlap,
and differences between data sources or patient populations may still affect results.

<details>
<summary><strong>Prepare data, run a smoke test, or retrain</strong></summary>

```powershell
.\.venv\Scripts\python.exe -m xray_model prepare
.\.venv\Scripts\python.exe -m xray_model smoke
.\.venv\Scripts\python.exe -m xray_model train --epochs 50 --device cpu
```

Preparation creates 320 x 320 padded PNGs under `data/prepared_three_class/`, following
the corrected manifest. Do not train directly from the original folders in `data/data/`;
those folders retain the older assignments. Existing prepared outputs are never
overwritten, and interrupted preparation remains under `.incomplete` for inspection.

The smoke test runs one epoch on 36 training and 18 validation images at 64 pixels.
It checks the pipeline and never loads test images. Use `--output data/smoke_next`
to choose a fresh output directory.

Full training uses batch size 16, seed 42, and early stopping with patience 15.
Flips, cropping, random scaling, color jitter, automatic augmentation, and erasing
are disabled. New runs preserve existing outputs by using incremented directories.

</details>

<details>
<summary><strong>Dataset maintenance tools</strong></summary>

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/audit-data.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/split-data.ps1
.\.venv\Scripts\python.exe scripts/repair-pixel-splits.py
```

Split generation and pixel repair refuse to overwrite existing outputs.
`examples/manifest.example.csv` illustrates the schema with placeholder records.
The notebook and archived starter are historical references; the active implementation
lives in `xray_model/`.

</details>

## License and acknowledgments

Project-authored source is provided under the [MIT License](LICENSE). Dependencies,
model weights, and datasets retain their respective licensing terms. Review the
Ultralytics and dataset terms before redistributing an application or model bundle.

- [Ultralytics YOLO classification](https://docs.ultralytics.com/tasks/classify/)
- [PyInstaller documentation](https://pyinstaller.org/en/stable/)
- [Source chest X-ray dataset](https://www.kaggle.com/datasets/rifatulmajumder23/combined-unknown-pneumonia-and-tuberculosis)

---

<div align="center">

**X-ray Explorer** &nbsp; | &nbsp; Local inference. Clear outputs. Traceable experiments.

</div>
