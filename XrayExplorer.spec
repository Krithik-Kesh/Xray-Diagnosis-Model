# Build from the project root: python -m PyInstaller XrayExplorer.spec
from pathlib import Path
import os
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata, get_package_paths

root = Path(SPECPATH)
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ.setdefault("MPLCONFIGDIR", str(root / ".cache/build-matplotlib"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(root / ".cache/build-ultralytics"))
checkpoint = root / "runs/classify/chest_xray_02ebf2b9/weights/best.pt"
report = root / "runs/classify/test_evaluation/test_report.json"
if not checkpoint.is_file() or not report.is_file():
    raise FileNotFoundError("The completed model checkpoint and test report are required to build.")

datas = [
    (str(root / "ui"), "ui"),
    (str(checkpoint), "runs/classify/chest_xray_02ebf2b9/weights"),
    (str(report), "runs/classify/test_evaluation"),
    (str(root / "LICENSE"), "."),
]
datas += collect_data_files("ultralytics")
datas += copy_metadata("ultralytics")
datas += collect_data_files("webview")
# Ultralytics lazily imports model definitions; checkpoint loading needs them even
# when a static import scan cannot see those paths. Standard hooks handle Torch DLLs.
hiddenimports = collect_submodules("ultralytics", filter=lambda name: not name.startswith("ultralytics.trackers")) + [
    "xray_transforms", "xray_model.transforms", "webview.platforms.winforms", "webview.platforms.edgechromium",
]
# Newer torchvision wheels load *_stable.pyd through torch.ops rather than a
# Python import. Explicit collection handles those extensions and their DLLs.
vision_path = Path(get_package_paths("torchvision")[1])
binaries = collect_dynamic_libs("torchvision")
binaries += [(str(path), "torchvision") for path in vision_path.glob("*.pyd")]
a = Analysis([str(root / "desktop.py")], pathex=[str(root)], binaries=binaries, datas=datas,
             hiddenimports=hiddenimports, hookspath=[], hooksconfig={}, runtime_hooks=[],
             excludes=["IPython", "notebook", "pytest", "tensorboard", "tkinter"], noarchive=False)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="XrayExplorer",
          debug=False, bootloader_ignore_signals=False, strip=False, upx=False, console=False)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="XrayExplorer")
