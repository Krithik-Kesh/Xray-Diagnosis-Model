"""Resource paths must work both in source and read-only frozen app bundles."""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from xray_model.config import ROOT


class PackagingTests(unittest.TestCase):
    def test_desktop_uses_embedded_window(self):
        from xray_model.desktop import window
        webview = MagicMock()
        with patch.dict(sys.modules, {"webview": webview}):
            window.open_window("http://127.0.0.1:8765")
        args, kwargs = webview.create_window.call_args
        self.assertEqual(args, ("X-ray Explorer", "http://127.0.0.1:8765"))
        self.assertEqual(kwargs["min_size"], (840, 640))
        webview.start.assert_called_once_with(None, gui="edgechromium", private_mode=True)

    def test_frozen_assets_and_writable_caches_are_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            code = '''
import os, sys
from pathlib import Path
root = Path(sys.argv[1])
sys.frozen = True
sys._MEIPASS = str(root / "bundle")
os.environ["LOCALAPPDATA"] = str(root / "profile")
from xray_model import config
config.configure_runtime()
assert config.ROOT == root / "bundle"
assert config.CACHE == root / "profile/XrayExplorer/cache"
assert config.TRAINED_WEIGHTS.is_relative_to(config.ROOT)
assert not config.PRETRAINED.parent.exists()
assert os.environ["YOLO_AUTOINSTALL"] == "false"
'''
            result = subprocess.run([sys.executable, "-c", code, temporary], cwd=ROOT,
                                    capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_desktop_launcher_help_does_not_start_server(self):
        result = subprocess.run([sys.executable, str(ROOT / "desktop.py"), "--help"],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--gui-self-test", result.stdout)
        self.assertNotIn("--headless", result.stdout)
