"""Check dispatch and project paths after splitting the CLI into a package."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from xray_model import cli
from xray_model.config import MANIFEST, PREPARED, PRETRAINED, ROOT


class CliTests(unittest.TestCase):
    def test_app_command_opens_native_application(self):
        with patch("xray_model.desktop.application.run_application") as run, patch.object(sys, "argv", ["xray.py", "app"]):
            cli.main()
        self.assertEqual(run.call_args.kwargs["port"], 0)

    def test_training_dispatch_uses_project_defaults_outside_project(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as temporary:
            try:
                os.chdir(temporary)
                with patch.object(cli, "train") as train, patch.object(sys, "argv", ["xray.py", "train"]):
                    cli.main()
                args = train.call_args.args[0]
                self.assertEqual(Path(args.data), PREPARED)
                self.assertEqual(Path(args.model), PRETRAINED)
                self.assertEqual(args.epochs, 50)
            finally:
                os.chdir(previous)

    def test_preparation_dispatch_uses_active_manifest(self):
        with patch.object(cli, "prepare") as prepare, patch.object(sys, "argv", ["xray.py", "prepare"]):
            cli.main()
        self.assertEqual(Path(prepare.call_args.args[0].manifest), MANIFEST)

    def test_legacy_entrypoint_runs_outside_project(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run([sys.executable, str(ROOT / "xray.py"), "--help"],
                                    cwd=temporary, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("evaluate", result.stdout)

    def test_cli_import_does_not_load_model_dependencies(self):
        result = subprocess.run(
            [sys.executable, "-c", "import sys; import xray_model.cli; assert 'torch' not in sys.modules"],
            cwd=ROOT, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
