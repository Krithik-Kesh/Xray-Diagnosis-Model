"""Verify native app composition always shuts down its owned transport."""
import threading
import unittest
from unittest.mock import MagicMock, patch

from xray_model.desktop import application


class DesktopLifecycleTests(unittest.TestCase):
    def make_server(self):
        stopped = threading.Event()
        server = MagicMock(server_port=8765)
        server.serve_forever.side_effect = lambda: stopped.wait(5)
        server.shutdown.side_effect = stopped.set
        return server

    def test_closing_window_stops_service(self):
        server = self.make_server()
        with patch.object(application, "create_server", return_value=server), patch.object(application, "open_window", return_value={}) as window:
            application.run_application()
        window.assert_called_once_with("http://127.0.0.1:8765", None)
        server.shutdown.assert_called_once()
        server.server_close.assert_called_once()

    def test_window_startup_failure_stops_service(self):
        server = self.make_server()
        with patch.object(application, "create_server", return_value=server), patch.object(application, "open_window", side_effect=RuntimeError("window failed")):
            with self.assertRaisesRegex(RuntimeError, "window failed"):
                application.run_application()
        server.shutdown.assert_called_once()
        server.server_close.assert_called_once()

    def test_api_diagnostic_does_not_open_a_window(self):
        server = self.make_server()
        with patch.object(application, "create_server", return_value=server), patch.object(application, "open_window") as window, patch.object(application, "check_api", return_value={"self_test": "passed"}):
            result = application.run_application(api_test_image="example.png")
        self.assertEqual(result["self_test"], "passed")
        window.assert_not_called()
        server.shutdown.assert_called_once()
