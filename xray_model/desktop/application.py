"""Compose the inference transport and native window; own their lifecycle."""
import argparse
import json
import threading
from pathlib import Path

from ..adapters.http import create_server
from ..config import TRAINED_WEIGHTS, configure_runtime
from .diagnostics import check_api
from .window import open_window


def run_application(weights=TRAINED_WEIGHTS, port=0, api_test_image=None, gui_test_image=None, result_file=None):
    configure_runtime()
    server = create_server(weights, port=port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        result = check_api(url, api_test_image) if api_test_image else open_window(url, gui_test_image)
        if result_file:
            target = Path(result_file)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(result, indent=2), encoding="utf-8")
        if result:
            print(json.dumps(result), flush=True)
        return result
    except Exception as error:
        if result_file:
            target = Path(result_file)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps({"status": "failed", "error": str(error)}), encoding="utf-8")
        raise
    finally:
        # The local service belongs to the window. Always stop it, including when
        # WebView2 initialization fails or a diagnostic raises an exception.
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def main(argv=None):
    parser = argparse.ArgumentParser(description="X-ray Explorer native desktop application")
    parser.add_argument("--weights", default=str(TRAINED_WEIGHTS))
    parser.add_argument("--port", type=int, default=0, help="0 selects an available internal port")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--self-test", metavar="IMAGE", help="Check the bundled UI/API, then exit")
    modes.add_argument("--gui-self-test", metavar="IMAGE", help="Check upload and prediction in the native window")
    parser.add_argument("--result-file", help="Write a diagnostic result as JSON")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    return run_application(args.weights, args.port, args.self_test, args.gui_self_test, args.result_file)
