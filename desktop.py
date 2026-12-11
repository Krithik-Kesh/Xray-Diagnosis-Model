"""Windows executable entry point: launch the local UI and open its browser tab."""
import argparse
import json
import multiprocessing
import threading
import webbrowser
from urllib.request import Request, urlopen


def main():
    parser = argparse.ArgumentParser(description="X-ray Explorer desktop launcher")
    parser.add_argument("--port", type=int, default=0, help="0 selects an available local port")
    parser.add_argument("--no-browser", action="store_true", help="Print the URL without opening a browser")
    parser.add_argument("--self-test", metavar="IMAGE", help="Check the bundled UI and prediction API, then exit")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    # Import after freeze_support so PyInstaller's worker processes do not launch
    # another browser/server while Torch initializes its multiprocessing support.
    from pathlib import Path
    from xray_model.config import configure_runtime, TRAINED_WEIGHTS
    from xray_model.web import create_server

    configure_runtime()
    print("Loading X-ray Explorer...", flush=True)
    server = create_server(TRAINED_WEIGHTS, port=args.port)
    url = f"http://127.0.0.1:{server.server_port}"
    if args.self_test:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urlopen(url, timeout=10) as response:
                assert b"X-ray Explorer" in response.read()
            with urlopen(url + "/api/status", timeout=10) as response:
                status = json.load(response)
                assert status["ready"] and status["evaluation"]["images"] == 2091
            request = Request(url + "/api/predict", data=Path(args.self_test).read_bytes(),
                              headers={"Content-Type": "image/png"})
            with urlopen(request, timeout=60) as response:
                result = json.load(response)
            assert set(result["scores"]) == {"normal", "pneumonia", "tuberculosis"}
            print(json.dumps({"self_test": "passed", "predicted_class": result["predicted_class"], "scores": result["scores"]}), flush=True)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
        return

    print(f"Open {url}\nKeep this window open. Press Ctrl+C to stop.", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
