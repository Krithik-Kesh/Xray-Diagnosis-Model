"""Loopback-only UI server; uploads are decoded in memory and never saved."""
import io
import json
import time
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from .config import ROOT, RUNS, FROZEN, TRAINED_WEIGHTS
from .inference import XrayPredictor

MAX_UPLOAD = 12 * 1024 * 1024
ASSETS = ROOT / "ui"


def create_server(weights, device="cpu", port=8765, predictor=None):
    # Loading once avoids reading the checkpoint for every uploaded image.
    predictor = predictor if predictor is not None else XrayPredictor(weights, device)
    evaluation = None
    report_path = RUNS / "test_evaluation/test_report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if Path(report["weights"]).resolve() == Path(weights).resolve() or (FROZEN and Path(weights).resolve() == TRAINED_WEIGHTS.resolve()):
            evaluation = {"accuracy": report["accuracy"], "images": report["images"]}

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, data, content_type="application/json; charset=utf-8"):
            body = json.dumps(data).encode() if isinstance(data, dict) else data
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' blob:; style-src 'self'; script-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/status":
                self.respond(200, {"ready": True, "device": device, "classes": ["normal", "pneumonia", "tuberculosis"],
                                   "evaluation": evaluation, "max_upload_bytes": MAX_UPLOAD})
                return
            # Explicit routes prevent exposing model files, data, or local paths.
            routes = {"/": ("index.html", "text/html; charset=utf-8"),
                      "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                      "/styles.css": ("styles.css", "text/css; charset=utf-8")}
            if path not in routes:
                self.respond(404, {"error": "Page not found."})
                return
            name, content_type = routes[path]
            self.respond(200, (ASSETS / name).read_bytes(), content_type)

        def do_POST(self):
            if self.path != "/api/predict":
                self.respond(404, {"error": "Endpoint not found."})
                return
            origin = self.headers.get("Origin")
            if origin and origin not in {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}:
                self.respond(403, {"error": "Open the interface on this computer."})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.respond(400, {"error": "Invalid upload length."})
                return
            if not 0 < length <= MAX_UPLOAD:
                self.close_connection = True
                self.respond(413, {"error": "Choose a PNG or JPEG image smaller than 12 MB."})
                return
            from PIL import Image, UnidentifiedImageError
            try:
                self.connection.settimeout(30)
                payload = self.rfile.read(length)
                if len(payload) != length:
                    raise ValueError("Incomplete image upload.")
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(io.BytesIO(payload)) as image:
                        if image.format not in {"PNG", "JPEG"}:
                            raise ValueError("Only PNG and JPEG images are supported.")
                        if image.width * image.height > 20_000_000:
                            raise ValueError("Choose an image smaller than 20 megapixels.")
                        image.load()
                        started = time.perf_counter()
                        result = predictor.predict_image(image)
                        result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
                self.respond(200, result)
            except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
                self.respond(400, {"error": "Could not read this image. Use a valid PNG or JPEG up to 20 megapixels."})
            except Exception:
                # Keep server details out of the browser; the CLI retains diagnostics.
                import traceback
                traceback.print_exc()
                self.respond(500, {"error": "Prediction failed. Please try again or check the server terminal."})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(args):
    server = create_server(args.weights, args.device, args.port)
    print(f"X-ray explorer: http://127.0.0.1:{server.server_port}", flush=True)
    print("Press Ctrl+C to stop. Uploaded images are not saved.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
