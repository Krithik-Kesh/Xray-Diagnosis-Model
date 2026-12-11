"""Exercise upload validation and routing without loading a neural network."""
import io
import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image

from xray_model.adapters.http import MAX_UPLOAD, create_server


class FakePredictor:
    def __init__(self):
        self.calls = 0

    def predict_image(self, image):
        self.calls += 1
        return {"predicted_class": "normal", "scores": {"normal": 0.8, "pneumonia": 0.1, "tuberculosis": 0.1}}


class WebTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = FakePredictor()
        cls.server = create_server("unused.pt", port=0, predictor=cls.predictor)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def request(self, path, data=None, headers=None):
        request = Request(self.url + path, data=data, headers=headers or {})
        try:
            response = urlopen(request, timeout=5)
        except HTTPError as error:
            response = error
        with response:
            return response.status, response.read()

    def test_assets_and_model_status(self):
        for path in ("/", "/app.js", "/styles.css"):
            status, body = self.request(path)
            self.assertEqual(status, 200)
            self.assertTrue(body)
        status, body = self.request("/api/status")
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["ready"])

    def test_valid_image_reaches_predictor(self):
        payload = io.BytesIO()
        Image.new("RGB", (10, 20)).save(payload, format="PNG")
        status, body = self.request("/api/predict", payload.getvalue())
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["predicted_class"], "normal")

    def test_invalid_image_is_rejected_before_prediction(self):
        before = self.predictor.calls
        status, _ = self.request("/api/predict", b"not an image")
        self.assertEqual(status, 400)
        self.assertEqual(self.predictor.calls, before)

    def test_unsupported_image_format_is_rejected(self):
        payload = io.BytesIO()
        Image.new("RGB", (4, 4)).save(payload, format="GIF")
        status, _ = self.request("/api/predict", payload.getvalue())
        self.assertEqual(status, 400)

    def test_oversized_body_is_rejected_without_reading_it(self):
        status, _ = self.request("/api/predict", b"x", {"Content-Length": str(MAX_UPLOAD + 1)})
        self.assertEqual(status, 413)

    def test_external_origin_cannot_submit_images(self):
        status, _ = self.request("/api/predict", b"x", {"Origin": "https://example.com"})
        self.assertEqual(status, 403)

    def test_local_files_are_not_served(self):
        for path in ("/../requirements.txt", "/data/prepared_three_class/audit.json", "/models/pretrained/yolo26n-cls.pt"):
            status, _ = self.request(path)
            self.assertEqual(status, 404)
