"""Explicit app verification helpers, separate from normal startup."""
import base64
import json
import time
from pathlib import Path
from urllib.request import Request, urlopen

from ..config import CLASSES


def check_api(url, image):
    with urlopen(url, timeout=10) as response:
        assert b"X-ray Explorer" in response.read()
    with urlopen(url + "/api/status", timeout=10) as response:
        status = json.load(response)
        assert status["ready"] and set(status["classes"]) == CLASSES
    request = Request(url + "/api/predict", data=Path(image).read_bytes(),
                      headers={"Content-Type": "application/octet-stream"})
    with urlopen(request, timeout=60) as response:
        result = json.load(response)
    assert set(result["scores"]) == {"normal", "pneumonia", "tuberculosis"}
    return {"self_test": "passed", "predicted_class": result["predicted_class"], "scores": result["scores"]}



def check_window(window, test_image, loaded, result):
    try:
        if not loaded.wait(45):
            raise TimeoutError("Desktop window did not finish loading")
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline:
            if window.evaluate_js("document.getElementById('connection').textContent") == "Local model ready":
                break
            time.sleep(0.15)
        else:
            raise TimeoutError("Model status was not displayed")
        # Exercise the actual file-input and button handlers inside the native
        # window, not just the API. No test uploads are stored by the app.
        encoded = base64.b64encode(Path(test_image).read_bytes()).decode("ascii")
        window.evaluate_js("""(() => {
            const bytes = Uint8Array.from(atob(%s), c => c.charCodeAt(0));
            const transfer = new DataTransfer();
            transfer.items.add(new File([bytes], 'desktop-test.png', {type:'image/png'}));
            const input = document.getElementById('file');
            input.files = transfer.files;
            input.dispatchEvent(new Event('change', {bubbles:true}));
            document.getElementById('analyze').click();
        })()""" % json.dumps(encoded))
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            state = window.evaluate_js("""JSON.stringify({
                complete: document.getElementById('result-status').textContent === 'Complete',
                label: document.getElementById('predicted-class').textContent,
                error: document.getElementById('error').textContent
            })""")
            state = json.loads(state)
            if state["error"]:
                raise RuntimeError(state["error"])
            if state["complete"]:
                result.update({"gui_self_test": "passed", "predicted_class": state["label"]})
                break
            time.sleep(0.15)
        else:
            raise TimeoutError("Desktop prediction did not complete")
    except Exception as error:
        result.update({"gui_self_test": "failed", "error": str(error)})
    finally:
        window.destroy()

