"""Native WebView2 presentation; inference is provided by the local transport."""
import threading


def open_window(url, test_image=None):
    """Run the native GUI on the main thread; HTTP inference runs separately."""
    import webview

    window = webview.create_window("X-ray Explorer", url, width=1360, height=930,
                                   min_size=(840, 640), background_color="#f4f7f9",
                                   text_select=True)
    result = {}
    loaded = threading.Event()
    window.events.loaded += loaded.set

    # Edge is embedded in this application window: no external browser or console.
    # Private mode keeps the WebView profile temporary rather than storing history.
    from .diagnostics import check_window
    callback = (lambda: check_window(window, test_image, loaded, result)) if test_image else None
    webview.start(callback, gui="edgechromium", private_mode=True)
    if test_image and result.get("gui_self_test") != "passed":
        raise RuntimeError(result.get("error", "Desktop window closed before the test completed"))
    return result

