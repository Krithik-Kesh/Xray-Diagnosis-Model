"""Native executable entry point; application code lives in xray_model.desktop."""
import multiprocessing


if __name__ == "__main__":
    multiprocessing.freeze_support()
    from xray_model.desktop.runtime import entrypoint
    entrypoint()
