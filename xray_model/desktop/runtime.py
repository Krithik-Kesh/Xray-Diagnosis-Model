"""Windowed-executable logging and native startup error reporting."""
import sys


def prepare_logging():
    """Windowed executables have no stdout/stderr; keep diagnostics in a file."""
    if not getattr(sys, "frozen", False):
        return None
    from ..config import CACHE
    CACHE.mkdir(parents=True, exist_ok=True)
    log = CACHE.parent / "application.log"
    if sys.stdout is None:
        sys.stdout = log.open("a", encoding="utf-8", buffering=1)
    if sys.stderr is None:
        sys.stderr = log.open("a", encoding="utf-8", buffering=1)
    return log



def entrypoint():
    log = prepare_logging()
    try:
        from .application import main
        main()
    except Exception as error:
        import traceback
        traceback.print_exc()
        diagnostic = any(arg in sys.argv for arg in ("--self-test", "--gui-self-test"))
        if getattr(sys, "frozen", False) and not diagnostic:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, f"X-ray Explorer could not start.\n\n{error}\n\nDetails: {log}", "X-ray Explorer", 0x10)
        sys.exit(1)
