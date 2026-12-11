"""CLI parsing and dispatch; model imports remain lazy."""
import argparse

from .config import ROOT, MANIFEST, PREPARED, PRETRAINED, TRAINED_WEIGHTS, configure_runtime
from .dataset import prepare
from .training import train, smoke
from .evaluation import evaluate
from .inference import predict


def main():
    parser = argparse.ArgumentParser(description="Research-only chest X-ray classification CLI")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Validate manifest and create square PNG inputs")
    prep.add_argument("--manifest", default=str(MANIFEST))
    prep.add_argument("--output", default=str(PREPARED))
    prep.add_argument("--size", type=int, default=320)
    prep.set_defaults(run=prepare)
    fit = commands.add_parser("train")
    fit.add_argument("--data", default=str(PREPARED))
    fit.add_argument("--model", default=str(PRETRAINED))
    fit.add_argument("--epochs", type=int, default=50)
    fit.add_argument("--batch", type=int, default=16)
    fit.add_argument("--workers", type=int, default=0)
    fit.add_argument("--name", default="chest_xray")
    fit.set_defaults(run=train)
    check = commands.add_parser("smoke", help="One epoch on 36 training / 18 validation images at 64 pixels")
    check.add_argument("--data", default=str(PREPARED))
    check.add_argument("--output", default=str(ROOT / "data/smoke_three_class"))
    check.add_argument("--model", default=str(PRETRAINED))
    check.add_argument("--batch", type=int, default=6)
    check.add_argument("--workers", type=int, default=0)
    check.add_argument("--name", default="smoke_three_class")
    check.set_defaults(run=smoke)
    val = commands.add_parser("evaluate")
    val.add_argument("--data", default=str(PREPARED))
    val.add_argument("--weights", required=True)
    val.set_defaults(run=evaluate)
    infer = commands.add_parser("predict")
    infer.add_argument("--weights", required=True)
    infer.add_argument("--image", required=True)
    infer.add_argument("--size", type=int)
    infer.set_defaults(run=predict)
    app = commands.add_parser("app", help="Open the native desktop application")
    app.add_argument("--weights", default=str(TRAINED_WEIGHTS))
    app.add_argument("--port", type=int, default=0)
    # Import only when requested so --help and data tools never initialize PyTorch.
    def launch_app(args):
        from .desktop.application import run_application
        run_application(weights=args.weights, port=args.port)
    app.set_defaults(run=launch_app)
    for command in (fit, check, val, infer):
        command.add_argument("--device", default="cpu", help="cpu or GPU index, e.g. 0")
    args = parser.parse_args()
    if args.command == "app" and not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    configure_runtime()
    if getattr(args, "size", None) is not None and args.size <= 0:
        parser.error("--size must be positive")
    try:
        args.run(args)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"Error: {error}\n")

