"""Compatibility imports for older checkpoints; implementation lives in xray_model."""
from xray_model.transforms import FullImageDataset, FullImageTrainer, FullImageValidator

__all__ = ["FullImageDataset", "FullImageTrainer", "FullImageValidator"]
