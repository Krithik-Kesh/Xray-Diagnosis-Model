"""Shared full-image preprocessing for preparation and inference."""

def square_image(image, size):
    """Pad rather than crop so the lung edges remain visible at every stage."""
    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.pad(image, (size, size), method=Image.Resampling.LANCZOS, color=0)

