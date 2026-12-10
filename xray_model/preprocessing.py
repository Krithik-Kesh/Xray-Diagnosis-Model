"""Shared full-image preprocessing for preparation and inference."""

def square_image(image, size):
    from PIL import Image, ImageOps

    image = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.pad(image, (size, size), method=Image.Resampling.LANCZOS, color=0)

