from pathlib import Path
from typing import TypeAlias

from PIL import Image

ImageSource: TypeAlias = str | Path | Image.Image


def load_rgb_image(source: ImageSource) -> Image.Image:
    """Load an image source into an independent RGB image."""
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    with Image.open(source) as image:
        return image.convert("RGB")
