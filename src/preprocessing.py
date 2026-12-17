from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


IMAGE_SIZE = (32, 32)


def preprocess_image(
    image_path: str | Path,
    size: tuple[int, int] = IMAGE_SIZE,
) -> np.ndarray:
    """Возвращает RGB-изображение H×W×3 в float32, диапазон [0, 1]."""
    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
        image = image.resize(size, Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / 255.0

    return pixels