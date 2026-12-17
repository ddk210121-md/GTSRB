from pathlib import Path

import numpy as np
from skimage.color import rgb2gray
from skimage.feature import hog

from src.preprocessing import preprocess_image


HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "transform_sqrt": True,
    "feature_vector": True,
}


def extract_hog(image_path: str | Path) -> np.ndarray:
    """Извлекает HOG-признаки из изображения."""
    image = preprocess_image(image_path)
    gray = rgb2gray(image)
    features = hog(gray, **HOG_PARAMS)
    return features.astype(np.float32)