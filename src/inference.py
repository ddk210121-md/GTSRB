from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from src.cnn import TrafficSignCNN
from src.preprocessing import preprocess_image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "cnn_plain.pt"


class SignPredictor:
    def __init__(self):
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Не найдена модель: {MODEL_PATH}"
            )

        # Для одного изображения достаточно CPU.
        self.device = torch.device("cpu")

        checkpoint = torch.load(
            MODEL_PATH,
            map_location=self.device,
            weights_only=True,
        )

        self.model = TrafficSignCNN()
        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )
        self.model.eval()

    def predict(self, image: Image.Image):
        if image.width < 10 or image.height < 10:
            raise ValueError(
                "Изображение слишком маленькое. Загрузите более крупный снимок знака."
            )

        # Используем ту же функцию предобработки, что при обучении.
        # Буфер позволяет передать изображение без записи на диск.
        buffer = BytesIO()
        ImageOps.exif_transpose(image).convert("RGB").save(buffer, format="PNG")
        buffer.seek(0)

        pixels = preprocess_image(buffer)
        tensor = (
            torch.from_numpy(pixels)
            .permute(2, 0, 1)
            .unsqueeze(0)
        )

        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]

        probabilities = probabilities.cpu().numpy()

        if not np.isfinite(probabilities).all():
            raise RuntimeError(
                "Модель вернула некорректный результат."
            )

        class_id = int(probabilities.argmax())
        score = float(probabilities[class_id])

        return class_id, score