import logging
import os
from pathlib import Path
from io import BytesIO
from PIL import Image, ImageOps
import numpy as np

import keras
from pyprojroot import here

logger = logging.getLogger(__name__)


class InvalidImageError(ValueError):
    """Le fichier reçu n'est pas une image exploitable."""


class DigitPredictionService:

    def __init__(self, model_filename: str = "cnn_baseline.keras", model_dir: Path | None = None) -> None:
        base_dir = Path(model_dir or os.getenv("MODEL_PATH") or here() / "checkpoints")
        self.model_path = base_dir / model_filename
        self._model: keras.Model | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None        

    def load_model(self) -> None:
        try:
            self._model = keras.models.load_model(self.model_path)
        except (FileNotFoundError, OSError, ValueError) as exc:
            self._model = None
            logger.error(f"Échec du chargement ({type(exc).__name__}) : {exc}")
            raise RuntimeError(f"Impossible de charger le modèle : {self.model_path}") from exc

    def predict(self, raw_bytes: bytes) -> dict:
        if self._model is None:
            raise RuntimeError("Modèle non chargé : appeler load_model() d'abord")

        batch = self._preprocess(raw_bytes)
        probabilities = self._model.predict(batch, verbose=0)[0]
        digit = int(np.argmax(probabilities))

        return {
            "digit": digit,
            "confidence": float(probabilities[digit]),
            "probabilities": [float(p) for p in probabilities],
        }

    @staticmethod
    def _preprocess(raw_bytes: bytes) -> np.ndarray:
        try:
            image = Image.open(BytesIO(raw_bytes))
            image = ImageOps.exif_transpose(image).convert("RGBA")
        except (OSError, Image.DecompressionBombError) as exc:
            raise InvalidImageError("Le fichier n'est pas une image valide") from exc

        # Fond transparent -> blanc, puis niveaux de gris
        background = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(background, image).convert("L")

        # MNIST : chiffre clair sur fond noir
        if np.asarray(image).mean() > 127:
            image = ImageOps.invert(image)

        # Chiffre recadré en 20x20, centré dans 28x28
        bbox = image.point(lambda p: 255 if p > 50 else 0).getbbox()
        if bbox is None:
            raise InvalidImageError("Aucun chiffre détecté dans l'image")
        digit = ImageOps.contain(image.crop(bbox), (20, 20))
        canvas = Image.new("L", (28, 28), 0)
        canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))

        array = np.asarray(canvas, dtype="float32") / 255.0
        return array.reshape(1, 28, 28, 1)