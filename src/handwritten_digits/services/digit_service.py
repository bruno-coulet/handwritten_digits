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

    BASE_SIZE = 28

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
    def _validate_dimensions(width: int, height: int) -> None:
        is_valid = (
            width >= DigitPredictionService.BASE_SIZE
            and height >= DigitPredictionService.BASE_SIZE
            and width % DigitPredictionService.BASE_SIZE == 0
            and height % DigitPredictionService.BASE_SIZE == 0
            and width == height
        )
        if not is_valid:
            raise InvalidImageError(
                f"Dimensions invalides ({width}x{height} px) : attendu un carré de 28x28 ou un multiple de 28"
            )        

    @staticmethod
    def _preprocess(raw_bytes: bytes) -> np.ndarray:
        try:
            '''
                BytesIO(raw_bytes) enveloppe les octets bruts (bytes) en mémoire 
                dans un objet fichier virtuel en lecture (io.BytesIO), 
                car Image.open() attend un chemin de fichier ou un objet de type fichier.

                Image.open(...) lit l'en-tête du flux pour identifier le format (PNG, JPEG, etc.) 
                et crée un objet PIL.Image.Image
            '''            
            image = Image.open(BytesIO(raw_bytes))
            '''
                La règle sur les dimensions devient très simple et très stricte : 
                il faut width == height, tous deux multiples de 28 et >= 28 (donc 28x28, 56x56, 84x84, etc., avec k >= 1).
            '''            
            width, height = image.size
            DigitPredictionService._validate_dimensions(width, height)
            '''
                inspecte les métadonnées EXIF (fréquentes sur les photos prises par smartphone 
                ou appareil photo) et applique la rotation ou le miroir nécessaire 
                pour que l'image soit orientée dans le bon sens visuellement, 
                tout en supprimant le tag d'orientation EXIF devenu inutile. 
                
                Si l'image n'a pas de métadonnées EXIF d'orientation, elle est renvoyée telle quelle.
                Sur des images type MNIST, il n'y a généralement pas de tag EXIF d'orientation
            '''
            image = ImageOps.exif_transpose(image).convert("RGBA")
        except InvalidImageError:
            raise
        except (OSError, Image.DecompressionBombError) as exc:
            '''
               Si les octets ne correspondent pas à une image reconnue (PDF, fichier corrompu) 
               ou si l'image dépasse la limite de pixels de sécurité de Pillow, 
               OSError / UnidentifiedImageError ou Image.DecompressionBombError sont levées et rattrapées 
            '''
            raise InvalidImageError("Le fichier n'est pas une image valide") from exc

        # Fond transparent -> blanc, puis niveaux de gris
        background = Image.new("RGBA", image.size, "white")
        image = Image.alpha_composite(background, image).convert("L")

        # MNIST : chiffre clair sur fond noir
        if np.asarray(image).mean() > 127:
            image = ImageOps.invert(image)

        # Ancienne version : chiffre recadré en 20x20, centré dans 28x28
        # bbox = image.point(lambda p: 255 if p > 50 else 0).getbbox()
        # if bbox is None:
        #     raise InvalidImageError("Aucun chiffre détecté dans l'image")
        # digit = ImageOps.contain(image.crop(bbox), (20, 20))
        # canvas = Image.new("L", (28, 28), 0)
        # canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))
        # image = canvas

        # Redimensionnement direct en 28x28 (sans recadrage/centrage 20x20)
        # if image.size != (28, 28):
        #     image = image.resize((28, 28), Image.Resampling.BILINEAR)

        # Ancienne version : chiffre recadré en 20x20, centré dans 28x28
        bbox = image.point(lambda p: 255 if p > 50 else 0).getbbox()
        if bbox is None:
            raise InvalidImageError("Aucun chiffre détecté dans l'image")
        digit = ImageOps.contain(image.crop(bbox), (20, 20))
        canvas = Image.new("L", (28, 28), 0)
        canvas.paste(digit, ((28 - digit.width) // 2, (28 - digit.height) // 2))
        image = canvas            

        array = np.asarray(image, dtype="float32") / 255.0
        return array.reshape(1, 28, 28, 1)