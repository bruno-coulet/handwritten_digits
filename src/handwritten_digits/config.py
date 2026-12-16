import os
from pathlib import Path
from typing import Final
from pyprojroot import here

# La racine est détectée automatiquement grâce au pyproject.toml ou .git à la racine
BASE_DIR: Final[Path] = here()

MODELS_DIR: Final[Path] = BASE_DIR / "checkpoints"
MODEL_FILENAME = "cnn_baseline.keras"

BASE_TESTS_DIR = BASE_DIR / "tests" / "data"