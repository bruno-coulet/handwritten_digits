"""Premier jeu de tests

Trois tests :
- une image MNIST connue bien classée, 
- une entrée invalide refusée, 
- une sortie de probabilités qui somme à 1.

Lancer :  uv run pytest -v tests/test_cnn.py
"""

from operator import le

import pytest
import os
import numpy as np
from pathlib import Path
import keras
from pyprojroot import here

from handwritten_digits.config import MODELS_DIR, MODEL_FILENAME, BASE_TESTS_DIR
from handwritten_digits.services.digit_service import DigitPredictionService
from handwritten_digits.services.digit_service import InvalidImageError

'''
Le décorateur @pytest.fixture transforme une fonction normale en fournisseur de contexte ou de dépendance pour les fonctions test_*

- Injection par nom : quand tu écris def test_quelque_chose(digit_service):, pytest reconnaît le nom du paramètre digit_service, 
  exécute la fixture correspondante et passe sa valeur de retour en argument au test.

- Éviter la répétition : au lieu de reconstruire l'objet ou le contexte dans chaque fonction test_*, tu centralises sa création.

- Découverte automatique : une fixture placée dans un fichier test_*.py est disponible dans ce fichier ; 
  une fixture placée dans conftest.py est automatiquement accessible dans les fichiers de test du dossier et de ses sous-dossiers, 
  sans import explicite.
'''
@pytest.fixture(scope="module")
def digit_service() -> DigitPredictionService:
    service = DigitPredictionService(
        model_filename=MODEL_FILENAME,
        model_dir=MODELS_DIR,
    )
    service.load_model()
    return service


'''
@pytest.mark.parametrize génère plusieurs cas de test indépendants à partir d'une seule fonction test_*, 
en lui injectant successivement chaque jeu de paramètres fourni.
'''
@pytest.mark.parametrize(
    ("filename", "expected_digit"),
    [
        ("image_1.png", 6),
        ("image_2.jpg", 5),
        ("yann-lecun.jpg", 7)
    ],
)
def test_predict_from_tests_data(digit_service, filename, expected_digit):
    image_path = BASE_TESTS_DIR / filename
    assert image_path.is_file(), f"Fichier introuvable : {image_path}"

    raw_bytes = image_path.read_bytes()
    result = digit_service.predict(raw_bytes)

    assert result["digit"] == expected_digit


def test_predict_rejects_non_multiple_of_28_dimensions(digit_service):
    raw_bytes = (BASE_TESTS_DIR / "image_1214x1179.png").read_bytes()

    with pytest.raises(InvalidImageError, match="1214x1179"):
        digit_service.predict(raw_bytes)


@pytest.mark.parametrize(
    ("filename", "expected_digit"),
    [
        ("erreurs_5-3.png", 5),
        ("yann-lecun.jpg", 7),
    ],
)
def test_probabilities_sum_to_one(digit_service, filename, expected_digit):
    raw_bytes = (BASE_TESTS_DIR / filename).read_bytes()
    result = digit_service.predict(raw_bytes)

    # À adapter selon la clé / structure retournée par ton service
    probs = np.asarray(result["probabilities"], dtype=np.float32).ravel()

    assert probs.shape == (10,)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    assert np.sum(probs) == pytest.approx(1.0, abs=1e-5)

