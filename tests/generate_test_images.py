from pathlib import Path
import numpy as np
from PIL import Image
from tensorflow.keras.datasets import mnist

# 1. Dossier de destination
output_dir = Path("tests/data")
output_dir.mkdir(parents=True, exist_ok=True)

# 2. Chargement du jeu de test MNIST
(_, _), (x_test, y_test) = mnist.load_data()

# 3. Graine aléatoire pour que la sélection soit reproductible
rng = np.random.default_rng(42)

# 4. Sélection et sauvegarde de 2 images par classe (0 à 9)
for digit in range(10):
    indices = np.where(y_test == digit)[0]
    chosen_indices = rng.choice(indices, size=2, replace=False)

    for i, idx in enumerate(chosen_indices, start=1):
        img = Image.fromarray(x_test[idx])  # Image 28x28 en niveaux de gris (mode 'L')
        filename = output_dir / f"mnist_{digit}_{i}.png"
        img.save(filename)
        print(f"Sauvegardé : {filename} (index test MNIST : {idx})")

# Image invalide (ex: 50x50, non multiple de 28)
invalid_img = Image.fromarray(np.zeros((50, 50), dtype=np.uint8))
invalid_img.save(output_dir / "invalid_50x50.png")
print(f"Sauvegardé : {output_dir / 'invalid_50x50.png'}")