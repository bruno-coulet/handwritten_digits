import sys
import logging
from flask import Flask, jsonify, render_template, request

from handwritten_digits.config import MODELS_DIR, MODEL_FILENAME
from handwritten_digits.services.digit_service import DigitPredictionService
from handwritten_digits.services.digit_service import InvalidImageError

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

if not logger.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(handler)
    logger.propagate = False

logger.info("------------------ INSIDE app.py ------------------")


app = Flask(__name__)


# ---------------------------------------------------------------------------
# Loading the model at startup
# ---------------------------------------------------------------------------

model_dir = MODELS_DIR
model_filename = MODEL_FILENAME

service = DigitPredictionService(
    model_filename=model_filename,
    model_dir=model_dir,
)

try:
    service.load_model()
except RuntimeError:
    service = None


# ---------------------------------------------------------------------------
# Adding routes
# ---------------------------------------------------------------------------

@app.get("/")
def index():
    return render_template("index.html")


# @app.errorhandler(RuntimeError)
# def handle_runtime_error(exc: RuntimeError):
#     return jsonify({"error": str(exc)}), 503

@app.get("/health")
def health():
    logger.info("------------------ /health------------------")  
    if not service.is_loaded:
        service.load_model()
    return jsonify({"status": "ok", "model": str(service.model_path)})


@app.post("/predict")
def predict():
    logger.info("------------------ /predict------------------")  
    if service is None or not service.is_loaded:
        return jsonify({"error": "Modèle indisponible"}), 503

    uploaded = request.files.get("file")
    if uploaded is None or not uploaded.filename:
        return jsonify({"error": "Aucun fichier reçu (champ attendu : 'file')"}), 400

    raw_bytes = uploaded.read()
    if not raw_bytes:
        return jsonify({"error": "Le fichier envoyé est vide"}), 400

    try:
        result = service.predict(raw_bytes)
    except InvalidImageError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception:
        app.logger.exception("Échec de la prédiction")
        return jsonify({"error": "Erreur interne"}), 500

    return jsonify(result), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8080, debug=True)


