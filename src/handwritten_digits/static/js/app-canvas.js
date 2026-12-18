const canvas = document.getElementById("draw-canvas");
const ctx = canvas.getContext("2d");
const clearBtn = document.getElementById("clear-canvas-btn");
const predictCanvasBtn = document.getElementById("predict-canvas-btn");

let isDrawing = false;
let hasDrawn = false;

function initCanvas() {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#000000";
  ctx.lineWidth = 22; // Épaisseur proportionnée à une grille 28x28
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  hasDrawn = false;
}

function getCanvasCoords(event) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  return {
    x: (event.clientX - rect.left) * scaleX,
    y: (event.clientY - rect.top) * scaleY,
  };
}

canvas.addEventListener("pointerdown", (event) => {
  isDrawing = true;
  hasDrawn = true;
  const { x, y } = getCanvasCoords(event);
  ctx.beginPath();
  ctx.moveTo(x, y);
});

canvas.addEventListener("pointermove", (event) => {
  if (!isDrawing) return;
  const { x, y } = getCanvasCoords(event);
  ctx.lineTo(x, y);
  ctx.stroke();
});

function stopDrawing() {
  if (!isDrawing) return;
  isDrawing = false;
  ctx.closePath();
}

canvas.addEventListener("pointerup", stopDrawing);
canvas.addEventListener("pointerleave", stopDrawing);
canvas.addEventListener("pointercancel", stopDrawing);

clearBtn.addEventListener("click", () => {
  initCanvas();
  clearError();
});

predictCanvasBtn.addEventListener("click", () => {
  if (!hasDrawn) {
    showError("Dessine un chiffre avant de lancer la prédiction.");
    return;
  }

  canvas.toBlob(async (blob) => {

    if (!blob) {
        showError("Impossible de convertir le dessin en image.");
        return;
    }

    const formData = new FormData();
    formData.append("file", blob, "drawing.png");

    await submitPrediction(formData, {
        button: predictCanvasBtn,
        defaultLabel: "Prédire le dessin",
        previewUrl: canvas.toDataURL("image/png"),
    });

  }, "image/png");
});

function computeTopProb(data) {
    if (data.confidence !== undefined && data.confidence !== null) {
        return Number(data.confidence);
    }
    const probs = data.probabilities;
    if (!probs) return 0;
    const values = Array.isArray(probs) ? probs : Object.values(probs);
    return values.length > 0 ? Math.max(...values.map(Number)) : 0;
}

async function submitPrediction(formData, { button, defaultLabel, previewUrl = null }) {
    clearError();

    if (button) {
        button.disabled = true;
        button.textContent = "Analyse en cours...";
    }

    try {
        const response = await fetch("/predict", {
            method: "POST",
            body: formData,
        });
        const data = await response.json();

        if (!response.ok) {
            showError(data.error || `Erreur HTTP ${response.status}`);
            return;
        }

        if (previewUrl && previewImg) {
            previewImg.src = previewUrl;
        }

        const topDigit = data.digit;
        const topProb = computeTopProb(data);

        predictedDigitEl.textContent = topDigit;
        console.log(`predictedDigitEl: ${topDigit}`);
        predictedConfEl.textContent = `Confiance : ${(topProb * 100).toFixed(1)}%`;
        renderProbabilities(data.probabilities || {}, topDigit);
        resultsBox.style.display = "grid";
    } catch (err) {
        showError(`Erreur réseau : ${err.message}`);
    } finally {
        if (button) {
            button.disabled = false;
            button.textContent = defaultLabel;
        }
    }
}

initCanvas();