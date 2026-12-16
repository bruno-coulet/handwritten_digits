const form = document.getElementById("predict-form");
const fileInput = document.getElementById("file-input");
const dropzone = document.getElementById("dropzone");
const fileLabel = document.getElementById("file-label");
const submitBtn = document.getElementById("submit-btn");
const errorBox = document.getElementById("error-box");
const resultsBox = document.getElementById("results");
const previewImg = document.getElementById("preview-img");
const predictedDigitEl = document.getElementById("predicted-digit");
const predictedConfEl = document.getElementById("predicted-conf");
const probsListEl = document.getElementById("probs-list");

function showError(message) {
    errorBox.textContent = message;
    errorBox.style.display = "block";
    resultsBox.style.display = "none";
}

function clearError() {
    errorBox.textContent = "";
    errorBox.style.display = "none";
}

function updatePreview(file) {
    if (!file) return;
    fileLabel.innerHTML = `Fichier sélectionné : <strong>${file.name}</strong>`;
    const reader = new FileReader();
    reader.onload = (e) => {
        previewImg.src = e.target.result;
    };
    reader.readAsDataURL(file);
}

fileInput.addEventListener("change", () => {
    clearError();
    if (fileInput.files.length > 0) {
        updatePreview(fileInput.files[0]);
    }
});

["dragenter", "dragover"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
    });
});

["dragleave", "drop"].forEach((evt) => {
    dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    });
});

dropzone.addEventListener("drop", (e) => {
    clearError();
    const files = e.dataTransfer.files;
    if (files && files.length > 0) {
        fileInput.files = files;
    updatePreview(files[0]);
    }
});

function renderProbabilities(probabilities, topDigit) {
    probsListEl.innerHTML = "";
    for (let d = 0; d <= 9; d++) {
    const key = String(d);
    const prob = Number(probabilities[key] ?? 0);
    const pct = (prob * 100).toFixed(1);
    const isTop = d === Number(topDigit);

    const row = document.createElement("div");
    row.className = `prob-row${isTop ? " top" : ""}`;
    row.innerHTML = `
        <span class="prob-digit">${d}</span>
        <div class="bar-track">
        <div class="bar-fill" style="width: ${Math.min(100, Math.max(0, prob * 100)).toFixed(2)}%"></div>
        </div>
        <span class="prob-value">${pct}%</span>
    `;
    probsListEl.appendChild(row);
    }
}

form.addEventListener("submit", async (e) => {
    e.preventDefault();
    clearError();

    if (!fileInput.files || fileInput.files.length === 0) {
        showError("Choisis d'abord une image.");
        return;
    }

    const selectedFile = fileInput.files[0];
    updatePreview(selectedFile);

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    submitBtn.disabled = true;
    submitBtn.textContent = "Analyse en cours...";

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

        const topDigit = data.digit;
        const topProb = data.confidence ?? Math.max(...data.probabilities);

        predictedDigitEl.textContent = topDigit;
        predictedConfEl.textContent = `Confiance : ${(topProb * 100).toFixed(1)}%`;
        renderProbabilities(data.probabilities || {}, topDigit);
        resultsBox.style.display = "grid";
    } catch (err) {
        showError(`Erreur réseau : ${err.message}`);
    } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Prédire";
    }
});