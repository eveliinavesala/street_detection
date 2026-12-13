"""FastAPI-palvelu kuvien luokitteluun MobileNetV3Small-mallilla.

Käynnistys: uvicorn street_detection.backend.main:app --reload
(PYTHONPATH=src tai asennettu pip-paketti.)
"""

import asyncio
import io
import json
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from ai_edge_litert.interpreter import Interpreter  # Google:n ylläpitämä LiteRT (tflite-runtime ei tue Python 3.12)

MODEL_PATH = os.environ.get(
    "MODEL_PATH", "trained_models/mobilenetv3small_crops-v1.tflite"
)
CLASS_NAMES_PATH = os.environ.get(
    "CLASS_NAMES_PATH", "trained_models/class_names-v1.json"
)

# Malli ladataan vain kerran käynnistyksessä.
interpreter: Interpreter | None = None
input_details: list = []
output_details: list = []
class_names: list[str] = []
# TFLite-tulkki ei ole säieturvallinen rinnakkaiseen invoke-kutsuun -> sarjoitetaan lukolla.
_interpreter_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lataa malli ja luokkien nimet palvelun käynnistyksessä."""
    global interpreter, input_details, output_details, class_names

    interpreter = Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    with open(CLASS_NAMES_PATH, encoding="utf-8") as f:
        class_names = json.load(f)
    yield


app = FastAPI(title="Kuvanluokittelu — MobileNetV3Small", lifespan=lifespan)


def _preprocess(data: bytes) -> np.ndarray:
    """Muuta kuvatavut mallin syötteeksi: (1, 224, 224, 3) float32, arvot [0, 255]."""
    with Image.open(io.BytesIO(data)) as img:
        img = img.convert("RGB").resize((224, 224))
        arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


@app.get("/api/health")
def health():
    """Tarkista palvelun tila."""
    return {
        "status": "ok",
        "model_loaded": interpreter is not None,
        "num_classes": len(class_names),
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    """Luokittele lähetetty kuva ja palauta top 5 -ennusteet."""
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Tiedoston on oltava kuva.")

    data = await file.read()
    try:
        x = _preprocess(data)
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Virheellinen tai vioittunut kuva.")

    # TFLite-ajo: sama ennuste kuin Keras-mallilla (softmax-todennäköisyysosiot).
    def _infer() -> np.ndarray:
        with _interpreter_lock:
            interpreter.set_tensor(input_details[0]["index"], x)
            interpreter.invoke()
            return interpreter.get_tensor(output_details[0]["index"])

    probs = (await asyncio.to_thread(_infer))[0]
    order = np.argsort(probs)[::-1][:5]
    predictions = [
        {"label": class_names[i], "confidence": float(probs[i])} for i in order
    ]
    return {
        "label": predictions[0]["label"],
        "confidence": predictions[0]["confidence"],
        "predictions": predictions,
    }


# Tarjoile frontend vain API-reittien JÄLKEEN, jotta ne eivät peity.
_frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
app.mount("/", StaticFiles(directory=_frontend_dir, html=True), name="frontend")
