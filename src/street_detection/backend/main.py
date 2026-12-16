"""FastAPI-palvelu kuvien luokitteluun MobileNetV3Small-malleilla.

Käynnistys: uvicorn street_detection.backend.main:app --reload
(PYTHONPATH=src tai asennettu pip-paketti.)
"""

import asyncio
import io
import json
import logging
import os
import re
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from ai_edge_litert.interpreter import Interpreter  # Google:n ylläpitämä LiteRT (tflite-runtime ei tue Python 3.12)

logger = logging.getLogger("uvicorn")

MODELS_ROOT = Path(os.environ.get("MODELS_ROOT", "trained_models"))


@dataclass
class ModelEntry:
    """Yksi versioitu malli: tulkki + luokkien nimet + lukitus."""
    id: str
    filename: str
    interpreter: Interpreter
    input_details: list
    output_details: list
    class_names: list[str]
    # TFLite-tulkki ei ole säieturvallinen rinnakkaiseen invoke-kutsuun -> sarjoitetaan lukolla.
    lock: threading.Lock


_models: dict[str, ModelEntry] = {}
_default_model: str = ""


def _version_key(model_id: str):
    """Luonnollinen versiojärjestys: v1.10 > v1.2 > v1.1 > v1."""
    parts = re.split(r"(\d+)", model_id)
    return [int(p) if p.isdigit() else p for p in parts]


def _load_model(model_id: str, model_path: Path, class_names_path: Path) -> ModelEntry:
    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    with open(class_names_path, encoding="utf-8") as f:
        class_names = json.load(f)
    return ModelEntry(
        id=model_id,
        filename=model_path.name,
        interpreter=interpreter,
        input_details=interpreter.get_input_details(),
        output_details=interpreter.get_output_details(),
        class_names=class_names,
        lock=threading.Lock(),
    )


def _discover_models() -> dict[str, ModelEntry]:
    """Etsi rekursiivisesti *.tflite ja yhdistä samaan hakemistoon class_names*.json."""
    models: dict[str, ModelEntry] = {}
    for model_path in sorted(MODELS_ROOT.rglob("*.tflite")):
        jsons = list(model_path.parent.glob("class_names*.json"))
        if len(jsons) != 1:
            logger.warning("Ohitetaan %s: luokkanimet puuttuvat tai ovat moniselitteiset", model_path)
            continue
        model_id = model_path.parent.name
        if model_id in models:
            logger.warning("Ohitetaan %s: mallitunnus %s on jo käytössä", model_path, model_id)
            continue
        try:
            models[model_id] = _load_model(model_id, model_path, jsons[0])
        except Exception:  # noqa: BLE001 - rikkinäinen malli ei saa kaataa käynnistystä
            logger.exception("Mallin %s lataus epäonnistui, ohitetaan", model_id)
    return models


def _pick_default(models: dict[str, ModelEntry]) -> str:
    """Oletus: DEFAULT_MODEL jos se on kelvollinen, muuten suurin versio."""
    env_default = os.environ.get("DEFAULT_MODEL")
    if env_default and env_default in models:
        return env_default
    return max(models, key=_version_key)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lataa kaikki löydetyt mallit ja luokkien nimet käynnistyksessä."""
    global _models, _default_model

    _models = _discover_models()
    if not _models:
        raise RuntimeError(
            f"Ei ladattavia malleja hakemistossa {MODELS_ROOT} "
            "(tarvitaan *.tflite + class_names*.json samassa hakemistossa)."
        )
    _default_model = _pick_default(_models)
    logger.info("Ladatut mallit: %s (oletus: %s)", sorted(_models), _default_model)
    yield


app = FastAPI(title="Kuvanluokittelu — MobileNetV3Small", lifespan=lifespan)


def _preprocess(data: bytes) -> np.ndarray:
    """Muuta kuvatavut mallin syötteeksi: (1, 224, 224, 3) float32, arvot [0, 255]."""
    with Image.open(io.BytesIO(data)) as img:
        img = img.convert("RGB").resize((224, 224))
        arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


@app.get("/api/models")
def list_models():
    """Listaa käytettävissä olevat malliversiot ja oletuksen."""
    return {
        "models": [
            {"id": m.id, "filename": m.filename, "num_classes": len(m.class_names)}
            for m in sorted(_models.values(), key=lambda m: _version_key(m.id))
        ],
        "default": _default_model,
    }


@app.get("/api/health")
def health():
    """Tarkista palvelun tila."""
    return {
        "status": "ok",
        "model_loaded": bool(_models),
        "num_classes": len(_models[_default_model].class_names),
        "models": sorted(_models),
        "default_model": _default_model,
    }


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), model: str | None = None):
    """Luokittele lähetetty kuva; valinnainen ?model=<id> valitsee malliversion."""
    if model is None:
        model_id = _default_model
    elif model not in _models:
        raise HTTPException(status_code=400, detail="Tuntematon malliversio.")
    else:
        model_id = model
    entry = _models[model_id]

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Tiedoston on oltava kuva.")

    data = await file.read()
    try:
        x = _preprocess(data)
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Virheellinen tai vioittunut kuva.")

    # TFLite-ajo: sama ennuste kuin Keras-mallilla (softmax-todennäköisyysosiot).
    def _infer() -> np.ndarray:
        with entry.lock:
            entry.interpreter.set_tensor(entry.input_details[0]["index"], x)
            entry.interpreter.invoke()
            return entry.interpreter.get_tensor(entry.output_details[0]["index"])

    probs = (await asyncio.to_thread(_infer))[0]
    order = np.argsort(probs)[::-1][:5]
    predictions = [
        {"label": entry.class_names[i], "confidence": float(probs[i])} for i in order
    ]
    return {
        "label": predictions[0]["label"],
        "confidence": predictions[0]["confidence"],
        "predictions": predictions,
    }


# Tarjoile frontend vain API-reittien JÄLKEEN, jotta ne eivät peity.
_frontend_dir = Path(__file__).resolve().parents[1] / "frontend"
app.mount("/", StaticFiles(directory=_frontend_dir, html=True), name="frontend")
