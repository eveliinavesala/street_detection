FROM python:3.12-slim

WORKDIR /app

RUN pip install --no-cache-dir \
    fastapi "uvicorn[standard]" pillow numpy python-multipart ai-edge-litert

COPY src/ /app/src/
COPY trained_models/ /app/trained_models/

ENV PYTHONPATH=/app/src
ENV MODEL_PATH=/app/trained_models/mobilenetv3small_crops-v1.tflite
ENV CLASS_NAMES_PATH=/app/trained_models/class_names-v1.json

EXPOSE 8000

# Render ja muut pilvialustat asettavat PORT-ympäristömuuttujan; oletus 8000 paikallisesti.
CMD ["sh", "-c", "uvicorn street_detection.backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
