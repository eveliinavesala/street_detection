## Kuvanluokittelupalvelu

FastAPI-pohjainen web-palvelu, joka luokittelee 224x224 RGB-objektiloppuja
13 luokkaan MobileNetV3Small-mallilla.

Dockerilla:

    docker compose up --build

Avaa selaimessa http://localhost:8000.

Paikallinen kehitys:

    pip install fastapi uvicorn pillow numpy tensorflow-cpu keras python-multipart
    PYTHONPATH=src uvicorn street_detection.backend.main:app --reload

Mallin ja luokkanimien polut voi vaihtaa ympäristömuuttujilla
`MODEL_PATH` ja `CLASS_NAMES_PATH`.
