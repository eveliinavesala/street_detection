## Kuvanluokittelupalvelu

FastAPI-pohjainen web-palvelu, joka luokittelee 224x224 RGB-objektiloppuja
13 luokkaan MobileNetV3Small-mallilla. Palvelu käyttää TFLite-mallia
(ai-edge-litert): kevyt muistijalanjälki, toimii pelkällä CPU:lla ilman
koko TensorFlow-asennusta. Tiedosto `mobilenetv3small_crops-v1.tflite`
muodostetaan muistikirjan tallennusosion konversiosolusta
(notebooks/autonomous_car.ipynb) TensorFlow'n `tf.lite.TFLiteConverter`-työkalulla.

Dockerilla:

    docker compose up --build

Avaa selaimessa http://localhost:8000.

Paikallinen kehitys:

    pip install fastapi uvicorn pillow numpy python-multipart ai-edge-litert
    PYTHONPATH=src uvicorn street_detection.backend.main:app --reload

Mallin ja luokkanimien polut voi vaihtaa ympäristömuuttujilla
`MODEL_PATH` ja `CLASS_NAMES_PATH`.
