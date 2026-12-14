## Kuvanluokittelupalvelu

FastAPI-pohjainen web-palvelu, joka luokittelee 224x224 RGB-objektiloppuja
versioiduilla MobileNetV3Small-malleilla. Palvelu käyttää TFLite-malleja
(ai-edge-litert): kevyt muistijalanjälki, toimii pelkällä CPU:lla ilman
koko TensorFlow-asennusta. Mallit muodostetaan muistikirjan tallennusosion
konversiosolusta (notebooks/autonomous_car.ipynb) TensorFlow'n
`tf.lite.TFLiteConverter`-työkalulla.

Mallit sijaitsevat hakemistossa `trained_models/<versio>/`, jossa jokainen
hakemisto sisältää yhden `*.tflite`-mallin ja vastaavan `class_names-*.json`-tiedoston.
Puutteelliset parit ohitetaan varoituksella käynnistyksessä.

Dockerilla:

    docker compose up --build

Avaa selaimessa http://localhost:8000.

Paikallinen kehitys:

    pip install fastapi uvicorn pillow numpy python-multipart ai-edge-litert
    PYTHONPATH=src uvicorn street_detection.backend.main:app --reload

Mallien juurihakemisto ja oletusversio vaihdetaan ympäristömuuttujilla:

- `MODELS_ROOT` (oletus `trained_models`): juuri, josta mallit löydetään rekursiivisesti.
- `DEFAULT_MODEL` (valinnainen): pakotettu oletusversio, esim. `v1.1`;
  muuten oletus on suurin luonnollisessa versiojärjestyksessä oleva (`v1.1` > `v1`).

Mallin valinta: `GET /api/models` palauttaa saatavilla olevat versiot ja oletuksen,
ja `POST /api/predict?model=v1.1` luokittelee valitulla versiolla (puuttuessa käytetään oletusta).
