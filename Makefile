# Street detection — kehitys-, testaus- ja käyttöönotto-komennot
# Käyttö: make help

SERVICE_DEPS := fastapi "uvicorn[standard]" pillow numpy python-multipart ai-edge-litert
TEST_IMAGE := $(firstword $(wildcard crops-mini/test/vehicle_car/*.jpg))

.DEFAULT_GOAL := help

.PHONY: help install install-service crop-dry crop crop-full pack-dataset pack-v2 \
        serve-local test check test-api \
        docker-build docker-up docker-down docker-logs docker-deploy clean

## help: Näytä kaikki komennot
help:
	@grep -E '^## ' $(MAKEFILE_LIST) | sed 's/## //'

# ---------------------------------------------------------------------------
# Asennus (ilman Dockeria)
# ---------------------------------------------------------------------------

## install: Asenna projektin perusriippuvuudet (poetry)
install:
	poetry install

## install-service: Asenna palvelun riippuvuudet paikalliseen venviin (ml. tensorflow-cpu)
install-service:
	poetry run pip install $(SERVICE_DEPS)

# ---------------------------------------------------------------------------
# Datan valmistelu (crop.py)
# ---------------------------------------------------------------------------

## crop-dry: Aja crop.py kuivajuoksuna (ei kirjoita tiedostoja)
crop-dry:
	poetry run python -m street_detection.scripts.crop --dry-run

## crop: Poimi objektikuvat nuImages-mini datasetistä -> crops-mini/
crop:
	poetry run python -m street_detection.scripts.crop

## crop-full: Poimi v2-croppaukset official train + val -aineistosta -> crops-v2/
crop-full:
	poetry run python -m street_detection.scripts.crop_full --skip-existing

## pack-v2: Pakkaa v2-croppaukset Roihuun siirrettäväksi tar.gz-arkistoksi
pack-v2:
	tar -czf crops-v2.tar.gz crops-v2

## pack-dataset: Pakkaa crops-mini/ versionhallittavaksi tar.gz-arkistoksi
pack-dataset:
	tar -czf crops-mini.tar.gz crops-mini

# ---------------------------------------------------------------------------
# Paikallinen ajo (ilman Dockeria)
# ---------------------------------------------------------------------------

## serve-local: Käynnistä FastAPI-palvelu osoitteeseen http://localhost:8000 (--reload)
serve-local:
	PYTHONPATH=src poetry run uvicorn street_detection.backend.main:app --reload --host 0.0.0.0 --port 8000

# ---------------------------------------------------------------------------
# Testaus
# ---------------------------------------------------------------------------

## check: Syntaksitarkistukset (Python + JavaScript), ei raskaampia riippuvuuksia
check:
	python3 -m py_compile src/street_detection/backend/main.py src/street_detection/scripts/crop.py
	node --check src/street_detection/frontend/app.js

## test: Aja pytest-testit
test:
	poetry run pytest -v

## test-api: Savutesti käynnissä olevaa palvelua vastaan (health + ennuste + virheellinen kuva)
test-api:
	@echo "--- GET /api/health"
	curl -sf http://localhost:8000/api/health && echo
	@echo "--- POST /api/predict ($(TEST_IMAGE))"
	curl -sf -X POST -F "file=@$(TEST_IMAGE)" http://localhost:8000/api/predict && echo
	@echo "--- Virheellinen kuva (odotetaan HTTP 400)"
	printf 'not an image' > /tmp/notimage.txt
	curl -s -o /dev/null -w 'HTTP %{http_code}\n' -X POST \
		-F "file=@/tmp/notimage.txt;type=image/png" http://localhost:8000/api/predict

# ---------------------------------------------------------------------------
# Docker
# ---------------------------------------------------------------------------

## docker-build: Rakenna palvelun Docker-image
docker-build:
	docker compose build

## docker-up: Käynnistä palvelu Dockerissa (taustalle)
docker-up:
	docker compose up -d

## docker-deploy: Rakenna uudelleen ja ota käyttöön (build + up)
docker-deploy:
	docker compose up -d --build

## docker-down: Pysäytä ja poista kontti
docker-down:
	docker compose down

## docker-logs: Seuraa kontin lokeja
docker-logs:
	docker compose logs -f

# ---------------------------------------------------------------------------
# Siivous
# ---------------------------------------------------------------------------

## clean: Poista Python-välimuistit (ei koske dataan tai malleihin)
clean:
	find src tests -type d -name __pycache__ -exec rm -rf {} +
