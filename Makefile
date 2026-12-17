.PHONY: install test train run docker clean

install:
	pip install -r requirements-dev.txt
	pip install -e .

test:
	python -m pytest -q

train:
	python -m fraud_platform.cli train --rows 20000 --seed 42 --output metrics.json

run:
	uvicorn fraud_platform.api:app --host 0.0.0.0 --port 8000

docker:
	docker build -t fraud-platform .
	docker run --rm -p 8000:8000 fraud-platform

clean:
	rm -rf .pytest_cache **/__pycache__ metrics.json
