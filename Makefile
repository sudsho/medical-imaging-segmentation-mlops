.PHONY: install lint test fmt run-api run-streamlit train eval clean docker smoke

install:
	pip install -r requirements.txt

smoke:
	python scripts/smoke.py

lint:
	ruff check src/ tests/

fmt:
	ruff format src/ tests/

test:
	pytest tests/ -v

run-api:
	uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

run-streamlit:
	streamlit run streamlit_app.py

train:
	python -m src.train --config configs/default.yaml

eval:
	python -m src.eval --config configs/default.yaml

mlflow-ui:
	mlflow ui --backend-store-uri ./mlruns --port 5000

triton-up:
	docker compose -f docker-compose.yml up -d triton

clean:
	rm -rf __pycache__ .pytest_cache .coverage build dist *.egg-info
	find . -type d -name __pycache__ -exec rm -rf {} +
