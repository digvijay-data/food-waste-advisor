.PHONY: install data train test lint app screenshots

install:
	pip install -r requirements-dev.txt

data:
	PYTHONPATH=src python -m foodwaste.data

train:
	python scripts/train.py

test:
	pytest -q

lint:
	ruff check .

app:
	streamlit run app/streamlit_app.py
