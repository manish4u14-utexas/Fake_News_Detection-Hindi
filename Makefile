# Makefile for Hindi Fake News Detection System

.PHONY: help install train test clean run-app

help:
	@echo "Available commands:"
	@echo "  install     - Install dependencies"
	@echo "  train       - Train all models"
	@echo "  test        - Run unit tests"
	@echo "  clean       - Clean generated files"
	@echo "  run-app     - Run Streamlit web app"
	@echo "  lint        - Run code linting"
	@echo "  format      - Format code"

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt
	pip install pytest black flake8 streamlit

train:
	python train.py

test:
	python -m pytest tests/ -v

clean:
	rm -rf models/*.pkl
	rm -rf models/*.h5
	rm -rf docs/*.png
	rm -rf docs/*.csv
	rm -rf __pycache__/
	rm -rf src/__pycache__/
	rm -rf tests/__pycache__/
	find . -name "*.pyc" -delete

run-app:
	streamlit run app.py

lint:
	flake8 src/ tests/ --max-line-length=100

format:
	black src/ tests/ --line-length=100

setup-data:
	mkdir -p data
	@echo "Please copy your dataset to data/dataset-merged.csv"

all: install train test

docker-build:
	docker build -t hindi-fake-news-detection .

docker-run:
	docker run -p 8501:8501 hindi-fake-news-detection