.PHONY: setup generate train evaluate serve test clean docker all

# ============================================================================
# Gray Mobility Smart Ambulance — Makefile
# ============================================================================

PYTHON ?= python
CONFIG ?= config/default.yaml

# Full pipeline
all: setup generate train evaluate

# Install dependencies
setup:
	$(PYTHON) -m pip install -r requirements.txt

# Generate synthetic patient data
generate:
	$(PYTHON) scripts/generate_data.py --output data/raw

# Train anomaly detection models
train:
	$(PYTHON) scripts/train.py --config $(CONFIG)

# Run evaluation and failure analysis
evaluate:
	$(PYTHON) scripts/evaluate.py --config $(CONFIG)

# Start the API server
serve:
	$(PYTHON) scripts/serve.py --config $(CONFIG)

# Run all tests
test:
	$(PYTHON) -m pytest tests/ -v --tb=short

# Build Docker image
docker:
	docker build -t gray-smart-ambulance .

# Run Docker container
docker-run:
	docker run -p 8000:8000 gray-smart-ambulance

# Clean generated artifacts
clean:
	rm -rf data/raw/*.csv data/processed/*.csv models/*.pkl
	rm -rf __pycache__ src/__pycache__ .pytest_cache
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
