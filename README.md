<p align="center">
  <img src="docs/readme/project-art.webp" alt="Ambulance telemetry instrument highlighting a simulated pulse alert" width="220">
</p>

<h1 align="center">Smart Ambulance Vital Sign Monitoring</h1>

<p align="center"><strong>Study which changes in simulated ambulance vital signs should be flagged and how to explain the alert.</strong></p>

An applied ML assignment for Gray Mobility built around synthetic heart rate, oxygen saturation, blood pressure, and motion streams. The pipeline detects signal artifacts, combines statistical and Isolation Forest anomaly scores, and applies a confidence-gated, MEWS-inspired risk model. Its findings are based on simulated data.

## Reproduce the experiment

Use Python 3.10+ and GNU Make. The [Makefile](Makefile) installs dependencies, generates data, trains the model, and runs evaluation. The [report](REPORT.md) records assumptions and the [failure analysis](results/failure_analysis.txt) describes errors worth investigating.

```sh
make all
python -m pytest tests
```

## Explore the service

The [FastAPI app](src/api/app.py) provides `/health`, `/analyze`, and `/analyze/batch`. Run `python scripts/serve.py --host 127.0.0.1` to inspect the local API on port `8000`. The [data dictionary](DATA_DICTIONARY.md) defines the expected fields. This research prototype is for simulation and technical evaluation.

## Author

**Sole author** [Suraj Kumar](https://github.com/Suraj-creation), as credited in the [technical report](REPORT.md).
