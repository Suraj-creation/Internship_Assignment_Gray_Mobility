# 🚑 Smart Ambulance Vital Sign Monitoring System

> **Real-time anomaly detection, risk scoring, and clinically actionable alert generation for ambulance patient vital signs.**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Docker Ready](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Gray Mobility — AI/ML Engineer Intern Assignment**

---

## Table of Contents

- [Overview](#overview)
- [Key Results](#key-results)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Pipeline Deep Dive](#pipeline-deep-dive)
- [API Reference](#api-reference)
- [Docker Deployment](#docker-deployment)
- [Configuration](#configuration)
- [Testing](#testing)
- [Evaluation & Metrics](#evaluation--metrics)
- [Assignment Coverage](#assignment-coverage)
- [Documentation](#documentation)
- [Tech Stack](#tech-stack)

---

## Overview

This system ingests streaming vital signs (**Heart Rate, SpO₂, Blood Pressure, Motion**) at 1 Hz from ambulance sensors, detects anomalies indicative of patient deterioration, and generates **GREEN / AMBER / RED** triage alerts for paramedics.

### Core Design Principle

> **The system is deliberately biased toward sensitivity over specificity.** A missed deterioration event (false negative) is catastrophically worse than a false alarm. Every design decision — from the 10:1 FN/FP cost ratio to the RED alert safety override — reflects this asymmetry.

### What Makes This System Different

| Feature | Traditional Threshold Systems | This System |
|---|---|---|
| Detection method | Fixed vital sign thresholds | Ensemble: CUSUM + Modified Z-Score + Isolation Forest |
| Trend detection | None | Multi-scale windowing (5s–15min) with CUSUM accumulation |
| Artifact handling | None or basic filtering | 5-method pipeline with SQI scoring |
| Alert fatigue | High false alarm rate | Confidence-gated alerting + stability dampening + hysteresis |
| Repeated events | Often missed after first detection | CUSUM auto-reset enables fresh detection |
| Explainability | Binary alert | Natural-language explanations + counterfactuals |

---

## Key Results

| Metric | Value |
|---|---|
| **Event Recall** | **100%** — all distress events detected across 10 patients |
| **Patient Coverage** | 10 clinically diverse profiles (healthy, cardiac, COPD, trauma, elderly, pediatric, hypertensive, sepsis, asthma, diabetic) |
| **Best False Alarm Rate** | **2/hr** (P004 — gradual hemorrhage) |
| **FP Reduction** | 83–88% reduction on stable patients via stability dampening |
| **Detection Latency** | Most events detected **before** peak severity (early warning) |
| **Absolute Safety Nets** | SpO₂ < 85%, HR < 40 or > 150, SBP < 70 or > 220 always trigger alerts |

---

## Architecture

```
Raw Sensor Data (1 Hz)
        │
        ▼
┌──────────────────────────────────────────┐
│  LAYER 1: Artifact Detection & Cleaning  │
│  • Signal Quality Index (SQI)            │
│  • Motion-correlation analysis           │
│  • Hampel filter + plausibility bounds   │
│  • Flatline/disconnection detection      │
└──────────────────┬───────────────────────┘
                   │
        ▼
┌──────────────────────────────────────────┐
│  LAYER 2: Feature Engineering            │
│  • 47 clinically-justified features      │
│  • Multi-scale windowing (5s – 15min)    │
│  • Cross-signal: Shock Index, MAP,       │
│    Pulse Pressure, HR-SpO₂ correlation   │
└──────────────────┬───────────────────────┘
                   │
        ▼
┌──────────────────────────────────────────┐
│  LAYER 3: Anomaly Detection Ensemble     │
│  ┌────────────────┐ ┌─────────────────┐  │
│  │ Statistical     │ │ ML (Isolation   │  │
│  │ CUSUM + Mod     │ │ Forest) +       │  │
│  │ Z-Score         │ │ Trend Detector  │  │
│  └───────┬────────┘ └───────┬─────────┘  │
│          └────────┬─────────┘            │
│       Weighted Ensemble (0.40/0.35/0.25) │
│       + Hysteresis + Stability Dampening │
│       + Absolute Critical Thresholds     │
└──────────────────┬───────────────────────┘
                   │
        ▼
┌──────────────────────────────────────────┐
│  LAYER 4: Risk Scoring & Triage          │
│  • MEWS-inspired scoring (0–14)          │
│  • Trend modifiers (slope analysis)      │
│  • Confidence-gated alerting             │
│  Output: GREEN / AMBER / RED             │
└──────────────────┬───────────────────────┘
                   │
        ▼
┌──────────────────────────────────────────┐
│  LAYER 5: API & Explainability           │
│  • FastAPI REST endpoints                │
│  • Natural-language explanations         │
│  • Counterfactual reasoning              │
└──────────────────────────────────────────┘
```

---

## Quick Start

### Prerequisites

- **Python 3.10+**
- **pip** (package manager)
- **Make** (optional, for convenience commands)

### One-Command Setup

```bash
# Full pipeline: install → generate data → train → evaluate
make all
```

### Step-by-Step

```bash
# 1. Clone and enter project
cd Gray_Mobility

# 2. Create virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Linux/Mac
.venv\Scripts\Activate.ps1       # Windows PowerShell

# 3. Install dependencies
make setup
# or: pip install -r requirements.txt

# 4. Generate synthetic patient data (10 patients × 30 min each)
make generate
# or: python scripts/generate_data.py --output data/raw

# 5. Train anomaly detection models
make train
# or: python scripts/train.py --config config/default.yaml

# 6. Evaluate with domain-specific metrics
make evaluate
# or: python scripts/evaluate.py --config config/default.yaml

# 7. Start API server
make serve
# or: python scripts/serve.py --config config/default.yaml
# → http://localhost:8000/docs (Swagger UI)
```

---

## Project Structure

```
Gray_Mobility/
│
├── config/
│   ├── default.yaml                # Centralized hyperparameters (thresholds, weights, windows)
│   └── clinical_ranges.yaml        # Patient categories & vital sign reference ranges
│
├── src/
│   ├── data_generation/            # Part 1A: Synthetic Data Generation
│   │   ├── patient_profiles.py     # 10 clinically diverse patient profiles
│   │   ├── noise_models.py         # 4 noise layers (sensor, motion, dropout, wander)
│   │   ├── scenario_engine.py      # Distress event scheduling with envelope functions
│   │   └── synthetic_generator.py  # Orchestrator: profiles + noise + events → CSV
│   │
│   ├── preprocessing/              # Part 1B: Artifact Detection & Cleaning
│   │   ├── filters.py              # Hampel, median, EMA filters
│   │   ├── signal_quality.py       # 4-component SQI scoring (0–1 per channel)
│   │   └── artifact_detector.py    # 5-method detection pipeline
│   │
│   ├── anomaly_detection/          # Part 2A: Anomaly Detection
│   │   ├── windowing.py            # Multi-scale windows (5s, 30s, 5min, 15min)
│   │   ├── feature_engineering.py  # 47 clinically-justified features
│   │   ├── statistical_detector.py # CUSUM (with auto-reset) + Modified Z-Score
│   │   ├── ml_detector.py          # Isolation Forest (100 estimators, 5% contamination)
│   │   └── ensemble_detector.py    # Weighted ensemble + hysteresis + stability dampening
│   │
│   ├── risk_scoring/               # Part 2B: Risk Scoring & Triage
│   │   ├── triage_scorer.py        # MEWS-inspired scoring (0–14) → GREEN/AMBER/RED
│   │   ├── trend_analyzer.py       # Multi-scale slope analysis with directional scoring
│   │   └── confidence_estimator.py # 5-factor confidence calibration
│   │
│   ├── evaluation/                 # Part 3: Metrics & Failure Analysis
│   │   ├── metrics.py              # Event-based metrics + asymmetric cost matrix (10:1)
│   │   └── failure_analysis.py     # Systematic failure taxonomy & root cause analysis
│   │
│   ├── api/                        # Part 4A: REST API Service
│   │   ├── schemas.py              # Pydantic models with field validation
│   │   └── app.py                  # FastAPI app (/analyze, /analyze/batch, /health)
│   │
│   └── explainability/             # Bonus: Interpretability
│       └── explainer.py            # Feature importance + counterfactual explanations
│
├── scripts/                        # CLI Entry Points
│   ├── generate_data.py            # Generate synthetic patient data
│   ├── train.py                    # Train Isolation Forest model
│   ├── evaluate.py                 # Run full evaluation pipeline
│   └── serve.py                    # Launch API server (uvicorn)
│
├── tests/                          # Test Suite
│   ├── test_api.py                 # API endpoint tests (health, analyze, validation)
│   └── test_data_generation.py     # Data generation correctness tests
│
├── data/raw/                       # Generated patient CSVs + metadata.json
├── models/                         # Trained model artifacts + training_metadata.json
├── results/                        # Evaluation results JSON + failure analysis
│
├── Dockerfile                      # Multi-stage containerized deployment with HEALTHCHECK
├── Makefile                        # One-command operations (setup, generate, train, evaluate, serve)
├── requirements.txt                # Pinned dependencies (15 packages)
├── DATA_DICTIONARY.md              # Complete dataset schema & signal specifications
└── REPORT.md                       # Comprehensive technical report (900+ lines)
```

---

## Pipeline Deep Dive

### 1. Synthetic Data Generation (Part 1A)

Generates **10 clinically diverse patients × 30 minutes** of realistic vital sign data:

| Patient | Profile | Scheduled Event | Detection Challenge |
|---|---|---|---|
| P001 | Healthy Adult, 26y | None | False positive suppression |
| P002 | Cardiac, 69y | SVT at 10 min | Acute HR spike |
| P003 | COPD, 56y | Desaturation at 7 & 20 min | **Repeated** event detection |
| P004 | Trauma, 35y | Hemorrhagic shock from 5 min | Gradual multi-vital trend |
| P005 | Elderly, 73y | None | Unusual baseline ≠ pathology |
| P006 | Pediatric, 10y | Febrile seizure at 15 min | Pediatric ranges + motion |
| P007 | Hypertensive, 47y | BP surge at 12 min | Anomaly on elevated baseline |
| P008 | Sepsis, 57y | Multi-organ decline from 3 min | Slow multi-signal deterioration |
| P009 | Asthma, 22y | Bronchospasm at 18 min | Artifact vs. real event |
| P010 | Diabetic, 38y | Insulin shock at 8 min | Combined bradycardia + hypotension |

**Realistic signal generation:** RSA, HRV (1/f noise), Mayer waves, sensor noise, motion artifacts, dropouts, baseline wander. Ground truth labels: Normal (0), Event (1), Artifact (2), Dropout (3).

### 2. Artifact Detection (Part 1B)

Five independent methods combined via conservative union:

| Method | Target | Technique |
|---|---|---|
| Signal Quality Index | Overall quality | 4-component weighted score (range, rate-of-change, noise, completeness) |
| Motion Correlation | Vehicle bumps | Windowed lag cross-correlation with accelerometer |
| Hampel Filter | Spike outliers | MAD-based robust detection (breakdown point = 50%) |
| Plausibility Bounds | Sensor malfunction | Hard physiological limits (HR: 20–250, SpO₂: 40–100%) |
| Flatline Detection | Disconnection | Detects zero-variance signals over ≥5 samples |

### 3. Anomaly Detection Ensemble (Part 2A)

```
Score = 0.40 × Statistical + 0.35 × ML + 0.25 × Trend
```

**Statistical:** CUSUM with event-aware auto-reset (k=0.75, h=8.0) + Modified Z-Score (MAD-based, threshold=2.5)

**ML:** Isolation Forest on 47 features across multiple temporal scales

**Safety mechanisms:**
- **CUSUM auto-reset:** Resets after 30 recovery samples — prevents CUSUM drift on stable patients and enables repeated event detection
- **Stability dampening:** Reduces ensemble scores up to 70% for stable patients (stability > 0.7, no trends, good SQI)
- **Absolute critical thresholds:** SpO₂ < 85%, HR < 40/> 150, SBP < 70/> 220 always trigger (safety net)
- **Hysteresis:** Enter at 0.5, exit at 0.3 — prevents alert flickering

### 4. Risk Scoring & Triage (Part 2B)

**MEWS-Inspired Score (0–14):** HR score (0–3) + SpO₂ score (0–3) + SBP score (0–3) + Trend modifier (0–3) + Anomaly boost (0–2)

| Alert Level | Score | Action |
|---|---|---|
| **GREEN** | 0–3 | Routine monitoring |
| **AMBER** | 4–6 | Increased monitoring, paramedic notified |
| **RED** | 7+ | **Critical alert — immediate assessment** |

**Safety rules:** RED alerts are **never suppressed**. AMBER alerts require confidence ≥ 0.4. 30s cooldown between same-level alerts. Escalations bypass cooldown.

---

## API Reference

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check with model status and uptime |
| `POST` | `/analyze` | Analyze a single vital sign reading |
| `POST` | `/analyze/batch` | Analyze a time-series of readings (stateful) |

### `POST /analyze` — Single Reading

**Request:**
```json
{
    "hr": 130.0,
    "spo2": 89.0,
    "sbp": 85.0,
    "dbp": 55.0,
    "motion": 0.1,
    "timestamp_s": 120.0
}
```

**Response:**
```json
{
    "anomaly_flag": true,
    "anomaly_score": 0.643,
    "risk_level": "RED",
    "risk_score": 9,
    "confidence": 0.75,
    "confidence_level": "MODERATE",
    "alert_action": "ALERT",
    "components": {
        "hr_score": 3,
        "spo2_score": 3,
        "sbp_score": 2
    },
    "explanation": "CRITICAL: HR (130 bpm) shows severe tachycardia. SpO2 (89%) critically low. BP (85/55) indicates hypotension."
}
```

### `POST /analyze/batch` — Time-Series Analysis

Accepts an array of readings with a patient ID, enabling temporal context for CUSUM trend detection and more accurate MEWS scoring.

```bash
curl -X POST http://localhost:8000/analyze/batch \
  -H "Content-Type: application/json" \
  -d '{"patient_id": "P001", "readings": [{"hr": 80, "spo2": 98, "sbp": 120, "dbp": 80, "motion": 0.1, "timestamp_s": 0}, ...]}'
```

### Interactive Docs

Once the server is running, visit **http://localhost:8000/docs** for the auto-generated Swagger UI.

---

## Docker Deployment

```bash
# Build image
docker build -t gray-smart-ambulance .

# Run container
docker run -p 8000:8000 gray-smart-ambulance

# Verify health
curl http://localhost:8000/health
```

**Dockerfile features:**
- Base: `python:3.10-slim`
- Layer-cached dependency installation for fast rebuilds
- Built-in `HEALTHCHECK` via HTTP probe on `/health` (30s interval)
- Exposed port: `8000`

---

## Configuration

All hyperparameters are centralized in **`config/default.yaml`** — no magic numbers in code.

### Key Parameters

| Section | Parameter | Value | Purpose |
|---|---|---|---|
| `statistical` | `cusum_drift` | 0.75 | CUSUM slack (noise tolerance) |
| `statistical` | `cusum_threshold` | 8.0 | CUSUM alarm level |
| `statistical` | `cusum_reset_patience` | 30 | Samples before auto-reset |
| `statistical` | `baseline_window` | 120 | Initial baseline estimation (samples) |
| `ensemble` | `weights` | [0.40, 0.35, 0.25] | Statistical / ML / Trend |
| `ensemble` | `enter_threshold` | 0.5 | Hysteresis entry |
| `ensemble` | `exit_threshold` | 0.3 | Hysteresis exit |
| `stability` | `dampening_threshold` | 0.7 | Stability level to activate dampening |
| `stability` | `min_dampening` | 0.3 | Minimum score multiplier (70% reduction) |
| `critical_thresholds` | `spo2_low` | 85 | Absolute SpO₂ safety net |
| `risk` | `fn_cost` | 10 | False negative penalty weight |

---

## Testing

```bash
# Run all tests
make test
# or: python -m pytest tests/ -v --tb=short

# Run specific test module
python -m pytest tests/test_api.py -v
python -m pytest tests/test_data_generation.py -v
```

**Test coverage:**
- `test_api.py` — Health check, valid single analysis, invalid input handling, batch analysis
- `test_data_generation.py` — Generator initialization, output format, signal ranges, ground truth labels

---

## Evaluation & Metrics

### Metrics Framework

| Category | Metrics | Why |
|---|---|---|
| **Event-Level** | Event Recall, Event Precision, False Alarm Rate (/hr) | Clinically meaningful — one missed event = one life at risk |
| **Latency** | Detection latency (seconds), early detection rate | Negative = detected before peak severity |
| **Cost** | Weighted cost (10 × FN + 1 × FP) | Encodes the asymmetry of medical monitoring |

### Results Summary (Seed 42)

| Patient | Event Recall | False Alarm Rate (/hr) | Detection Latency |
|---|---|---|---|
| P001 (Healthy) | N/A | 34 | N/A |
| P002 (Cardiac) | **1.00** | 148 | −22s (early) |
| P003 (COPD) | **1.00** | 58 | −20.5s (early) |
| P004 (Trauma) | **1.00** | **2** | +61s |
| P005 (Elderly) | N/A | 50 | N/A |
| P006 (Pediatric) | **1.00** | 42 | −27s (early) |
| P007 (Hypertensive) | **1.00** | 52 | −12s (early) |
| P008 (Sepsis) | **1.00** | **8** | +5s |
| P009 (Asthma) | **1.00** | 38 | −24s (early) |
| P010 (Diabetic) | **1.00** | 60 | −18s (early) |

**100% event recall** across all patients. See [REPORT.md](REPORT.md) for full analysis.

---

## Assignment Coverage

| Part | Requirement | Status | Key Files |
|---|---|---|---|
| **1A** | Synthetic data with 5+ patient profiles | ✅ 10 profiles | `src/data_generation/` |
| **1B** | Artifact detection with SQI | ✅ 5-method pipeline | `src/preprocessing/` |
| **2A** | Anomaly detection (early warning, not just thresholds) | ✅ Ensemble with CUSUM | `src/anomaly_detection/` |
| **2B** | Risk scoring with triage logic | ✅ MEWS-inspired + confidence | `src/risk_scoring/` |
| **3A** | Domain-specific evaluation metrics | ✅ Event-based + cost matrix | `src/evaluation/metrics.py` |
| **3B** | Failure analysis with root causes | ✅ 3 documented cases with fixes | `src/evaluation/failure_analysis.py` |
| **4A** | FastAPI REST service | ✅ 3 endpoints + Swagger | `src/api/` |
| **4B** | Reproducibility (Makefile, config, seed) | ✅ `make all` with seed=42 | `Makefile`, `config/default.yaml` |
| **5** | Safety-critical thinking (3 questions) | ✅ Detailed responses | `REPORT.md` §11 |
| **Bonus** | Explainability | ✅ Feature importance + counterfactuals | `src/explainability/` |
| **Bonus** | Docker | ✅ Multi-stage with HEALTHCHECK | `Dockerfile` |

---

## Documentation

| Document | Description |
|---|---|
| [REPORT.md](REPORT.md) | Comprehensive technical report (900+ lines) — architecture, algorithms, results, safety analysis |
| [DATA_DICTIONARY.md](DATA_DICTIONARY.md) | Complete dataset schema, signal specifications, ground truth encoding |
| [config/default.yaml](config/default.yaml) | All hyperparameters with inline comments |
| [config/clinical_ranges.yaml](config/clinical_ranges.yaml) | Patient category definitions and vital sign reference ranges |

---

## Tech Stack

| Category | Technology |
|---|---|
| **Language** | Python 3.10+ |
| **ML** | scikit-learn (Isolation Forest), scipy (signal processing), statsmodels |
| **API** | FastAPI + Uvicorn + Pydantic v2 |
| **Data** | NumPy, Pandas |
| **Explainability** | SHAP |
| **Testing** | pytest + httpx |
| **Containerization** | Docker |
| **Automation** | GNU Make |

---

## Reproducibility

All results are **fully reproducible**:

```bash
make clean && make all
```

| Guarantee | Implementation |
|---|---|
| Fixed random seed | `seed=42` across all stochastic processes |
| Centralized config | All hyperparameters in `config/default.yaml` |
| Pinned dependencies | `requirements.txt` with minimum versions |
| Deterministic pipeline | Same seed → same data → same model → same results |
| Documented data | `DATA_DICTIONARY.md` with signal specifications |

---

<p align="center">
  <em>Built for the Gray Mobility AI/ML Engineer Intern Assignment</em><br>
  <strong>Smart Ambulance | Time-Series ML | Decision Support</strong>
</p>
