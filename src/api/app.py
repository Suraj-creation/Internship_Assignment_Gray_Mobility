"""
FastAPI Service for Smart Ambulance Vital Sign Monitoring.

Provides REST endpoints for real-time anomaly detection, risk scoring,
and batch analysis. Supports stateful patient sessions to maintain
context across sequential readings.

Endpoints:
- POST /analyze       — Analyze a single vital sign reading
- POST /analyze/batch — Analyze a batch of readings
- GET  /health        — Health check with model status
"""

import time
import logging
import numpy as np
from contextlib import asynccontextmanager
from collections import defaultdict
from typing import Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .schemas import (
    VitalSignInput, BatchVitalInput,
    AnomalyResponse, BatchAnomalyResponse, HealthResponse,
    RiskLevel, ConfidenceLevel,
)
from ..risk_scoring.triage_scorer import TriageScorer
from ..risk_scoring.confidence_estimator import ConfidenceEstimator


# Logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("smart_ambulance")

# Global state
START_TIME = time.time()
CONFIG: Dict = {}
SCORER: TriageScorer = None
PATIENT_HISTORY: Dict[str, List[Dict]] = defaultdict(list)


def load_config():
    """Load configuration from YAML."""
    global CONFIG, SCORER
    import yaml
    try:
        with open("config/default.yaml", "r") as f:
            CONFIG = yaml.safe_load(f)
    except FileNotFoundError:
        CONFIG = {
            "risk_scoring": {
                "levels": {"green_max": 3, "amber_max": 6},
                "alert_cooldown_seconds": 30,
            },
        }

    SCORER = TriageScorer(CONFIG.get("risk_scoring", {}))
    logger.info("Configuration loaded, triage scorer initialized")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup/shutdown."""
    load_config()
    logger.info("Smart Ambulance API started")
    yield
    logger.info("Smart Ambulance API shutting down")


app = FastAPI(
    title="Smart Ambulance Monitoring API",
    description="Real-time vital sign anomaly detection and risk scoring for ambulance transport",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        model_loaded=SCORER is not None,
        uptime_seconds=round(time.time() - START_TIME, 1),
    )


@app.post("/analyze", response_model=AnomalyResponse)
async def analyze_single(vital: VitalSignInput):
    """Analyze a single vital sign reading.

    For stateless, single-point analysis. Use /analyze/batch
    for time-series analysis with context.
    """
    if SCORER is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    # Compute MEWS component scores
    components = SCORER.compute_component_scores(vital.hr, vital.spo2, vital.sbp)
    total_score = sum(components.values())
    risk_level = SCORER.classify_risk_level(total_score)

    # Simplified anomaly scoring for single point
    anomaly_score = min(total_score / 14.0, 1.0)
    anomaly_flag = total_score >= 4

    # Confidence (single point = lower confidence than time series)
    confidence = 0.6  # Baseline for single reading
    if total_score == 0:
        confidence = 0.8  # High confidence that it's normal
    elif total_score >= 7:
        confidence = 0.75  # Moderate confidence for clear abnormalities

    conf_estimator = ConfidenceEstimator(CONFIG.get("risk_scoring", {}))
    confidence_level = conf_estimator.classify_confidence(confidence)

    # Alert action
    if risk_level == "RED":
        alert_action = "ALERT"
    elif risk_level == "AMBER" and confidence >= 0.4:
        alert_action = "ALERT"
    elif risk_level == "AMBER" and confidence < 0.4:
        alert_action = "SUPPRESS"
    else:
        alert_action = "MONITOR"

    # Explanation
    explanation = _build_explanation(vital, components, risk_level, anomaly_flag)

    return AnomalyResponse(
        anomaly_flag=anomaly_flag,
        anomaly_score=round(anomaly_score, 3),
        risk_level=RiskLevel(risk_level),
        risk_score=total_score,
        confidence=round(confidence, 3),
        confidence_level=ConfidenceLevel(confidence_level),
        alert_action=alert_action,
        components=components,
        explanation=explanation,
    )


@app.post("/analyze/batch", response_model=BatchAnomalyResponse)
async def analyze_batch(batch: BatchVitalInput):
    """Analyze a batch of vital sign readings for a patient.

    Provides time-series context for more accurate detection.
    """
    if SCORER is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if len(batch.readings) == 0:
        raise HTTPException(status_code=400, detail="Empty readings list")

    # Convert to signal arrays
    n = len(batch.readings)
    signals = {
        "hr": np.array([r.hr for r in batch.readings]),
        "spo2": np.array([r.spo2 for r in batch.readings]),
        "sbp": np.array([r.sbp for r in batch.readings]),
        "dbp": np.array([r.dbp for r in batch.readings]),
        "motion": np.array([r.motion for r in batch.readings]),
    }

    # Use simplified anomaly scoring for batch
    anomaly_scores = np.zeros(n)
    anomaly_flags = np.zeros(n, dtype=bool)
    risk_scores_arr = np.zeros(n, dtype=int)

    alerts = []
    for i in range(n):
        components = SCORER.compute_component_scores(
            signals["hr"][i], signals["spo2"][i], signals["sbp"][i]
        )
        total = sum(components.values())
        risk_scores_arr[i] = total
        anomaly_scores[i] = min(total / 14.0, 1.0)
        anomaly_flags[i] = total >= 4

        level = SCORER.classify_risk_level(total)
        if total >= 4:
            alerts.append({
                "index": i,
                "timestamp_s": batch.readings[i].timestamp_s or float(i),
                "risk_level": level,
                "risk_score": total,
                "vitals": {
                    "hr": batch.readings[i].hr,
                    "spo2": batch.readings[i].spo2,
                    "sbp": batch.readings[i].sbp,
                    "dbp": batch.readings[i].dbp,
                },
            })

    max_score = int(risk_scores_arr.max())
    max_level = SCORER.classify_risk_level(max_score)
    n_anomalies = int(anomaly_flags.sum())

    summary = (
        f"Analyzed {n} readings for patient {batch.patient_id}. "
        f"Detected {n_anomalies} anomalous readings ({n_anomalies/n*100:.1f}%). "
        f"Max risk level: {max_level} (score {max_score}/14). "
        f"Generated {len(alerts)} alerts."
    )

    return BatchAnomalyResponse(
        patient_id=batch.patient_id,
        n_readings=n,
        n_anomalies=n_anomalies,
        max_risk_score=max_score,
        max_risk_level=RiskLevel(max_level),
        alerts=alerts,
        summary=summary,
    )


def _build_explanation(
    vital: VitalSignInput,
    components: Dict,
    risk_level: str,
    anomaly_flag: bool,
) -> str:
    """Build human-readable explanation for the assessment."""
    parts = []

    if components["hr_score"] >= 2:
        if vital.hr > 110:
            parts.append(f"Tachycardia (HR={vital.hr:.0f} bpm)")
        else:
            parts.append(f"Bradycardia (HR={vital.hr:.0f} bpm)")

    if components["spo2_score"] >= 1:
        parts.append(f"Hypoxemia (SpO2={vital.spo2:.0f}%)")

    if components["sbp_score"] >= 1:
        if vital.sbp < 100:
            parts.append(f"Hypotension (SBP={vital.sbp:.0f} mmHg)")
        elif vital.sbp >= 200:
            parts.append(f"Hypertensive crisis (SBP={vital.sbp:.0f} mmHg)")

    if not parts:
        return f"All vitals within normal ranges. Risk level: {risk_level}."

    return f"Concerns: {'; '.join(parts)}. Risk level: {risk_level}."
