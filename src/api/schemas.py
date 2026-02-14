"""
Pydantic Schemas for FastAPI Service.

Defines request/response models with proper validation,
type checking, and example values.
"""

from pydantic import BaseModel, Field
from typing import Optional, Dict, List
from enum import Enum


class RiskLevel(str, Enum):
    GREEN = "GREEN"
    AMBER = "AMBER"
    RED = "RED"


class ConfidenceLevel(str, Enum):
    SUPPRESS = "SUPPRESS"
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"


class VitalSignInput(BaseModel):
    """Single vital sign reading from ambulance sensors."""
    hr: float = Field(..., ge=0, le=300, description="Heart rate (bpm)")
    spo2: float = Field(..., ge=0, le=100, description="SpO2 (%)")
    sbp: float = Field(..., ge=0, le=350, description="Systolic BP (mmHg)")
    dbp: float = Field(..., ge=0, le=250, description="Diastolic BP (mmHg)")
    motion: float = Field(default=0.0, ge=0, description="Motion sensor (g-force)")
    timestamp_s: Optional[float] = Field(None, description="Timestamp in seconds")

    class Config:
        json_schema_extra = {
            "example": {
                "hr": 85.0,
                "spo2": 97.0,
                "sbp": 125.0,
                "dbp": 82.0,
                "motion": 0.1,
                "timestamp_s": 120.0,
            }
        }


class BatchVitalInput(BaseModel):
    """Batch of vital sign readings for a patient."""
    patient_id: str = Field(..., description="Patient identifier")
    readings: List[VitalSignInput]


class AnomalyResponse(BaseModel):
    """Response for single-reading anomaly check."""
    anomaly_flag: bool = Field(..., description="Whether an anomaly is detected")
    anomaly_score: float = Field(..., ge=0, le=1, description="Anomaly score (0=normal, 1=critical)")
    risk_level: RiskLevel
    risk_score: int = Field(..., ge=0, le=14, description="MEWS-inspired risk score")
    confidence: float = Field(..., ge=0, le=1, description="Confidence in the assessment")
    confidence_level: ConfidenceLevel
    alert_action: str = Field(..., description="ALERT, SUPPRESS, or MONITOR")
    components: Dict = Field(default_factory=dict, description="Score breakdown")
    explanation: str = Field(default="", description="Human-readable explanation")


class BatchAnomalyResponse(BaseModel):
    """Response for batch vital sign analysis."""
    patient_id: str
    n_readings: int
    n_anomalies: int
    max_risk_score: int
    max_risk_level: RiskLevel
    alerts: List[Dict]
    summary: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "healthy"
    version: str = "1.0.0"
    model_loaded: bool = False
    uptime_seconds: float = 0.0
