"""
Triage Scorer — MEWS-Inspired Risk Scoring System.

Implements a Modified Early Warning Score (MEWS) inspired system that
combines component vital sign scores, trend modifiers, anomaly detection
results, and confidence estimation into an actionable triage level.

Clinical basis: The Modified Early Warning Score is a validated clinical
tool used in hospitals and pre-hospital settings to identify patients
at risk of deterioration. Our adaptation adds:
- Real-time trend modifiers (not in standard MEWS)
- Anomaly detection integration (ML-enhanced)
- Confidence-gated alerting (prevents false alarms)
"""

import numpy as np
from typing import Dict, Tuple, List, Optional
from datetime import datetime
from .trend_analyzer import TrendAnalyzer
from .confidence_estimator import ConfidenceEstimator


class TriageScorer:
    """MEWS-inspired triage scoring with confidence-gated alerting.

    Score Components:
    - HR component (0-3): Based on heart rate ranges
    - SpO2 component (0-3): Based on oxygen saturation ranges
    - SBP component (0-3): Based on systolic blood pressure ranges
    - Trend modifier (0-3): Based on rate of change across vitals
    - Anomaly boost (0-2): From ensemble anomaly detector

    Total Score Range: 0-14 (theoretical max)

    Risk Levels:
    - GREEN  (0-3):  Normal, routine monitoring
    - AMBER  (4-6):  Increased monitoring frequency
    - RED    (7+):   Critical alert, immediate attention

    Alert Logic:
    - Alert fires when risk level transitions to AMBER or RED
    - Alert suppressed when confidence < suppression threshold
    - Cooldown prevents rapid re-alerting at same level
    """

    # MEWS-inspired scoring tables
    # Adapted from Subbe et al. (2001) and Royal College of Physicians NEWS2
    HR_SCORES = [
        # (lower_bound, upper_bound, score)
        (0, 40, 3),       # Severe bradycardia
        (41, 50, 2),      # Moderate bradycardia
        (51, 100, 0),     # Normal
        (101, 110, 1),    # Mild tachycardia
        (111, 129, 2),    # Moderate tachycardia
        (130, 999, 3),    # Severe tachycardia
    ]

    SPO2_SCORES = [
        (0, 91, 3),       # Severe hypoxemia
        (92, 93, 2),      # Moderate hypoxemia
        (94, 95, 1),      # Mild hypoxemia
        (96, 100, 0),     # Normal
    ]

    SBP_SCORES = [
        (0, 70, 3),       # Severe hypotension
        (71, 80, 2),      # Moderate hypotension
        (81, 100, 1),     # Mild hypotension
        (101, 199, 0),    # Normal
        (200, 999, 2),    # Hypertensive crisis
    ]

    def __init__(self, config: dict):
        """
        Args:
            config: risk_scoring section from default.yaml
        """
        self.config = config
        levels_cfg = config.get("levels", {})
        self.green_max = levels_cfg.get("green_max", 3)
        self.amber_max = levels_cfg.get("amber_max", 6)
        self.cooldown_seconds = config.get("alert_cooldown_seconds", 30)

        self.trend_analyzer = TrendAnalyzer(config)
        self.confidence_estimator = ConfidenceEstimator(config)

        # Alert state tracking
        self._last_alert_time: Dict[str, float] = {}
        self._last_risk_level: str = "GREEN"

    def _score_vital(self, value: float, scoring_table: list) -> int:
        """Look up score for a vital sign value in a scoring table."""
        if not np.isfinite(value):
            return 0
        for lower, upper, score in scoring_table:
            if lower <= value <= upper:
                return score
        return 0

    def compute_component_scores(
        self,
        hr: float,
        spo2: float,
        sbp: float,
    ) -> Dict[str, int]:
        """Compute individual MEWS component scores.

        Args:
            hr: Current heart rate
            spo2: Current SpO2
            sbp: Current systolic BP

        Returns:
            Dict with component scores
        """
        return {
            "hr_score": self._score_vital(hr, self.HR_SCORES),
            "spo2_score": self._score_vital(spo2, self.SPO2_SCORES),
            "sbp_score": self._score_vital(sbp, self.SBP_SCORES),
        }

    def classify_risk_level(self, total_score: int) -> str:
        """Map total score to risk level."""
        if total_score <= self.green_max:
            return "GREEN"
        elif total_score <= self.amber_max:
            return "AMBER"
        else:
            return "RED"

    def score_patient(
        self,
        signals: Dict[str, np.ndarray],
        anomaly_scores: np.ndarray,
        anomaly_flags: np.ndarray,
        detection_details: Dict,
        sqi: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray, List[Dict], np.ndarray]:
        """Score a patient's risk over their entire monitoring period.

        Args:
            signals: Dict with 'hr', 'spo2', 'sbp', 'dbp' (cleaned)
            anomaly_scores: From ensemble detector
            anomaly_flags: Binary flags from ensemble
            detection_details: Detail dict from ensemble detector
            sqi: Per-channel SQI scores

        Returns:
            Tuple of:
            - risk_scores: Per-sample total risk score (0-14)
            - risk_levels: Per-sample risk level codes (0=GREEN, 1=AMBER, 2=RED)
            - alerts: List of alert event dicts
            - confidence: Per-sample confidence scores
        """
        n = len(anomaly_scores)

        # ---- Compute MEWS component scores ----
        hr = signals["hr"]
        spo2 = signals["spo2"]
        sbp = signals["sbp"]

        hr_scores = np.array([self._score_vital(v, self.HR_SCORES) for v in hr])
        spo2_scores = np.array([self._score_vital(v, self.SPO2_SCORES) for v in spo2])
        sbp_scores = np.array([self._score_vital(v, self.SBP_SCORES) for v in sbp])

        # ---- Compute trend modifier ----
        trend_scores, all_slopes = self.trend_analyzer.compute_trend_scores(signals)
        trend_component = np.round(trend_scores * 3).astype(int)  # 0-3

        # ---- Compute anomaly boost ----
        anomaly_boost = np.round(anomaly_scores * 2).astype(int)  # 0-2

        # ---- Total risk score ----
        risk_scores = (
            hr_scores + spo2_scores + sbp_scores +
            trend_component + anomaly_boost
        )
        risk_scores = np.clip(risk_scores, 0, 14)

        # ---- Risk levels ----
        risk_levels = np.zeros(n, dtype=int)
        for i in range(n):
            level = self.classify_risk_level(risk_scores[i])
            if level == "GREEN":
                risk_levels[i] = 0
            elif level == "AMBER":
                risk_levels[i] = 1
            else:
                risk_levels[i] = 2

        # ---- Confidence estimation ----
        confidence = self.confidence_estimator.estimate_confidence(
            anomaly_scores, sqi, detection_details, signals
        )

        # ---- Generate alerts ----
        alerts = self._generate_alerts(
            risk_scores, risk_levels, confidence, anomaly_flags, signals, sqi
        )

        return risk_scores, risk_levels, alerts, confidence

    def _generate_alerts(
        self,
        risk_scores: np.ndarray,
        risk_levels: np.ndarray,
        confidence: np.ndarray,
        anomaly_flags: np.ndarray,
        signals: Dict[str, np.ndarray],
        sqi: Dict[str, np.ndarray],
    ) -> List[Dict]:
        """Generate alert events from risk scores and confidence.

        Alert logic:
        1. Alert fires on transitions: GREEN→AMBER, GREEN→RED, AMBER→RED
        2. Alert suppressed if confidence < suppress_threshold
        3. Cooldown prevents re-alerting at same level within N seconds
        4. RED alerts are NEVER fully suppressed (safety override)

        Returns:
            List of alert dicts with timestamp, level, components, rationale
        """
        alerts = []
        suppress_thresh = self.confidence_estimator.suppress_below
        prev_level = 0
        last_alert_idx = -self.cooldown_seconds  # Allow first alert immediately

        for i in range(len(risk_scores)):
            current_level = risk_levels[i]

            # Check for level transition (escalation)
            if current_level > prev_level:
                level_name = ["GREEN", "AMBER", "RED"][current_level]

                # Cooldown check
                if (i - last_alert_idx) < self.cooldown_seconds and current_level < 2:
                    prev_level = current_level
                    continue

                # Confidence check (RED alerts bypass suppression)
                if confidence[i] < suppress_thresh and current_level < 2:
                    # Suppressed due to low confidence
                    alerts.append({
                        "timestamp_s": float(i),
                        "risk_level": level_name,
                        "risk_score": int(risk_scores[i]),
                        "confidence": float(confidence[i]),
                        "action": "SUPPRESSED",
                        "reason": f"Low confidence ({confidence[i]:.2f} < {suppress_thresh})",
                        "vitals": {
                            "hr": float(signals["hr"][i]),
                            "spo2": float(signals["spo2"][i]),
                            "sbp": float(signals["sbp"][i]),
                            "dbp": float(signals["dbp"][i]),
                        },
                    })
                else:
                    # Alert fires
                    overall_sqi = min(
                        float(sqi[k][i]) for k in sqi if k in ("hr", "spo2", "sbp", "dbp")
                    ) if sqi else 1.0

                    alerts.append({
                        "timestamp_s": float(i),
                        "risk_level": level_name,
                        "risk_score": int(risk_scores[i]),
                        "confidence": float(confidence[i]),
                        "action": "ALERT",
                        "signal_quality": overall_sqi,
                        "anomaly_detected": bool(anomaly_flags[i]),
                        "vitals": {
                            "hr": float(signals["hr"][i]),
                            "spo2": float(signals["spo2"][i]),
                            "sbp": float(signals["sbp"][i]),
                            "dbp": float(signals["dbp"][i]),
                        },
                    })
                    last_alert_idx = i

            # Check for de-escalation
            elif current_level < prev_level:
                level_name = ["GREEN", "AMBER", "RED"][current_level]
                alerts.append({
                    "timestamp_s": float(i),
                    "risk_level": level_name,
                    "risk_score": int(risk_scores[i]),
                    "confidence": float(confidence[i]),
                    "action": "DE_ESCALATED",
                    "vitals": {
                        "hr": float(signals["hr"][i]),
                        "spo2": float(signals["spo2"][i]),
                        "sbp": float(signals["sbp"][i]),
                        "dbp": float(signals["dbp"][i]),
                    },
                })

            prev_level = current_level

        return alerts
