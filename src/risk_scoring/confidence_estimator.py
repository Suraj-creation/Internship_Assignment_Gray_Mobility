"""
Confidence Estimator — Calibrated confidence scores for anomaly alerts.

Combines multiple signals to estimate how confident we should be in an
anomaly detection result. This is critical for deciding whether to alert
the paramedic or suppress a potentially false alarm.

Confidence is NOT the same as the anomaly score:
- Anomaly score = "how anomalous does this look?"
- Confidence = "how much can we trust the anomaly score?"

High anomaly score + low confidence → "something looks off but the data is noisy"
High anomaly score + high confidence → "definite alert, high-quality data confirms"
"""

import numpy as np
from typing import Dict, Optional


class ConfidenceEstimator:
    """Estimates confidence in anomaly detection results.

    Factors that reduce confidence:
    1. Low Signal Quality Index (noisy/artifacted data)
    2. Disagreement between detection methods
    3. Low data completeness (missing values)
    4. Pattern matches known false-positive scenarios

    Factors that increase confidence:
    1. High SQI across all channels
    2. Multiple methods agree
    3. Anomaly persists over multiple time steps
    4. Multiple vitals affected simultaneously (physiological coupling)
    """

    def __init__(self, config: dict):
        conf_cfg = config.get("confidence", {})
        self.suppress_below = conf_cfg.get("suppress_below", 0.4)
        self.low_threshold = conf_cfg.get("low_confidence_threshold", 0.6)
        self.high_threshold = conf_cfg.get("high_confidence_threshold", 0.85)

    def estimate_confidence(
        self,
        anomaly_scores: np.ndarray,
        sqi: Dict[str, np.ndarray],
        detection_details: Dict,
        signals: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """Compute per-sample confidence scores.

        Args:
            anomaly_scores: Ensemble anomaly scores (0-1)
            sqi: Per-channel SQI scores
            detection_details: Detail dict from ensemble detector
            signals: Original vital sign signals

        Returns:
            Confidence array (0-1)
        """
        n = len(anomaly_scores)
        confidence = np.ones(n) * 0.5  # Start at neutral

        # ---- Factor 1: Signal Quality (most important) ----
        overall_sqi = np.ones(n)
        for sig_type in sqi:
            overall_sqi = np.minimum(overall_sqi, sqi[sig_type])

        # SQI directly contributes to confidence
        confidence = 0.3 * overall_sqi + 0.7 * confidence

        # ---- Factor 2: Detector Agreement ----
        stat_scores = detection_details.get("statistical", {}).get("scores", np.zeros(n))
        ml_scores = detection_details.get("ml", {}).get("scores_combined", np.zeros(n))

        # Agreement score: both high or both low → high agreement
        agreement = 1 - np.abs(stat_scores - ml_scores)
        confidence += 0.15 * agreement

        # ---- Factor 3: Persistence ----
        # Anomalies that persist over multiple samples are more reliable
        persistence = self._compute_persistence(anomaly_scores, window=10)
        confidence += 0.1 * persistence

        # ---- Factor 4: Multi-vital involvement ----
        # If multiple vitals are simultaneously anomalous, it's likely real
        n_vitals_affected = self._count_affected_vitals(
            detection_details.get("statistical", {}).get("detail", {})
        )
        multi_vital_bonus = np.clip(n_vitals_affected / 3.0, 0, 1) * 0.1
        confidence += multi_vital_bonus

        # ---- Factor 5: Data completeness ----
        completeness = np.ones(n)
        for sig_type in ("hr", "spo2", "sbp", "dbp"):
            if sig_type in signals:
                completeness *= np.isfinite(signals[sig_type]).astype(float)
        confidence *= (0.5 + 0.5 * completeness)

        # Normalize to [0, 1]
        confidence = np.clip(confidence, 0, 1)

        return confidence

    def _compute_persistence(self, scores: np.ndarray, window: int = 10) -> np.ndarray:
        """Compute how persistent an anomaly signal is over a window.

        A single-sample spike is likely noise; a sustained elevation is real.
        """
        n = len(scores)
        persistence = np.zeros(n)

        for i in range(n):
            start = max(0, i - window)
            end = min(n, i + 1)
            window_scores = scores[start:end]
            # Fraction of window that exceeds 50% of current score
            if scores[i] > 0.1:
                threshold = scores[i] * 0.5
                persistence[i] = np.mean(window_scores > threshold)

        return persistence

    def _count_affected_vitals(self, stat_detail: Dict) -> np.ndarray:
        """Count how many vital signs have elevated channel scores.

        If only HR is high = might be artifact on HR sensor
        If HR + SpO2 + BP all abnormal = likely real clinical event
        """
        if not stat_detail:
            return np.zeros(1)

        n = None
        affected_count = None

        for sig_type, detail in stat_detail.items():
            scores = detail.get("channel_score", np.array([]))
            if len(scores) == 0:
                continue

            if n is None:
                n = len(scores)
                affected_count = np.zeros(n)

            affected_count += (scores > 0.3).astype(float)

        return affected_count if affected_count is not None else np.zeros(1)

    def classify_confidence(self, confidence: float) -> str:
        """Classify a confidence value into a clinical action level."""
        if confidence < self.suppress_below:
            return "SUPPRESS"
        elif confidence < self.low_threshold:
            return "LOW"
        elif confidence < self.high_threshold:
            return "MODERATE"
        else:
            return "HIGH"
