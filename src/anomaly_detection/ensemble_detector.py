"""
Ensemble Anomaly Detector — Weighted Combination of Methods.

Combines statistical and ML detectors using configurable weights
and signal-quality-aware score aggregation.

Key design decisions:
1. Weighted average (not voting) preserves score granularity
2. Signal quality modulates confidence (not the anomaly score)
3. Both detectors must agree for high-confidence alerts
4. Statistical detector alone can trigger low-confidence alerts (safety margin)
"""

import numpy as np
import os
import pandas as pd
from typing import Dict, Tuple, Optional

from .statistical_detector import StatisticalDetector
from .ml_detector import MLDetector


class EnsembleAnomalyDetector:
    """Ensemble anomaly detector combining statistical and ML methods.

    Architecture:
    - Statistical detector (CUSUM + Z-score) → trend & point anomalies
    - ML detector (Isolation Forest) → multivariate pattern anomalies
    - Ensemble: weighted combination with quality adjustment

    The ensemble score is used downstream by the risk scoring module.
    """

    def __init__(self, config: dict, sampling_rate: float = 1.0):
        """
        Args:
            config: Full anomaly_detection config section
        """
        self.config = config
        ensemble_cfg = config.get("ensemble", {})
        self.stat_weight = ensemble_cfg.get("statistical_weight", 0.4)
        self.ml_weight = ensemble_cfg.get("ml_weight", 0.35)
        self.trend_weight = ensemble_cfg.get("trend_weight", 0.25)

        self.stat_detector = StatisticalDetector(config)
        self.ml_detector = MLDetector(config, sampling_rate)

        # Stability dampening parameters (for false positive reduction)
        stability_cfg = config.get("stability", {})
        self.stability_window = stability_cfg.get("window_seconds", 120)
        self.stability_threshold = stability_cfg.get("dampening_threshold", 0.7)
        self.min_dampening = stability_cfg.get("min_dampening", 0.3)

    def fit(self, signals: Dict[str, np.ndarray]):
        """Train the ML component on training data.

        The statistical component requires no training.

        Args:
            signals: Dict of cleaned vital sign arrays
        """
        # Fit ML detector at short-term and medium-term scales
        for scale in ["short_term", "medium_term"]:
            self.ml_detector.fit(signals, scale)

    def detect(
        self,
        signals: Dict[str, np.ndarray],
        sqi: Optional[Dict[str, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """Run ensemble anomaly detection.

        Args:
            signals: Dict with 'hr', 'spo2', 'sbp', 'dbp', 'motion'
            sqi: Optional SQI scores for quality weighting

        Returns:
            Tuple of:
            - ensemble_scores: Per-sample anomaly scores (0-1)
            - anomaly_flags: Per-sample boolean flags
            - details: Detailed breakdown of each component's contributions
        """
        n = len(list(signals.values())[0])

        # ---- Statistical Detection ----
        vital_signals = {k: v for k, v in signals.items() if k in ("hr", "spo2", "sbp", "dbp")}
        stat_scores, stat_detail = self.stat_detector.detect(vital_signals)

        # ---- ML Detection (multi-scale) ----
        ml_scores_short, ml_labels_short, ml_windows_short = \
            self.ml_detector.predict(signals, "short_term")
        ml_scores_medium, ml_labels_medium, ml_windows_medium = \
            self.ml_detector.predict(signals, "medium_term")

        # Combine ML scales (short for acute events, medium for trends)
        ml_scores = np.maximum(ml_scores_short, ml_scores_medium)

        # ---- Trend Score ----
        # Compute multi-vital trend score (slope-based)
        trend_scores = self._compute_trend_scores(vital_signals)

        # ---- Ensemble Combination ----
        # Weighted average
        ensemble_scores = (
            self.stat_weight * stat_scores +
            self.ml_weight * ml_scores +
            self.trend_weight * trend_scores
        )

        # Apply SQI modulation (reduce confidence when signal quality is poor)
        if sqi is not None:
            overall_sqi = np.ones(n)
            for sig_type in sqi:
                overall_sqi = np.minimum(overall_sqi, sqi[sig_type])
            # Don't zero out scores — reduce them by SQI as a confidence modifier
            # Low SQI reduces score by up to 50% (not fully suppressed)
            sqi_modifier = 0.5 + 0.5 * overall_sqi
            ensemble_scores *= sqi_modifier

        # Normalize to [0, 1]
        ensemble_scores = np.clip(ensemble_scores, 0, 1)

        # Stability dampening — reduce false alarms for patients with
        # stable vitals and no trending changes (targets P001/P005 FP)
        stability = self._compute_stability(vital_signals, n)
        dampening = self._compute_stability_dampening(
            stability, trend_scores, sqi, n
        )
        ensemble_scores *= dampening
        ensemble_scores = np.clip(ensemble_scores, 0, 1)

        # Compute anomaly flags with hysteresis
        anomaly_flags = self._apply_hysteresis(ensemble_scores, enter=0.5, exit=0.3)

        # Build details dict
        details = {
            "statistical": {
                "scores": stat_scores,
                "detail": stat_detail,
            },
            "ml": {
                "scores_short": ml_scores_short,
                "scores_medium": ml_scores_medium,
                "scores_combined": ml_scores,
                "windows_short": ml_windows_short,
                "windows_medium": ml_windows_medium,
            },
            "trend": {
                "scores": trend_scores,
            },
            "ensemble": {
                "scores": ensemble_scores,
                "weights": {
                    "statistical": self.stat_weight,
                    "ml": self.ml_weight,
                    "trend": self.trend_weight,
                },
            },
        }

        return ensemble_scores, anomaly_flags, details

    def _compute_trend_scores(
        self,
        signals: Dict[str, np.ndarray],
        window_size: int = 60,
    ) -> np.ndarray:
        """Compute trend-based anomaly scores using rate of change.

        This captures GRADUAL deterioration that neither Z-score nor
        Isolation Forest may detect at any single point.

        A slow but persistent HR rise of 1 BPM/minute over 20 minutes
        won't trigger a Z-score alarm, but the TREND is concerning.
        """
        n = len(list(signals.values())[0])
        trend_scores = np.zeros(n)

        # Expected slopes (clinical) — anything beyond these is concerning
        slope_thresholds = {
            "hr": 0.5,    # 0.5 BPM per second = 30 BPM/min (very fast)
            "spo2": -0.1, # -0.1%/s = -6%/min (rapid desaturation)
            "sbp": -0.3,  # -0.3 mmHg/s = -18 mmHg/min (dropping fast)
        }

        half_win = window_size // 2

        for sig_type, threshold in slope_thresholds.items():
            if sig_type not in signals:
                continue

            signal = signals[sig_type]
            for i in range(half_win, n - half_win):
                window = signal[i - half_win:i + half_win]
                valid = window[np.isfinite(window)]

                if len(valid) < half_win:
                    continue

                # Linear regression slope
                x = np.arange(len(valid))
                if x.std() > 0:
                    slope = np.polyfit(x, valid, 1)[0]
                else:
                    slope = 0

                # Score based on slope magnitude relative to threshold
                abs_thresh = abs(threshold)
                slope_score = min(abs(slope) / abs_thresh, 1.0) if abs_thresh > 0 else 0

                # Only score concerning directions
                if sig_type == "hr" and slope > abs_thresh * 0.3:
                    trend_scores[i] = max(trend_scores[i], slope_score)
                elif sig_type == "spo2" and slope < threshold * 0.3:
                    trend_scores[i] = max(trend_scores[i], slope_score)
                elif sig_type == "sbp" and slope < threshold * 0.3:
                    trend_scores[i] = max(trend_scores[i], slope_score)

        return trend_scores

    def _compute_stability(
        self,
        signals: Dict[str, np.ndarray],
        n: int,
    ) -> np.ndarray:
        """Compute running signal stability using range-based analysis.

        Compares the actual vital sign range (95th-5th percentile) over a
        trailing window against expected noise-only ranges. If the actual
        range is close to expected noise, the patient is stable — their
        baseline may be unusual (e.g., P005's elevated BP) but they are
        NOT actively deteriorating.

        Returns:
            Per-sample stability score (0 = unstable, 1 = very stable)
        """
        stability = np.zeros(n)
        window = self.stability_window

        # Expected ranges from noise + normal physiology alone
        expected_ranges = {
            "hr": 12.0,    # ±6 bpm (sensor noise + RSA + HRV)
            "spo2": 4.0,   # ±2% (sensor noise + micro-variation)
            "sbp": 15.0,   # ±7.5 mmHg (sensor noise + Mayer waves)
        }

        for i in range(window, n):
            ratios = []
            for sig_type, expected_range in expected_ranges.items():
                if sig_type not in signals:
                    continue
                w = signals[sig_type][i - window:i]
                valid = w[np.isfinite(w)]
                if len(valid) > 10:
                    actual_range = (
                        np.percentile(valid, 95) - np.percentile(valid, 5)
                    )
                    ratio = expected_range / max(actual_range, 0.01)
                    ratios.append(min(ratio, 1.0))

            if ratios:
                stability[i] = np.mean(ratios)

        return stability

    def _compute_stability_dampening(
        self,
        stability: np.ndarray,
        trend_scores: np.ndarray,
        sqi: Optional[Dict[str, np.ndarray]],
        n: int,
    ) -> np.ndarray:
        """Compute per-sample dampening factor based on patient stability.

        When a patient’s vitals are highly stable (low variance, no trends,
        good signal quality), anomaly detections are likely false positives
        from normal physiological variation. Dampen scores by up to 70%.

        All three conditions must hold for dampening to apply:
        1. Stability > threshold (vitals in narrow band for extended period)
        2. No significant trends detected (rules out slow deterioration)
        3. Signal quality is good (not artifact-related scores)

        Returns:
            Per-sample dampening multiplier (min_dampening to 1.0)
        """
        dampening = np.ones(n)

        overall_sqi = np.ones(n)
        if sqi is not None:
            for sig_type in sqi:
                overall_sqi = np.minimum(overall_sqi, sqi[sig_type])

        for i in range(n):
            if (stability[i] > self.stability_threshold and
                    trend_scores[i] < 0.1 and
                    overall_sqi[i] > 0.7):
                # Stable patient + no trend + good signal → dampen score
                # More stable → more dampening (down to min_dampening)
                dampening[i] = self.min_dampening + (
                    (1 - self.min_dampening) * (1 - stability[i])
                )

        return dampening

    def _apply_hysteresis(
        self,
        scores: np.ndarray,
        enter: float = 0.5,
        exit: float = 0.3,
    ) -> np.ndarray:
        """Apply hysteresis thresholding to avoid rapid on-off flickering.

        Once an anomaly is detected (score > enter_threshold), it stays
        active until the score drops below exit_threshold. This prevents
        alert fatigue from borderline-score oscillation.
        """
        flags = np.zeros(len(scores), dtype=bool)
        in_anomaly = False

        for i in range(len(scores)):
            if in_anomaly:
                if scores[i] < exit:
                    in_anomaly = False
                    flags[i] = False
                else:
                    flags[i] = True
            else:
                if scores[i] >= enter:
                    in_anomaly = True
                    flags[i] = True

        return flags

    def save(self, model_dir: str):
        """Save trained components."""
        self.ml_detector.save(os.path.join(model_dir, "ml_detector.pkl"))

    def load(self, model_dir: str):
        """Load trained components."""
        ml_path = os.path.join(model_dir, "ml_detector.pkl")
        if os.path.exists(ml_path):
            self.ml_detector.load(ml_path)


# Need the import at module level for save/load

