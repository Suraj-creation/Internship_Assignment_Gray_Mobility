"""
Statistical Anomaly Detector — CUSUM + Modified Z-Score.

Implements two complementary statistical methods:
1. Modified Z-Score: Robust point-wise anomaly detection using median/MAD
2. CUSUM (Cumulative Sum): Sequential change-point detection for trends

These methods are interpretable, fast, and don't require training data —
critical for a safety-critical system where model failures must be
traceable to specific decision logic.
"""

import numpy as np
from typing import Dict, Tuple, List
from .windowing import MultiScaleWindowing


class StatisticalDetector:
    """Statistical anomaly detection using CUSUM and Modified Z-Score.

    Why statistical methods first:
    - No training required → works from first patient
    - Fully interpretable → every alert can be traced to a specific rule
    - Fast computation → real-time capable (<1ms per sample)
    - Well-characterized false positive rates → can set safety margins
    """

    def __init__(self, config: dict):
        """
        Args:
            config: anomaly_detection section from config
        """
        stat_cfg = config.get("statistical", {})
        self.zscore_threshold = stat_cfg.get("zscore_threshold", 2.5)
        self.cusum_drift = stat_cfg.get("cusum_drift", 0.75)
        self.cusum_threshold = stat_cfg.get("cusum_threshold", 8.0)
        self.cusum_reset_patience = stat_cfg.get("cusum_reset_patience", 30)
        self.baseline_window = stat_cfg.get("baseline_window", 120)

        # Absolute critical thresholds — safety net for severe values
        # These bypass statistical detection entirely (e.g., SpO2 < 85%)
        critical_cfg = config.get("critical_thresholds", {})
        self.critical_thresholds = {
            "hr": {"low": critical_cfg.get("hr_low", 40), "high": critical_cfg.get("hr_high", 150)},
            "spo2": {"low": critical_cfg.get("spo2_low", 85), "high": critical_cfg.get("spo2_high", 101)},
            "sbp": {"low": critical_cfg.get("sbp_low", 70), "high": critical_cfg.get("sbp_high", 220)},
        }

    def modified_zscore(
        self,
        signal: np.ndarray,
        window_size: int = 60,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Modified Z-Score using median and MAD instead of mean and std.

        Advantages over standard Z-score:
        - Breakdown point of 50% (vs 0% for mean/std)
        - Unaffected by the very outliers it's trying to detect
        - More appropriate for vital signs which may have non-Gaussian tails

        Interpretation:
        - |Z| > 2.5: mild anomaly (95% of normal data is below this)
        - |Z| > 3.5: strong anomaly (99%+ of normal data is below this)

        Args:
            signal: Input signal
            window_size: Window for computing local statistics

        Returns:
            Tuple of (z_scores, anomaly_mask)
        """
        n = len(signal)
        z_scores = np.zeros(n)
        k = 1.4826  # MAD to std conversion factor (for normal distribution)

        half_win = window_size // 2

        for i in range(n):
            start = max(0, i - half_win)
            end = min(n, i + half_win + 1)
            window = signal[start:end]
            valid = window[np.isfinite(window)]

            if len(valid) < 3:
                continue

            median = np.median(valid)
            mad = k * np.median(np.abs(valid - median))

            if mad < 1e-6:
                z_scores[i] = 0  # All values identical — not anomalous
            else:
                z_scores[i] = (signal[i] - median) / mad

        anomaly_mask = np.abs(z_scores) > self.zscore_threshold
        return z_scores, anomaly_mask

    def cusum(
        self,
        signal: np.ndarray,
        target_mean: float = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """CUSUM (Cumulative Sum) control chart for trend detection.

        Detects persistent shifts in the mean level of a signal.
        Unlike threshold-based detection, CUSUM can detect gradual changes
        that stay within normal bounds at any single point but accumulate
        over time — exactly what the assignment asks for ("early warning
        signals, not just threshold breaches").

        Key parameters:
        - drift (k): allowable slack — larger k means less sensitive
        - threshold (h): decision threshold — larger h means fewer false alarms

        Args:
            signal: Input signal
            target_mean: Expected mean (if None, uses first 60 samples)

        Returns:
            Tuple of (cusum_pos, cusum_neg, alarm_mask)
            - cusum_pos: Upper CUSUM statistic (detects increases)
            - cusum_neg: Lower CUSUM statistic (detects decreases)
            - alarm_mask: Boolean mask where alarm is triggered
        """
        n = len(signal)

        # Estimate target mean from initial "normal" period (longer window for stability)
        if target_mean is None:
            init_window = min(self.baseline_window, n // 3)
            target_mean = np.nanmean(signal[:init_window])

        # Estimate signal std from initial period
        init_std = np.nanstd(signal[:min(self.baseline_window, n // 3)])
        if init_std < 1e-6:
            init_std = 1.0

        # Normalize
        normalized = (signal - target_mean) / init_std

        # CUSUM computation with event-aware auto-reset
        # The auto-reset mechanism solves two critical problems:
        # 1. Prevents indefinite accumulation on stable patients (P001/P005 FP reduction)
        # 2. Enables re-detection of repeated events (P003 second desaturation fix)
        cusum_pos = np.zeros(n)
        cusum_neg = np.zeros(n)
        alarm_mask = np.zeros(n, dtype=bool)

        in_alarm = False
        recovery_counter = 0

        for i in range(1, n):
            if np.isfinite(normalized[i]):
                cusum_pos[i] = max(0, cusum_pos[i-1] + normalized[i] - self.cusum_drift)
                cusum_neg[i] = max(0, cusum_neg[i-1] - normalized[i] - self.cusum_drift)
            else:
                cusum_pos[i] = cusum_pos[i-1]
                cusum_neg[i] = cusum_neg[i-1]

            if cusum_pos[i] > self.cusum_threshold or cusum_neg[i] > self.cusum_threshold:
                alarm_mask[i] = True
                in_alarm = True
                recovery_counter = 0
            elif in_alarm:
                # Track recovery: signal returned to near-baseline
                if abs(normalized[i]) < self.cusum_drift * 2:
                    recovery_counter += 1
                else:
                    recovery_counter = 0

                # Reset after sustained recovery — makes detector fresh for
                # subsequent events without carrying stale accumulation
                if recovery_counter >= self.cusum_reset_patience:
                    cusum_pos[i] = 0.0
                    cusum_neg[i] = 0.0
                    in_alarm = False
                    recovery_counter = 0

        return cusum_pos, cusum_neg, alarm_mask

    def detect(
        self,
        signals: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, Dict[str, dict]]:
        """Run statistical detection on all vital sign channels.

        Combines Z-score (point anomalies) and CUSUM (trend shifts)
        for each vital sign. An alert fires if either method triggers
        on any channel.

        Args:
            signals: Dict with keys 'hr', 'spo2', 'sbp', 'dbp'

        Returns:
            Tuple of:
            - combined_anomaly_scores: Per-sample anomaly score (0-1)
            - detail: Dict of per-channel detection details
        """
        n = len(list(signals.values())[0])
        combined_scores = np.zeros(n)
        detail = {}

        for sig_type in ("hr", "spo2", "sbp", "dbp"):
            if sig_type not in signals:
                continue

            signal = signals[sig_type]

            # Modified Z-score
            z_scores, z_mask = self.modified_zscore(signal)

            # CUSUM
            cusum_pos, cusum_neg, cusum_mask = self.cusum(signal)

            # Combined per-channel score
            z_component = np.clip(np.abs(z_scores) / self.zscore_threshold - 1, 0, 1)
            cusum_component = np.clip(
                np.maximum(cusum_pos, cusum_neg) / self.cusum_threshold - 0.5, 0, 1
            )
            channel_score = np.maximum(z_component, cusum_component)

            combined_scores = np.maximum(combined_scores, channel_score)

            detail[sig_type] = {
                "z_scores": z_scores,
                "z_mask": z_mask,
                "cusum_pos": cusum_pos,
                "cusum_neg": cusum_neg,
                "cusum_mask": cusum_mask,
                "channel_score": channel_score,
            }

        # Absolute critical threshold — safety net for severe values
        # Catches events like P003's second desaturation (SpO2 < 85%)
        # even when CUSUM/Z-score relative detection fails
        critical_scores = self._absolute_critical_check(signals)
        combined_scores = np.maximum(combined_scores, critical_scores)

        return combined_scores, detail

    def _absolute_critical_check(
        self,
        signals: Dict[str, np.ndarray],
    ) -> np.ndarray:
        """Check absolute physiological thresholds that ALWAYS trigger.

        These are hard safety limits indicating critically dangerous values,
        independent of statistical trend or baseline. Designed as a safety net:
        - SpO2 < 85%: severe hypoxemia (catches repeated COPD desaturation)
        - HR < 40 or > 150: severe brady/tachycardia
        - SBP < 70 or > 220: severe hypo/hypertension

        Score is proportional to severity beyond the threshold, ranging from
        0.7 (at threshold) to 1.0 (deeply beyond threshold).
        """
        n = len(list(signals.values())[0])
        critical_scores = np.zeros(n)

        for sig_type, thresholds in self.critical_thresholds.items():
            if sig_type not in signals:
                continue
            signal = signals[sig_type]
            low = thresholds["low"]
            high = thresholds["high"]

            for i in range(n):
                if np.isfinite(signal[i]):
                    if signal[i] < low:
                        severity = min((low - signal[i]) / max(low * 0.2, 1), 1.0)
                        critical_scores[i] = max(critical_scores[i], 0.7 + 0.3 * severity)
                    elif signal[i] > high:
                        severity = min((signal[i] - high) / max(high * 0.1, 1), 1.0)
                        critical_scores[i] = max(critical_scores[i], 0.7 + 0.3 * severity)

        return critical_scores
