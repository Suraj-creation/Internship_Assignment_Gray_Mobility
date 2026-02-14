"""
Signal Quality Index (SQI) — Per-Channel Signal Reliability Assessment.

Computes a quality score (0.0 to 1.0) for each vital sign channel in each
time window. This is critical for downstream decision-making:
- Low SQI → suppress anomaly alerts (probably artifact, not real event)
- High SQI → trust the signal for clinical decisions

SQI components:
1. Range check: Is the value within physiological bounds?
2. Rate-of-change check: Is the change rate physiologically possible?
3. Noise floor check: Is the signal variability within expected sensor noise?
4. Completeness check: What fraction of the window has valid data?
"""

import numpy as np
from typing import Dict


class SignalQualityIndex:
    """Computes per-channel, per-window Signal Quality Index (SQI).

    The SQI is a weighted composite of four quality dimensions,
    each scoring 0.0 (worst) to 1.0 (best).

    Design rationale:
    - We use multiple independent quality checks because no single metric
      captures all failure modes (e.g., a flat-line from disconnection
      passes the range check but fails the variability check)
    - Weights are tuned for ambulance context where motion artifacts
      are the dominant noise source
    """

    # Physiological bounds (hard limits for plausibility)
    BOUNDS = {
        "hr":  {"min": 20, "max": 250, "max_rate": 30},    # max 30 BPM/s change
        "spo2": {"min": 40, "max": 100, "max_rate": 10},    # max 10%/s change
        "sbp": {"min": 40, "max": 300, "max_rate": 40},     # max 40 mmHg/s
        "dbp": {"min": 20, "max": 200, "max_rate": 30},     # max 30 mmHg/s
    }

    # Expected noise floors (typical sensor measurement noise std)
    EXPECTED_NOISE = {
        "hr": 1.5,
        "spo2": 0.8,
        "sbp": 3.0,
        "dbp": 2.0,
    }

    # SQI component weights
    WEIGHTS = {
        "range": 0.3,
        "rate": 0.3,
        "noise": 0.2,
        "completeness": 0.2,
    }

    def __init__(self, window_size: int = 10):
        """
        Args:
            window_size: Number of samples per SQI computation window
        """
        self.window_size = window_size

    def compute_range_quality(self, window: np.ndarray, signal_type: str) -> float:
        """Fraction of samples within physiological bounds."""
        bounds = self.BOUNDS.get(signal_type, {"min": -np.inf, "max": np.inf})
        valid = np.isfinite(window)
        if not valid.any():
            return 0.0
        in_range = (window[valid] >= bounds["min"]) & (window[valid] <= bounds["max"])
        return float(in_range.mean())

    def compute_rate_quality(self, window: np.ndarray, signal_type: str) -> float:
        """Fraction of consecutive differences within plausible rate-of-change."""
        bounds = self.BOUNDS.get(signal_type, {"max_rate": np.inf})
        max_rate = bounds["max_rate"]
        valid = np.isfinite(window)
        if valid.sum() < 2:
            return 0.0
        diffs = np.abs(np.diff(window[valid]))
        plausible = diffs <= max_rate
        return float(plausible.mean())

    def compute_noise_quality(self, window: np.ndarray, signal_type: str) -> float:
        """Assess whether noise level is within expected sensor characteristics.

        Too much noise → poor signal quality (artifact)
        Too little noise → possible flat-line (sensor disconnect holding last value)
        """
        expected_noise = self.EXPECTED_NOISE.get(signal_type, 1.0)
        valid = window[np.isfinite(window)]
        if len(valid) < 3:
            return 0.0

        actual_noise = np.std(valid)

        # Penalty for excessive noise (artifact)
        if actual_noise > 5 * expected_noise:
            noise_score = max(0, 1 - (actual_noise - 5 * expected_noise) / (10 * expected_noise))
        # Penalty for suspiciously low noise (flat-line)
        elif actual_noise < 0.01 * expected_noise:
            noise_score = 0.3  # Flat signals are suspicious
        else:
            noise_score = 1.0

        return noise_score

    def compute_completeness(self, window: np.ndarray) -> float:
        """Fraction of samples that are finite (not NaN/Inf)."""
        return float(np.isfinite(window).mean())

    def compute_sqi(self, window: np.ndarray, signal_type: str) -> float:
        """Compute composite SQI for a single window of a single signal.

        Args:
            window: Signal values for this window
            signal_type: One of 'hr', 'spo2', 'sbp', 'dbp'

        Returns:
            SQI score between 0.0 (unreliable) and 1.0 (high quality)
        """
        range_q = self.compute_range_quality(window, signal_type)
        rate_q = self.compute_rate_quality(window, signal_type)
        noise_q = self.compute_noise_quality(window, signal_type)
        complete_q = self.compute_completeness(window)

        sqi = (
            self.WEIGHTS["range"] * range_q +
            self.WEIGHTS["rate"] * rate_q +
            self.WEIGHTS["noise"] * noise_q +
            self.WEIGHTS["completeness"] * complete_q
        )

        return float(np.clip(sqi, 0, 1))

    def compute_all_sqi(
        self,
        signals: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """Compute SQI for all signal channels across all windows.

        Args:
            signals: Dict mapping signal_type → signal array

        Returns:
            Dict mapping signal_type → SQI array (same length as input,
            each sample gets the SQI of its containing window)
        """
        n_samples = len(list(signals.values())[0])
        sqi_arrays = {}

        for sig_type, signal in signals.items():
            if sig_type not in self.BOUNDS:
                continue

            sqi = np.ones(n_samples)  # Default to good quality

            for start in range(0, n_samples, self.window_size):
                end = min(start + self.window_size, n_samples)
                window = signal[start:end]
                window_sqi = self.compute_sqi(window, sig_type)
                sqi[start:end] = window_sqi

            sqi_arrays[sig_type] = sqi

        return sqi_arrays
