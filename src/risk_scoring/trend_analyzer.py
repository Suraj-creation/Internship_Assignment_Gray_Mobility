"""
Trend Analyzer — Detects rate-of-change patterns in vital signs.

Implements slope estimation, acceleration detection, and deviation-from-baseline
analysis. Used by the risk scoring module to add trend modifiers.
"""

import numpy as np
from typing import Dict, Tuple


class TrendAnalyzer:
    """Analyzes vital sign trends using rate-of-change and slope estimation.

    Clinical rationale:
    - A patient with HR at 105 and RISING is more concerning than HR at 105 and STABLE
    - SpO2 dropping at 1%/min is an emergency; stable at 92% may be normal for COPD
    - Trend direction adds critical context that instantaneous values miss
    """

    def __init__(self, config: dict):
        trend_cfg = config.get("trend", {})
        self.slope_mild = trend_cfg.get("slope_mild", 0.02)
        self.slope_moderate = trend_cfg.get("slope_moderate", 0.05)
        self.slope_severe = trend_cfg.get("slope_severe", 0.1)

    def compute_slopes(
        self,
        signal: np.ndarray,
        window_sizes: list = None,
    ) -> Dict[str, np.ndarray]:
        """Compute slopes at multiple time scales.

        Args:
            signal: Input signal
            window_sizes: List of window sizes in samples

        Returns:
            Dict mapping f"slope_{window_size}" → slope array
        """
        if window_sizes is None:
            window_sizes = [30, 60, 300]  # 30s, 1min, 5min

        n = len(signal)
        slopes = {}

        for ws in window_sizes:
            slope_arr = np.zeros(n)
            half = ws // 2

            for i in range(half, n - half):
                window = signal[i - half:i + half]
                valid = window[np.isfinite(window)]

                if len(valid) < half:
                    continue

                x = np.arange(len(valid))
                if x.std() > 0:
                    slope_arr[i] = np.polyfit(x, valid, 1)[0]

            slopes[f"slope_{ws}s"] = slope_arr

        return slopes

    def classify_trend(self, slope: float) -> Tuple[str, int]:
        """Classify a slope value into a clinical trend category.

        Returns:
            Tuple of (trend_label, trend_score)
        """
        abs_slope = abs(slope)
        if abs_slope < self.slope_mild:
            return "stable", 0
        elif abs_slope < self.slope_moderate:
            direction = "rising" if slope > 0 else "falling"
            return f"mildly_{direction}", 1
        elif abs_slope < self.slope_severe:
            direction = "rising" if slope > 0 else "falling"
            return f"moderately_{direction}", 2
        else:
            direction = "rising" if slope > 0 else "falling"
            return f"rapidly_{direction}", 3

    def compute_trend_scores(
        self,
        signals: Dict[str, np.ndarray],
        window_size: int = 60,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Compute per-sample trend scores for all vitals.

        Trend scoring is directionally aware:
        - HR rising → concerning (tachycardia)
        - HR falling sharply → concerning (bradycardia)
        - SpO2 falling → always concerning
        - SBP falling → concerning (shock)

        Returns:
            Tuple of (combined_trend_score, per_channel_slopes)
        """
        n = len(list(signals.values())[0])
        combined = np.zeros(n)
        all_slopes = {}

        # Concerning directions for each vital
        concerning_direction = {
            "hr": "both",    # Both tachy and brady are concerning
            "spo2": "falling",  # Only falling SpO2 is concerning
            "sbp": "falling",   # Only falling SBP is concerning (shock)
            "dbp": "falling",
        }

        for sig_type, signal in signals.items():
            if sig_type not in concerning_direction:
                continue

            slopes = self.compute_slopes(signal, [window_size])
            slope_key = f"slope_{window_size}s"
            slope_arr = slopes[slope_key]
            all_slopes[sig_type] = slope_arr

            direction = concerning_direction[sig_type]
            for i in range(n):
                _, score = self.classify_trend(slope_arr[i])

                if direction == "falling" and slope_arr[i] >= 0:
                    score = 0  # Rising is not concerning for this vital
                elif direction == "rising" and slope_arr[i] <= 0:
                    score = 0

                combined[i] = max(combined[i], score / 3.0)  # Normalize to 0-1

        return combined, all_slopes
