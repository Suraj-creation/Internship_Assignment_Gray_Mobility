"""
Domain-Driven Feature Engineering for Ambulance Vital Signs.

Extracts clinically meaningful features from windowed vital sign data.
Features are grouped into categories:
1. Time-domain statistics (mean, std, min, max, range, rate-of-change)
2. Variability metrics (HRV proxies, SpO2 variability)
3. Trend indicators (slope, acceleration, deviation from baseline)
4. Cross-signal features (shock index, MAP, HR-SpO2 correlation)
5. Quality features (SQI, artifact density, data completeness)

Every feature has a clinical justification — no generic feature dump.
"""

import numpy as np
from typing import Dict, List, Optional


class FeatureEngineer:
    """Extracts clinically meaningful features from vital sign windows.

    Design philosophy:
    - Every feature must have a clinical interpretation
    - Features should be robust to moderate noise (use median, IQR over mean, std)
    - Cross-signal features capture physiological coupling
    - Quality features allow the model to self-assess reliability
    """

    def __init__(self):
        self.feature_names: List[str] = []
        self._build_feature_names()

    def _build_feature_names(self):
        """Pre-compute ordered list of feature names."""
        vital_signs = ["hr", "spo2", "sbp", "dbp"]

        # Time-domain per vital
        for vs in vital_signs:
            for stat in ["mean", "median", "std", "iqr", "min", "max",
                         "range", "rate_mean", "rate_max", "slope"]:
                self.feature_names.append(f"{vs}_{stat}")

        # HRV-specific
        self.feature_names.extend(["hr_sdnn", "hr_rmssd", "hr_pnn50"])

        # Cross-signal
        self.feature_names.extend([
            "shock_index",          # HR / SBP — >0.9 indicates shock
            "pulse_pressure",       # SBP - DBP — narrows in shock
            "map",                  # Mean Arterial Pressure
            "hr_spo2_corr",         # Negative correlation → compensatory response
            "rate_product",         # HR × SBP — cardiac workload proxy
        ])

        # Quality
        self.feature_names.extend([
            "motion_mean", "motion_max", "motion_std",
            "data_completeness",
        ])

    def extract_features(
        self,
        window_signals: Dict[str, np.ndarray],
        sqi: Optional[Dict[str, np.ndarray]] = None,
    ) -> np.ndarray:
        """Extract all features from a single multi-signal window.

        Args:
            window_signals: Dict with keys 'hr', 'spo2', 'sbp', 'dbp', 'motion'
            sqi: Optional SQI arrays for quality features

        Returns:
            1D feature vector (order matches self.feature_names)
        """
        features = []
        vital_signs = ["hr", "spo2", "sbp", "dbp"]

        # ---- Time-domain features per vital sign ----
        for vs in vital_signs:
            sig = window_signals.get(vs, np.array([]))
            valid = sig[np.isfinite(sig)] if len(sig) > 0 else np.array([0.0])

            if len(valid) == 0:
                features.extend([np.nan] * 10)
                continue

            features.append(np.mean(valid))                   # mean
            features.append(np.median(valid))                  # median
            features.append(np.std(valid))                     # std
            features.append(np.percentile(valid, 75) - np.percentile(valid, 25))  # IQR
            features.append(np.min(valid))                     # min
            features.append(np.max(valid))                     # max
            features.append(np.max(valid) - np.min(valid))     # range

            # Rate of change (first derivative)
            if len(valid) > 1:
                rates = np.abs(np.diff(valid))
                features.append(np.mean(rates))                # rate_mean
                features.append(np.max(rates))                 # rate_max
            else:
                features.extend([0.0, 0.0])

            # Linear slope (trend indicator)
            if len(valid) > 2:
                x = np.arange(len(valid))
                slope = np.polyfit(x, valid, 1)[0]
                features.append(slope)
            else:
                features.append(0.0)

        # ---- HRV-specific features ----
        hr = window_signals.get("hr", np.array([]))
        valid_hr = hr[np.isfinite(hr)] if len(hr) > 0 else np.array([0.0])

        if len(valid_hr) > 3:
            # SDNN: Standard deviation of NN intervals (beat-to-beat)
            nn_intervals = np.diff(valid_hr)
            features.append(np.std(nn_intervals))                          # hr_sdnn

            # RMSSD: Root mean square of successive differences
            successive_diffs = np.diff(nn_intervals)
            if len(successive_diffs) > 0:
                features.append(np.sqrt(np.mean(successive_diffs ** 2)))   # hr_rmssd
            else:
                features.append(0.0)

            # pNN50: Percentage of successive differences > 50ms equivalent
            # (adapted: differences > 5 BPM as proxy at 1Hz sampling)
            if len(nn_intervals) > 0:
                pnn50 = np.mean(np.abs(nn_intervals) > 5) * 100
                features.append(pnn50)                                     # hr_pnn50
            else:
                features.append(0.0)
        else:
            features.extend([0.0, 0.0, 0.0])

        # ---- Cross-signal features ----
        hr_mean = np.nanmean(window_signals.get("hr", [75]))
        sbp_mean = np.nanmean(window_signals.get("sbp", [120]))
        dbp_mean = np.nanmean(window_signals.get("dbp", [80]))
        spo2_arr = window_signals.get("spo2", np.array([]))
        hr_arr = window_signals.get("hr", np.array([]))

        # Shock Index: HR / SBP — values > 0.9 indicate shock
        shock_idx = hr_mean / max(sbp_mean, 1)
        features.append(shock_idx)

        # Pulse Pressure: SBP - DBP — narrows during hemorrhagic shock
        pulse_pressure = sbp_mean - dbp_mean
        features.append(pulse_pressure)

        # Mean Arterial Pressure: DBP + 1/3 * (SBP - DBP) — perfusion indicator
        map_val = dbp_mean + (sbp_mean - dbp_mean) / 3
        features.append(map_val)

        # HR-SpO2 correlation — negative correlation during compensatory tachycardia
        if len(hr_arr) > 3 and len(spo2_arr) > 3:
            min_len = min(len(hr_arr), len(spo2_arr))
            valid_mask = np.isfinite(hr_arr[:min_len]) & np.isfinite(spo2_arr[:min_len])
            if valid_mask.sum() > 3:
                corr = np.corrcoef(hr_arr[:min_len][valid_mask],
                                   spo2_arr[:min_len][valid_mask])[0, 1]
                features.append(corr if np.isfinite(corr) else 0.0)
            else:
                features.append(0.0)
        else:
            features.append(0.0)

        # Rate Pressure Product: HR × SBP — myocardial oxygen demand
        features.append(hr_mean * sbp_mean)

        # ---- Motion / Quality features ----
        motion = window_signals.get("motion", np.array([0.0]))
        valid_motion = motion[np.isfinite(motion)]
        features.append(np.mean(valid_motion) if len(valid_motion) > 0 else 0.0)
        features.append(np.max(valid_motion) if len(valid_motion) > 0 else 0.0)
        features.append(np.std(valid_motion) if len(valid_motion) > 0 else 0.0)

        # Data completeness
        total = sum(len(window_signals.get(vs, [])) for vs in vital_signs)
        valid_total = sum(np.isfinite(window_signals.get(vs, [])).sum() for vs in vital_signs)
        completeness = valid_total / max(total, 1)
        features.append(completeness)

        return np.array(features, dtype=np.float64)

    def extract_features_batch(
        self,
        windows: list,
    ) -> np.ndarray:
        """Extract features for a batch of windows.

        Args:
            windows: List of (start, end, window_signals) tuples

        Returns:
            2D array of shape (n_windows, n_features)
        """
        feature_matrix = []
        for start, end, window_signals in windows:
            feat = self.extract_features(window_signals)
            feature_matrix.append(feat)

        matrix = np.array(feature_matrix)
        # Replace NaN with 0 for model compatibility
        matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
        return matrix

    @property
    def n_features(self) -> int:
        return len(self.feature_names)
