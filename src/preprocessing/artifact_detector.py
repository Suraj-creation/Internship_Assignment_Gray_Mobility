"""
Artifact Detector — Multi-Method Pipeline for Identifying Sensor Artifacts.

This module implements EXPLICIT artifact handling BEFORE anomaly detection,
as required by the assignment (Part 1B). It's not just preprocessing —
it's a safety-critical component that prevents false alerts from noisy data.

Detection methods:
1. Signal Quality Index (SQI) — per-channel reliability scoring
2. Motion-Correlation Analysis — cross-correlation between vitals and motion
3. Hampel Filter — robust statistical outlier detection
4. Physiological Plausibility — hard boundary violations
5. Flatline Detection — sensor disconnection (held last value)

Output:
- Cleaned signals (artifacts replaced with interpolated/median values)
- Artifact mask per channel
- Overall signal quality report
"""

import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional
from .signal_quality import SignalQualityIndex
from .filters import hampel_filter, moving_median_filter, interpolate_gaps


class ArtifactDetector:
    """Multi-method artifact detection pipeline.

    Design philosophy:
    - Multiple independent methods reduce false negatives (missed artifacts)
    - Each method targets a different artifact type
    - Union of all detections forms the final artifact mask
    - Conservative: if ANY method flags a sample, it's treated as artifact

    Safety note:
    - We NEVER discard samples with overlapping real events + artifacts
    - The downstream anomaly detector receives both clean signals AND
      the artifact mask, allowing it to reduce confidence during flagged periods
    """

    def __init__(self, config: dict):
        """
        Args:
            config: artifact_detection section from default.yaml
        """
        self.config = config
        self.sqi = SignalQualityIndex(
            window_size=config.get("sqi_window_seconds", 10)
        )
        self.sqi_threshold = config.get("sqi_threshold", 0.6)
        self.hampel_window = config.get("hampel_window", 11)
        self.hampel_threshold = config.get("hampel_threshold", 3.0)
        self.motion_corr_lag = config.get("motion_correlation_lag_max", 3)
        self.motion_corr_thresh = config.get("motion_correlation_threshold", 0.6)
        self.max_interp_gap = config.get("max_interpolation_gap_s", 5)
        self.plausibility = config.get("plausibility", {})

    def detect_sqi_artifacts(
        self,
        signals: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """Detect artifacts using Signal Quality Index.

        Low SQI windows indicate unreliable data from any cause.

        Returns:
            Dict of boolean masks per channel (True = artifact)
        """
        sqi_scores = self.sqi.compute_all_sqi(signals)
        masks = {}
        for sig_type, scores in sqi_scores.items():
            masks[sig_type] = scores < self.sqi_threshold
        return masks, sqi_scores

    def detect_motion_artifacts(
        self,
        signals: Dict[str, np.ndarray],
        motion: np.ndarray,
    ) -> Dict[str, np.ndarray]:
        """Detect motion-correlated artifacts using cross-correlation.

        If a vital sign change is highly correlated with a motion spike
        (within max lag), it's likely an artifact rather than a real event.

        This is the KEY differentiator from threshold-based systems:
        a real desaturation won't correlate with vehicle bumps.
        """
        masks = {}
        n = len(motion)

        if len(motion) > 0:
            motion_thresh = np.percentile(motion, 80)
        else:
            motion_thresh = 0

        for sig_type, signal in signals.items():
            if sig_type not in ("hr", "spo2", "sbp", "dbp"):
                continue

            mask = np.zeros(n, dtype=bool)

            # Compute signal rate-of-change
            sig_diff = np.abs(np.diff(signal, prepend=signal[0]))

            # Window-based cross-correlation
            window_size = 10  # 10-second analysis window
            for start in range(0, n - window_size, window_size // 2):
                end = min(start + window_size, n)
                sig_window = sig_diff[start:end]
                mot_window = motion[start:end]

                # Skip if either signal is flat
                if sig_window.std() < 1e-6 or mot_window.std() < 1e-6:
                    continue

                # Normalized cross-correlation with lags
                sig_norm = (sig_window - sig_window.mean()) / sig_window.std()
                mot_norm = (mot_window - mot_window.mean()) / mot_window.std()

                max_corr = 0
                for lag in range(-self.motion_corr_lag, self.motion_corr_lag + 1):
                    if lag >= 0:
                        corr_vals = sig_norm[lag:] * mot_norm[:len(sig_norm) - lag]
                    else:
                        corr_vals = sig_norm[:lag] * mot_norm[-lag:]
                    if len(corr_vals) > 0:
                        corr = np.abs(np.mean(corr_vals))
                        max_corr = max(max_corr, corr)

                # High correlation with motion → artifact
                if max_corr > self.motion_corr_thresh:
                    # Only flag samples where motion is actually elevated
                    high_motion = motion[start:end] > motion_thresh
                    mask[start:end] |= high_motion

            masks[sig_type] = mask

        return masks

    def detect_statistical_outliers(
        self,
        signals: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """Detect outliers using the Hampel identifier.

        Robust to the very outliers it's trying to detect (unlike z-score).
        """
        masks = {}
        cleaned = {}

        for sig_type, signal in signals.items():
            if sig_type not in ("hr", "spo2", "sbp", "dbp"):
                continue

            filtered, outlier_idx = hampel_filter(
                signal, window_size=self.hampel_window, threshold=self.hampel_threshold
            )
            mask = np.zeros(len(signal), dtype=bool)
            if len(outlier_idx) > 0:
                mask[outlier_idx] = True
            masks[sig_type] = mask
            cleaned[sig_type] = filtered

        return masks, cleaned

    def detect_plausibility_violations(
        self,
        signals: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """Flag samples outside physiological plausibility bounds.

        Hard boundaries that NO real patient can violate:
        - HR of 300 BPM is impossible
        - SpO2 of 110% is impossible
        - These indicate sensor malfunction, not patient deterioration
        """
        bounds = self.plausibility
        masks = {}

        limit_map = {
            "hr": ("hr_min", "hr_max"),
            "spo2": ("spo2_min", "spo2_max"),
            "sbp": ("sbp_min", "sbp_max"),
            "dbp": ("dbp_min", "dbp_max"),
        }

        for sig_type, (min_key, max_key) in limit_map.items():
            if sig_type in signals:
                low = bounds.get(min_key, -np.inf)
                high = bounds.get(max_key, np.inf)
                mask = (signals[sig_type] < low) | (signals[sig_type] > high)
                masks[sig_type] = mask

        return masks

    def detect_flatlines(
        self,
        signals: Dict[str, np.ndarray],
        min_flatline_duration: int = 5,
    ) -> Dict[str, np.ndarray]:
        """Detect sensor disconnection (flatline / held-value).

        When a sensor disconnects, it often holds the last valid reading.
        Real vital signs always have some micro-variability, so a perfectly
        flat signal over multiple seconds is a strong disconnection indicator.
        """
        masks = {}

        for sig_type, signal in signals.items():
            if sig_type not in ("hr", "spo2", "sbp", "dbp"):
                continue

            mask = np.zeros(len(signal), dtype=bool)
            diffs = np.abs(np.diff(signal, prepend=signal[0]))

            # Find runs of zero difference
            flat_run = 0
            for i in range(len(diffs)):
                if diffs[i] < 1e-4:
                    flat_run += 1
                else:
                    if flat_run >= min_flatline_duration:
                        mask[i - flat_run:i] = True
                    flat_run = 0

            # Handle trailing flatline
            if flat_run >= min_flatline_duration:
                mask[len(diffs) - flat_run:] = True

            masks[sig_type] = mask

        return masks

    def process(
        self,
        df: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Run the full artifact detection pipeline.

        This is the main entry point. It:
        1. Runs all detection methods
        2. Combines artifact masks (union)
        3. Cleans signals by replacing artifacts with median-filtered values
        4. Interpolates short gaps
        5. Computes final SQI

        Args:
            df: Raw patient DataFrame with columns: hr, spo2, sbp, dbp, motion

        Returns:
            Tuple of:
            - cleaned_df: DataFrame with cleaned signal columns added
            - combined_masks: Dict of per-channel boolean artifact masks
            - sqi_scores: Dict of per-channel SQI scores (0-1)
        """
        signals = {
            "hr": df["hr"].values.copy(),
            "spo2": df["spo2"].values.copy(),
            "sbp": df["sbp"].values.copy(),
            "dbp": df["dbp"].values.copy(),
        }
        motion = df["motion"].values.copy()

        # ---- Step 1: Run all detectors ----
        sqi_masks, sqi_scores = self.detect_sqi_artifacts(signals)
        motion_masks = self.detect_motion_artifacts(signals, motion)
        stat_masks, stat_cleaned = self.detect_statistical_outliers(signals)
        plaus_masks = self.detect_plausibility_violations(signals)
        flat_masks = self.detect_flatlines(signals)

        # ---- Step 2: Combine masks (union — conservative) ----
        combined_masks = {}
        for sig_type in ("hr", "spo2", "sbp", "dbp"):
            combined = np.zeros(len(df), dtype=bool)
            for mask_set in [sqi_masks, motion_masks, stat_masks, plaus_masks, flat_masks]:
                if sig_type in mask_set:
                    combined |= mask_set[sig_type]
            combined_masks[sig_type] = combined

        # ---- Step 3: Clean signals ----
        cleaned_signals = {}
        for sig_type in ("hr", "spo2", "sbp", "dbp"):
            signal = signals[sig_type].copy()
            mask = combined_masks[sig_type]

            # Replace artifacts with Hampel-cleaned values
            if sig_type in stat_cleaned:
                signal[mask] = stat_cleaned[sig_type][mask]

            # Apply moving median for residual smoothing
            signal = moving_median_filter(signal, window_size=5)

            # Interpolate short gaps
            signal, _ = interpolate_gaps(signal, mask, max_gap_length=self.max_interp_gap)

            cleaned_signals[sig_type] = signal

        # ---- Step 4: Recompute SQI on cleaned signals ----
        final_sqi = self.sqi.compute_all_sqi(cleaned_signals)

        # ---- Step 5: Build output DataFrame ----
        cleaned_df = df.copy()
        for sig_type in ("hr", "spo2", "sbp", "dbp"):
            cleaned_df[f"{sig_type}_cleaned"] = np.round(cleaned_signals[sig_type], 1)
            cleaned_df[f"{sig_type}_artifact"] = combined_masks[sig_type].astype(int)
            cleaned_df[f"{sig_type}_sqi"] = np.round(final_sqi.get(sig_type, np.ones(len(df))), 3)

        # Overall SQI (minimum across channels — weakest link)
        all_sqi = np.stack([final_sqi[k] for k in final_sqi], axis=0)
        cleaned_df["overall_sqi"] = np.round(all_sqi.min(axis=0), 3)

        # Summary stats
        n = len(df)
        for sig_type in ("hr", "spo2", "sbp", "dbp"):
            n_art = combined_masks[sig_type].sum()
            pct = 100 * n_art / n
            print(f"  {sig_type}: {n_art} artifact samples ({pct:.1f}%)")

        return cleaned_df, combined_masks, final_sqi

    def detect_and_clean(
        self,
        signals: Dict[str, np.ndarray],
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, float]]:
        """Compatibility wrapper for scripts that pass dicts instead of DataFrames.
        
        Args:
            signals: Dict of vital sign arrays (hr, spo2, sbp, dbp, motion)
            
        Returns:
            Tuple of:
            - cleaned_signals: Dict of cleaned vital sign arrays
            - masks: Dict of artifact masks
            - sqi: Dict of SQI scores
        """
        # Convert dict to DataFrame
        # Ensure all signals have same length
        n = len(list(signals.values())[0])
        data = {}
        for k in ["hr", "spo2", "sbp", "dbp", "motion"]:
            if k in signals:
                data[k] = signals[k]
            else:
                # Handle missing columns if necessary, strictly speaking scripts should provide them
                pass
                
        df = pd.DataFrame(data)
        
        cleaned_df, masks, sqi = self.process(df)
        
        # Extract cleaned signals back to dict
        cleaned_signals = {}
        for col in ["hr", "spo2", "sbp", "dbp"]:
            if f"{col}_cleaned" in cleaned_df.columns:
                cleaned_signals[col] = cleaned_df[f"{col}_cleaned"].values
        
        return cleaned_signals, masks, sqi
