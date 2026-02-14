"""
Machine Learning Anomaly Detector — Isolation Forest.

Uses Isolation Forest for multivariate anomaly detection on engineered features.
This complements the statistical detector by capturing cross-signal patterns
that univariate methods miss (e.g., HR rising while SpO2 drops simultaneously).

Why Isolation Forest:
- Works well with mixed feature types and scales
- Naturally handles multivariate anomalies
- No assumption of feature distribution
- Provides anomaly scores, not just binary labels
- Fast training and inference
- Interpretable through feature importance
"""

import numpy as np
import pickle
import os
from typing import Dict, Tuple, Optional
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .feature_engineering import FeatureEngineer
from .windowing import MultiScaleWindowing


class MLDetector:
    """Isolation Forest based multivariate anomaly detector.

    Pipeline:
    1. Extract multi-scale windowed features using FeatureEngineer
    2. Standardize features
    3. Fit Isolation Forest on "normal" data (or full data if unsupervised)
    4. Score new windows for anomalousness

    The detector is designed to work at multiple temporal scales,
    with each scale tuned for different event types.
    """

    def __init__(self, config: dict, sampling_rate: float = 1.0):
        """
        Args:
            config: Full anomaly_detection config section
        """
        if_cfg = config.get("isolation_forest", {})
        self.n_estimators = if_cfg.get("n_estimators", 100)
        self.contamination = if_cfg.get("contamination", 0.05)
        self.random_state = if_cfg.get("random_state", 42)

        self.feature_engineer = FeatureEngineer()
        self.windowing = MultiScaleWindowing(config, sampling_rate)

        self.models: Dict[str, IsolationForest] = {}
        self.scalers: Dict[str, StandardScaler] = {}
        self.is_fitted = False

    def fit(
        self,
        signals: Dict[str, np.ndarray],
        scale_name: str = "short_term",
    ):
        """Fit the Isolation Forest on training data.

        In our semi-supervised setup, we fit on all data (including anomalies)
        since the contamination parameter tells IF to expect ~5% anomalies.

        Args:
            signals: Dict of vital sign arrays (hr, spo2, sbp, dbp, motion)
            scale_name: Temporal scale for windowing
        """
        windows = self.windowing.extract_multi_signal_windows(signals, scale_name)
        features = self.feature_engineer.extract_features_batch(windows)

        if len(features) == 0:
            return

        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)

        model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        model.fit(features_scaled)

        self.models[scale_name] = model
        self.scalers[scale_name] = scaler
        self.is_fitted = True

    def predict(
        self,
        signals: Dict[str, np.ndarray],
        scale_name: str = "short_term",
    ) -> Tuple[np.ndarray, np.ndarray, list]:
        """Score windows for anomalousness.

        Args:
            signals: Dict of vital sign arrays
            scale_name: Temporal scale

        Returns:
            Tuple of:
            - anomaly_scores: Per-sample scores (0=normal, 1=highly anomalous)
            - anomaly_labels: Per-sample binary labels
            - window_details: List of (start, end, score, features) tuples
        """
        if scale_name not in self.models:
            n = len(list(signals.values())[0])
            return np.zeros(n), np.zeros(n, dtype=bool), []

        windows = self.windowing.extract_multi_signal_windows(signals, scale_name)
        features = self.feature_engineer.extract_features_batch(windows)

        if len(features) == 0:
            n = len(list(signals.values())[0])
            return np.zeros(n), np.zeros(n, dtype=bool), []

        scaler = self.scalers[scale_name]
        model = self.models[scale_name]

        features_scaled = scaler.transform(features)

        # Isolation Forest: decision_function returns anomaly scores
        # More negative = more anomalous
        raw_scores = model.decision_function(features_scaled)
        predictions = model.predict(features_scaled)  # 1=normal, -1=anomaly

        # Convert to 0-1 scale (0=normal, 1=anomalous)
        # Normalize using score range
        score_min = raw_scores.min()
        score_range = raw_scores.max() - score_min
        if score_range > 0:
            normalized_scores = 1 - (raw_scores - score_min) / score_range
        else:
            normalized_scores = np.zeros_like(raw_scores)

        # Map window-level scores back to sample-level
        n_samples = len(list(signals.values())[0])
        sample_scores = np.zeros(n_samples)
        sample_counts = np.zeros(n_samples)

        window_details = []
        for i, (start, end, _) in enumerate(windows):
            sample_scores[start:end] += normalized_scores[i]
            sample_counts[start:end] += 1
            window_details.append({
                "start": start,
                "end": end,
                "score": float(normalized_scores[i]),
                "is_anomaly": predictions[i] == -1,
            })

        # Average overlapping windows
        sample_counts = np.maximum(sample_counts, 1)
        sample_scores /= sample_counts

        anomaly_labels = sample_scores > 0.5

        return sample_scores, anomaly_labels, window_details

    def get_feature_importance(self, scale_name: str = "short_term") -> Dict[str, float]:
        """Get feature importance from the Isolation Forest.

        Uses the average path length reduction per feature as a proxy
        for importance.

        Returns:
            Dict mapping feature_name → importance score
        """
        if scale_name not in self.models:
            return {}

        model = self.models[scale_name]
        # Approximate importance using tree-based feature importances
        importances = np.zeros(self.feature_engineer.n_features)

        for tree in model.estimators_:
            fi = tree.feature_importances_
            if len(fi) == len(importances):
                importances += fi

        importances /= len(model.estimators_)

        return dict(zip(self.feature_engineer.feature_names, importances))

    def save(self, path: str):
        """Save trained models and scalers."""
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        state = {
            "models": {k: v for k, v in self.models.items()},
            "scalers": {k: v for k, v in self.scalers.items()},
            "is_fitted": self.is_fitted,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)

    def load(self, path: str):
        """Load trained models and scalers."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.models = state["models"]
        self.scalers = state["scalers"]
        self.is_fitted = state["is_fitted"]
