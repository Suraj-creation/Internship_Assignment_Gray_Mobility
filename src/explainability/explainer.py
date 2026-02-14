"""
Explainability Module — Feature importance and SHAP-like explanations.

Provides interpretable explanations for anomaly detections by:
1. Computing feature importance from the Isolation Forest
2. Identifying which vital signs contributed most to a detection
3. Generating human-readable explanations for clinical staff
"""

import numpy as np
from typing import Dict, List, Tuple


class ExplainabilityEngine:
    """Generates interpretable explanations for anomaly detections.

    In a safety-critical system, "the model says it's anomalous" is not enough.
    We need to explain WHY in terms a paramedic can understand.
    """

    # Feature group mappings for summary explanations
    FEATURE_GROUPS = {
        "heart_rate": ["hr_mean", "hr_median", "hr_std", "hr_iqr", "hr_min",
                       "hr_max", "hr_range", "hr_rate_mean", "hr_rate_max",
                       "hr_slope", "hr_sdnn", "hr_rmssd", "hr_pnn50"],
        "oxygen_saturation": ["spo2_mean", "spo2_median", "spo2_std", "spo2_iqr",
                              "spo2_min", "spo2_max", "spo2_range",
                              "spo2_rate_mean", "spo2_rate_max", "spo2_slope"],
        "blood_pressure": ["sbp_mean", "sbp_median", "sbp_std", "sbp_iqr",
                           "sbp_min", "sbp_max", "sbp_range", "sbp_rate_mean",
                           "sbp_rate_max", "sbp_slope", "dbp_mean", "dbp_median",
                           "dbp_std", "dbp_iqr", "dbp_min", "dbp_max", "dbp_range",
                           "dbp_rate_mean", "dbp_rate_max", "dbp_slope"],
        "cardiovascular": ["shock_index", "pulse_pressure", "map",
                           "rate_product", "hr_spo2_corr"],
        "signal_quality": ["motion_mean", "motion_max", "motion_std",
                           "data_completeness"],
    }

    def __init__(self):
        pass

    def explain_detection(
        self,
        feature_importance: Dict[str, float],
        current_vitals: Dict[str, float],
        anomaly_score: float,
        risk_level: str,
    ) -> Dict:
        """Generate a comprehensive explanation for an anomaly detection.

        Args:
            feature_importance: Feature name → importance score
            current_vitals: Current vital sign values
            anomaly_score: Overall anomaly score
            risk_level: Current risk level

        Returns:
            Dict with explanation components
        """
        # Group feature importances
        group_scores = {}
        for group, features in self.FEATURE_GROUPS.items():
            group_total = sum(feature_importance.get(f, 0) for f in features)
            group_scores[group] = group_total

        # Rank groups
        sorted_groups = sorted(group_scores.items(), key=lambda x: x[1], reverse=True)
        top_contributors = [g for g, s in sorted_groups if s > 0][:3]

        # Top individual features
        sorted_features = sorted(
            feature_importance.items(), key=lambda x: x[1], reverse=True
        )[:5]

        # Build natural-language explanation
        explanation = self._build_narrative(
            top_contributors, current_vitals, anomaly_score, risk_level
        )

        return {
            "narrative": explanation,
            "top_feature_groups": {g: round(group_scores[g], 4) for g in top_contributors},
            "top_features": {f: round(s, 4) for f, s in sorted_features},
            "group_scores": {g: round(s, 4) for g, s in group_scores.items()},
            "anomaly_score": anomaly_score,
            "risk_level": risk_level,
        }

    def _build_narrative(
        self,
        top_contributors: List[str],
        vitals: Dict[str, float],
        score: float,
        level: str,
    ) -> str:
        """Generate human-readable narrative."""
        parts = [f"Risk Level: {level} (score: {score:.2f})."]

        group_descriptions = {
            "heart_rate": f"Heart rate patterns (HR={vitals.get('hr', 'N/A'):.0f} bpm)",
            "oxygen_saturation": f"Oxygen levels (SpO2={vitals.get('spo2', 'N/A'):.0f}%)",
            "blood_pressure": f"Blood pressure (BP={vitals.get('sbp', 'N/A'):.0f}/{vitals.get('dbp', 'N/A'):.0f} mmHg)",
            "cardiovascular": "Cardiovascular coupling patterns",
            "signal_quality": "Signal quality concerns",
        }

        if top_contributors:
            parts.append("Primary concerns: " + ", ".join(
                group_descriptions.get(g, g) for g in top_contributors
            ) + ".")

        return " ".join(parts)

    def compute_counterfactual(
        self,
        current_vitals: Dict[str, float],
        scorer,
    ) -> Dict[str, Dict]:
        """Compute counterfactual explanations.

        "What would need to change to reduce the risk level?"

        Returns:
            Dict mapping vital → {current, needed_for_green, change_required}
        """
        counterfactuals = {}

        for vital, value in current_vitals.items():
            if vital not in ("hr", "spo2", "sbp"):
                continue

            # Test values in the normal range
            if vital == "hr":
                target_range = (60, 100)
            elif vital == "spo2":
                target_range = (96, 100)
            else:  # sbp
                target_range = (110, 140)

            if target_range[0] <= value <= target_range[1]:
                counterfactuals[vital] = {
                    "current": value,
                    "status": "within_normal_range",
                    "change_needed": 0,
                }
            else:
                nearest_normal = target_range[0] if value < target_range[0] else target_range[1]
                counterfactuals[vital] = {
                    "current": value,
                    "nearest_normal": nearest_normal,
                    "change_needed": round(nearest_normal - value, 1),
                    "status": "outside_normal_range",
                }

        return counterfactuals
