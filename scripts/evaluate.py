"""
Evaluation Script — Run the full evaluation pipeline and generate reports.

Usage:
    python scripts/evaluate.py [--data_dir data/synthetic] [--model_dir models/]
"""

import sys
import os
import json
import argparse
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.preprocessing.artifact_detector import ArtifactDetector
from src.anomaly_detection.ensemble_detector import EnsembleAnomalyDetector
from src.risk_scoring.triage_scorer import TriageScorer
from src.evaluation.metrics import EvaluationMetrics
from src.evaluation.failure_analysis import FailureAnalyzer


def main():
    parser = argparse.ArgumentParser(description="Evaluate anomaly detection system")
    parser.add_argument("--data_dir", type=str, default="data/synthetic")
    parser.add_argument("--model_dir", type=str, default="models")
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--output", type=str, default="results")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    combined_path = os.path.join(args.data_dir, "all_patients.csv")
    if not os.path.exists(combined_path):
        print(f"Error: {combined_path} not found.")
        sys.exit(1)

    df = pd.read_csv(combined_path)
    os.makedirs(args.output, exist_ok=True)

    # Initialize components
    artifact_detector = ArtifactDetector(config.get("artifact_detection", {}))
    ensemble = EnsembleAnomalyDetector(config.get("anomaly_detection", {}), 1.0)
    scorer = TriageScorer(config.get("risk_scoring", {}))
    evaluator = EvaluationMetrics(config)
    failure_analyzer = FailureAnalyzer(config)

    # Load trained model if available
    ml_path = os.path.join(args.model_dir, "ml_detector.pkl")
    if os.path.exists(ml_path):
        ensemble.load(args.model_dir)
        print("Loaded trained model")

    all_reports = []
    all_failures = []

    for patient_id in df["patient_id"].unique():
        print(f"\nEvaluating patient: {patient_id}")
        patient_df = df[df["patient_id"] == patient_id]

        signals = {
            "hr": patient_df["hr"].values,
            "spo2": patient_df["spo2"].values,
            "sbp": patient_df["sbp"].values,
            "dbp": patient_df["dbp"].values,
            "motion": patient_df["motion"].values if "motion" in patient_df else np.zeros(len(patient_df)),
        }

        # Ground truth
        gt = patient_df["ground_truth"].values if "ground_truth" in patient_df else np.zeros(len(patient_df))

        # Artifact detection
        cleaned, artifact_mask, sqi = artifact_detector.detect_and_clean(signals)

        # Anomaly detection
        anomaly_scores, anomaly_flags, details = ensemble.detect(cleaned, sqi)

        # Risk scoring
        risk_scores, risk_levels, alerts, confidence = scorer.score_patient(
            cleaned, anomaly_scores, anomaly_flags, details, sqi
        )

        # Evaluation
        report = evaluator.evaluate(
            gt, anomaly_flags.astype(int), anomaly_scores, confidence, risk_levels
        )
        all_reports.append({
            "patient_id": patient_id,
            "event_recall": report.event_recall,
            "event_precision": report.event_precision,
            "false_alarm_rate": report.false_alarm_rate,
            "mean_detection_latency": report.mean_detection_latency,
            "weighted_cost": report.weighted_cost,
            "n_alerts": len(alerts),
        })

        print(evaluator.format_report(report))

        # Failure analysis
        failures = failure_analyzer.analyze(
            gt, anomaly_flags.astype(int), anomaly_scores, confidence, signals, sqi
        )
        all_failures.extend(failures)

    # Save results
    with open(os.path.join(args.output, "evaluation_results.json"), "w") as f:
        json.dump(all_reports, f, indent=2)

    failure_report = failure_analyzer.format_report(all_failures)
    with open(os.path.join(args.output, "failure_analysis.txt"), "w") as f:
        f.write(failure_report)

    print(f"\n\nResults saved to {args.output}/")
    print(failure_report)


if __name__ == "__main__":
    main()
