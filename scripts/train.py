"""
Training Script — Train anomaly detection models on generated data.

Pipeline:
1. Load synthetic data
2. Run artifact detection and cleaning
3. Train the ensemble anomaly detector (Isolation Forest)
4. Save trained models

Usage:
    python scripts/train.py [--data_dir data/synthetic] [--model_dir models/]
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


def main():
    parser = argparse.ArgumentParser(description="Train anomaly detection models")
    parser.add_argument("--data_dir", type=str, default="data/synthetic",
                        help="Directory with generated data")
    parser.add_argument("--model_dir", type=str, default="models",
                        help="Directory to save trained models")
    parser.add_argument("--config", type=str, default="config/default.yaml",
                        help="Configuration file")
    args = parser.parse_args()

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    # Load combined data
    combined_path = os.path.join(args.data_dir, "all_patients.csv")
    if not os.path.exists(combined_path):
        print(f"Error: {combined_path} not found. Run generate_data.py first.")
        sys.exit(1)

    print("Loading data...")
    df = pd.read_csv(combined_path)
    print(f"  Loaded {len(df)} rows, {df['patient_id'].nunique()} patients")

    # Process each patient
    os.makedirs(args.model_dir, exist_ok=True)

    # Use first patient for training (or aggregate all)
    print("\nPreparing training data...")
    all_signals = {"hr": [], "spo2": [], "sbp": [], "dbp": [], "motion": []}

    for patient_id in df["patient_id"].unique():
        patient_df = df[df["patient_id"] == patient_id]
        for key in all_signals:
            if key in patient_df.columns:
                all_signals[key].extend(patient_df[key].values)

    for key in all_signals:
        all_signals[key] = np.array(all_signals[key])

    print(f"  Training on {len(all_signals['hr'])} total samples")

    try:
        # Artifact cleaning
        print("\nRunning artifact detection...")
        artifact_config = config.get("artifact_detection", {})
        artifact_detector = ArtifactDetector(artifact_config)
        cleaned, artifact_mask, sqi = artifact_detector.detect_and_clean(all_signals)

        artifact_pct = np.mean(list(artifact_mask.values())[0]) * 100 if artifact_mask else 0
        print(f"  Detected {artifact_pct:.1f}% artifacts")

        # Train ensemble detector
        print("\nTraining anomaly detector...")
        anomaly_config = config.get("anomaly_detection", {})
        ensemble = EnsembleAnomalyDetector(anomaly_config, sampling_rate=1.0)
        ensemble.fit(cleaned)

        # Save models
        model_path = os.path.join(args.model_dir, "ml_detector.pkl")
        ensemble.save(args.model_dir)
        print(f"\nModels saved to {args.model_dir}/")

        # Save training metadata
        metadata = {
            "training_samples": len(all_signals["hr"]),
            "n_patients": int(df["patient_id"].nunique()),
            "artifact_percentage": round(artifact_pct, 2),
            "config_file": args.config,
        }
        with open(os.path.join(args.model_dir, "training_metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

        print("Training complete!")
    except Exception as e:
        import traceback
        with open("train_error.log", "w") as f:
            traceback.print_exc(file=f)
        print("Training failed! See train_error.log")
        sys.exit(1)


if __name__ == "__main__":
    main()
