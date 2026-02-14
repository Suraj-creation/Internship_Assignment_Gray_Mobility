"""
Synthetic Vital Sign Generator — Main Orchestrator.

Combines patient profiles, physiological baseline generation, scenario events,
and noise models into a complete data generation pipeline. Produces per-patient
CSV files with raw sensor data and ground-truth labels.

Pipeline flow:
    1. Load patient profiles
    2. Generate clean physiological baselines (with realistic variability)
    3. Apply distress events via scenario engine
    4. Add noise: sensor noise → motion artifacts → dropouts → baseline wander
    5. Clamp to sensor hardware limits
    6. Save raw data + ground truth + metadata
"""

import numpy as np
import pandas as pd
import os
import json
import yaml
from typing import List, Dict, Optional
from .patient_profiles import PatientProfile, build_patient_profiles
from .scenario_engine import ScenarioEngine
from .noise_models import (
    SensorNoiseModel,
    MotionArtifactModel,
    SensorDropoutModel,
    BaselineWanderModel,
)


class SyntheticVitalGenerator:
    """Generates realistic synthetic ambulance vital sign data.

    This generator creates physiologically plausible time-series data that
    simulates what sensors would actually record during ambulance transport.
    The generated data includes both clean and corrupted versions, along with
    ground-truth labels for evaluation.

    Key design decisions:
    - Baselines include respiratory sinus arrhythmia and HRV (not flat signals)
    - Events use smooth envelopes (sigmoid onset, exponential recovery)
    - Noise is layered: measurement → motion → dropout → wander
    - Ground truth distinguishes: normal vs event vs artifact vs dropout
    """

    def __init__(
        self,
        config_path: str = "config/default.yaml",
        clinical_ranges_path: str = "config/clinical_ranges.yaml",
        output_dir: str = "data/raw",
        seed: int = 42,
    ):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.clinical_ranges_path = clinical_ranges_path
        self.output_dir = output_dir
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        dg_cfg = self.config.get("data_generation", {})
        self.sampling_rate = dg_cfg.get("sampling_rate_hz", 1)
        self.duration = dg_cfg.get("duration_seconds", 1800)

        # Initialize noise models
        self.sensor_noise = SensorNoiseModel(dg_cfg, self.rng)
        self.motion_model = MotionArtifactModel(dg_cfg, self.rng)
        self.dropout_model = SensorDropoutModel(dg_cfg, self.rng)
        self.wander_model = BaselineWanderModel(dg_cfg, self.rng)

        # Initialize scenario engine
        self.scenario_engine = ScenarioEngine(self.rng)

    def _generate_physiological_baseline(
        self,
        profile: PatientProfile,
        n_samples: int,
    ) -> Dict[str, np.ndarray]:
        """Generate clean physiological baselines with realistic variability.

        NOT flat signals — includes:
        - Respiratory Sinus Arrhythmia (RSA): HR varies with breathing
        - Heart Rate Variability (HRV): stochastic beat-to-beat variation
        - Blood pressure Mayer waves: ~0.1 Hz oscillation
        - SpO2 micro-variations: physiological fluctuations
        - Circadian-like slow drift: very slow baseline shifts

        Args:
            profile: Patient profile with baseline parameters
            n_samples: Total number of samples

        Returns:
            Dict of clean vital sign arrays
        """
        t = np.arange(n_samples) / self.sampling_rate

        # ---- Heart Rate ----
        hr_base = profile.hr_baseline.sample_baseline(self.rng)
        # Respiratory Sinus Arrhythmia (RSA): HR varies ±3-5 BPM with breathing
        breathing_rate = self.rng.uniform(0.2, 0.33)  # 12-20 breaths/min
        rsa_amplitude = self.rng.uniform(2, 5)
        rsa = rsa_amplitude * np.sin(2 * np.pi * breathing_rate * t)
        # HRV: stochastic component (1/f noise approximation)
        hrv = self._colored_noise(n_samples, beta=1.0) * self.rng.uniform(1, 3)
        # Slow drift (postural, stress)
        hr_drift = self.rng.uniform(0.5, 2) * np.sin(2 * np.pi * 0.002 * t)
        hr = hr_base + rsa + hrv + hr_drift

        # ---- SpO2 ----
        spo2_base = profile.spo2_baseline.sample_baseline(self.rng)
        spo2_var = self._colored_noise(n_samples, beta=1.5) * 0.3
        spo2_breath = 0.2 * np.sin(2 * np.pi * breathing_rate * t)
        spo2 = spo2_base + spo2_var + spo2_breath
        spo2 = np.clip(spo2, 0, 100)  # SpO2 cannot exceed 100

        # ---- Blood Pressure (Systolic) ----
        sbp_base = profile.sbp_baseline.sample_baseline(self.rng)
        # Mayer waves: ~0.1 Hz oscillation in BP
        mayer_wave = self.rng.uniform(3, 8) * np.sin(2 * np.pi * 0.1 * t)
        sbp_var = self._colored_noise(n_samples, beta=1.0) * 2
        sbp = sbp_base + mayer_wave + sbp_var

        # ---- Blood Pressure (Diastolic) ----
        dbp_base = profile.dbp_baseline.sample_baseline(self.rng)
        # DBP tracks SBP but with different amplitude
        dbp_mayer = self.rng.uniform(1, 4) * np.sin(2 * np.pi * 0.1 * t + 0.5)
        dbp_var = self._colored_noise(n_samples, beta=1.0) * 1.5
        dbp = dbp_base + dbp_mayer + dbp_var

        # Ensure physiological constraint: DBP < SBP always
        pulse_pressure_min = 20  # Minimum pulse pressure (mmHg)
        dbp = np.minimum(dbp, sbp - pulse_pressure_min)

        return {
            "hr": hr,
            "spo2": spo2,
            "sbp": sbp,
            "dbp": dbp,
        }

    def _colored_noise(self, n: int, beta: float = 1.0) -> np.ndarray:
        """Generate 1/f^beta colored noise for realistic physiological variability.

        beta=0: white noise
        beta=1: pink noise (1/f) — good for HRV
        beta=2: brown noise (1/f^2) — good for slow drifts

        Args:
            n: Number of samples
            beta: Spectral exponent

        Returns:
            Normalized colored noise signal
        """
        white = self.rng.normal(0, 1, n)
        freqs = np.fft.rfftfreq(n)
        freqs[0] = 1  # Avoid division by zero

        # Shape spectrum
        spectrum = np.fft.rfft(white)
        spectrum /= np.power(freqs, beta / 2)
        colored = np.fft.irfft(spectrum, n=n)

        # Normalize to unit variance
        if colored.std() > 0:
            colored = colored / colored.std()

        return colored

    def _clamp_to_sensor_limits(self, signals: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Clamp signals to realistic sensor hardware limits.

        Real sensors have measurement ranges and output values clip at boundaries.
        """
        clamped = {}
        clamped["hr"] = np.clip(signals["hr"], 20, 250)
        clamped["spo2"] = np.clip(signals["spo2"], 40, 100)
        clamped["sbp"] = np.clip(signals["sbp"], 40, 300)
        clamped["dbp"] = np.clip(signals["dbp"], 20, 200)
        return clamped

    def generate_patient(self, profile: PatientProfile) -> pd.DataFrame:
        """Generate complete synthetic data for a single patient.

        Pipeline:
            1. Generate physiological baselines
            2. Apply distress events
            3. Generate motion signal
            4. Add sensor noise
            5. Apply motion artifacts
            6. Apply sensor dropouts
            7. Apply baseline wander
            8. Clamp to sensor limits
            9. Combine with ground truth

        Args:
            profile: PatientProfile with baselines and events

        Returns:
            DataFrame with columns: timestamp, hr, spo2, sbp, dbp, motion,
            hr_clean, spo2_clean, sbp_clean, dbp_clean,
            event_label, artifact_mask, dropout_mask, ground_truth
        """
        n_samples = int(self.duration * self.sampling_rate)
        t = np.arange(n_samples) / self.sampling_rate

        # Step 1: Clean physiological baselines
        clean_signals = self._generate_physiological_baseline(profile, n_samples)

        # Step 2: Apply distress events
        event_signals, event_labels, event_annotations = \
            self.scenario_engine.apply_events(clean_signals, profile, self.sampling_rate)

        # Store clean (post-event but pre-noise) for comparison
        clean_post_events = {k: v.copy() for k, v in event_signals.items()}

        # Step 3: Generate motion signal
        motion = self.motion_model.generate_motion_signal(n_samples, self.sampling_rate)

        # Step 4: Add sensor measurement noise
        noisy_signals = {}
        for sig_name in event_signals:
            noisy_signals[sig_name] = self.sensor_noise.add_noise(
                event_signals[sig_name], sig_name
            )

        # Step 5: Apply motion-correlated artifacts
        noisy_signals, artifact_mask = self.motion_model.apply_motion_artifacts(
            noisy_signals, motion
        )

        # Step 6: Apply sensor dropouts
        noisy_signals, dropout_mask = self.dropout_model.apply_dropouts(
            noisy_signals, self.sampling_rate
        )

        # Step 7: Apply baseline wander to HR and SpO2
        noisy_signals["hr"] = self.wander_model.apply_wander(
            noisy_signals["hr"], self.sampling_rate, amplitude=3.0
        )
        noisy_signals["spo2"] = self.wander_model.apply_wander(
            noisy_signals["spo2"], self.sampling_rate, amplitude=1.5
        )

        # Step 8: Clamp to sensor limits
        noisy_signals = self._clamp_to_sensor_limits(noisy_signals)
        clean_post_events = self._clamp_to_sensor_limits(clean_post_events)

        # Step 9: Generate combined ground truth
        ground_truth = self.scenario_engine.generate_ground_truth_labels(
            event_labels, artifact_mask, dropout_mask
        )

        # Build DataFrame
        df = pd.DataFrame({
            "timestamp": t,
            "patient_id": profile.patient_id,
            # Raw sensor readings (what the system would actually see)
            "hr": np.round(noisy_signals["hr"], 1),
            "spo2": np.round(noisy_signals["spo2"], 1),
            "sbp": np.round(noisy_signals["sbp"], 1),
            "dbp": np.round(noisy_signals["dbp"], 1),
            "motion": np.round(motion, 4),
            # Clean reference signals (for evaluation only, not model input)
            "hr_clean": np.round(clean_post_events["hr"], 1),
            "spo2_clean": np.round(clean_post_events["spo2"], 1),
            "sbp_clean": np.round(clean_post_events["sbp"], 1),
            "dbp_clean": np.round(clean_post_events["dbp"], 1),
            # Ground truth labels
            "event_label": event_labels,
            "artifact_mask": artifact_mask.astype(int),
            "dropout_mask": dropout_mask.astype(int),
            "ground_truth": ground_truth,
        })

        return df, event_annotations

    def generate_all(self) -> Dict[str, pd.DataFrame]:
        """Generate synthetic data for all patient profiles.

        Creates:
        - Individual CSV files per patient in output_dir
        - Combined CSV file with all patients
        - Metadata JSON with patient profiles and event annotations

        Returns:
            Dict mapping patient_id → DataFrame
        """
        os.makedirs(self.output_dir, exist_ok=True)

        profiles = build_patient_profiles(
            clinical_ranges_path=self.clinical_ranges_path,
            duration_seconds=self.duration,
            rng=self.rng,
        )

        all_data = {}
        all_annotations = {}
        all_dfs = []

        for profile in profiles:
            print(f"\nGenerating data for {profile.patient_id} ({profile.category})...")
            df, annotations = self.generate_patient(profile)
            all_data[profile.patient_id] = df
            all_annotations[profile.patient_id] = annotations

            # Save individual patient file
            patient_file = os.path.join(self.output_dir, f"{profile.patient_id}.csv")
            df.to_csv(patient_file, index=False)
            print(f"  Saved: {patient_file} ({len(df)} samples)")

            # Summary statistics
            n_events = (df["event_label"] == 1).sum()
            n_artifacts = (df["artifact_mask"] == 1).sum()
            n_dropouts = (df["dropout_mask"] == 1).sum()
            print(f"  Events: {n_events} samples | Artifacts: {n_artifacts} | Dropouts: {n_dropouts}")

            all_dfs.append(df)

        # Save combined file
        combined = pd.concat(all_dfs, ignore_index=True)
        combined_file = os.path.join(self.output_dir, "all_patients.csv")
        combined.to_csv(combined_file, index=False)
        print(f"\nSaved combined data: {combined_file} ({len(combined)} total samples)")

        # Save metadata
        metadata = {
            "generator_config": {
                "seed": self.seed,
                "sampling_rate_hz": self.sampling_rate,
                "duration_seconds": self.duration,
                "num_patients": len(profiles),
            },
            "patients": {},
        }
        for profile in profiles:
            metadata["patients"][profile.patient_id] = {
                "category": profile.category,
                "age": profile.age,
                "description": profile.description,
                "labels": profile.labels,
                "events": all_annotations.get(profile.patient_id, []),
            }

        metadata_file = os.path.join(self.output_dir, "metadata.json")
        with open(metadata_file, "w") as f:
            json.dump(metadata, f, indent=2, default=str)
        print(f"Saved metadata: {metadata_file}")

        return all_data
