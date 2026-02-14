"""
Noise Models for Realistic Sensor Simulation.

Models the imperfections of real ambulance monitoring equipment:
- Gaussian measurement noise (sensor quantization and electrical noise)
- Motion-induced artifacts (vehicle bumps, patient movement)
- Sensor dropout/disconnection events
- Baseline wander (electrode/sensor drift over time)
- Signal clipping at sensor hardware limits

These models are applied on top of the physiological signals to create
realistic "raw" sensor data that the preprocessing pipeline must handle.
"""

import numpy as np
from typing import Dict, Tuple, Optional


class SensorNoiseModel:
    """Adds realistic Gaussian measurement noise to vital signals.

    Different sensors have different noise characteristics:
    - Pulse oximeter (HR, SpO2): relatively clean but susceptible to motion
    - NIBP cuff (BP): noisier due to inflation artifacts, measurement intervals
    - Accelerometer (motion): clean but broad-band
    """

    def __init__(self, config: dict, rng: np.random.Generator):
        self.rng = rng
        noise_cfg = config.get("sensor_noise", {})
        self.noise_std = {
            "hr": noise_cfg.get("hr_noise_std", 1.5),
            "spo2": noise_cfg.get("spo2_noise_std", 0.8),
            "sbp": noise_cfg.get("sbp_noise_std", 3.0),
            "dbp": noise_cfg.get("dbp_noise_std", 2.0),
            "motion": noise_cfg.get("motion_noise_std", 0.05),
        }

    def add_noise(self, signal: np.ndarray, signal_type: str) -> np.ndarray:
        """Add Gaussian measurement noise to a signal.

        Args:
            signal: Clean physiological signal
            signal_type: One of 'hr', 'spo2', 'sbp', 'dbp', 'motion'

        Returns:
            Signal with added measurement noise
        """
        std = self.noise_std.get(signal_type, 1.0)
        noise = self.rng.normal(0, std, size=signal.shape)
        return signal + noise


class MotionArtifactModel:
    """Simulates motion-induced artifacts on vital sign sensors.

    In ambulances, vehicle motion causes:
    - SpO2 probe displacement → sudden drops (most common artifact)
    - HR probe shifts → spikes or dropouts
    - BP readings become unreliable during high motion

    Motion artifacts are CORRELATED with the motion/accelerometer signal,
    which is key for artifact detection algorithms.
    """

    def __init__(self, config: dict, rng: np.random.Generator):
        self.rng = rng
        art_cfg = config.get("artifacts", {})
        self.motion_prob = art_cfg.get("motion_artifact_prob", 0.08)

    def generate_motion_signal(self, n_samples: int, sampling_rate: float) -> np.ndarray:
        """Generate a realistic ambulance motion/vibration signal.

        Models:
        1. Baseline vehicle vibration (road surface noise)
        2. Intermittent bumps (speed bumps, potholes)
        3. Turning/braking accelerations
        4. Occasional rough road segments

        Args:
            n_samples: Number of samples to generate
            sampling_rate: Samples per second

        Returns:
            Motion signal in arbitrary acceleration units (g)
        """
        t = np.arange(n_samples) / sampling_rate

        # 1. Baseline road vibration — low-amplitude, continuous
        baseline_vibration = 0.05 * np.sin(2 * np.pi * 0.3 * t)
        baseline_vibration += 0.02 * self.rng.normal(0, 1, n_samples)

        # 2. Random bumps — Poisson-distributed impulse events
        bump_rate = 0.015  # ~1 bump per 67 seconds on average
        bump_times = np.where(self.rng.random(n_samples) < bump_rate)[0]
        bumps = np.zeros(n_samples)
        for bt in bump_times:
            amplitude = self.rng.uniform(0.3, 1.5)
            decay_len = int(self.rng.uniform(2, 5) * sampling_rate)
            end_idx = min(bt + decay_len, n_samples)
            decay = np.exp(-3.0 * np.arange(end_idx - bt) / decay_len)
            bumps[bt:end_idx] += amplitude * decay

        # 3. Rough road segments — sustained high-motion periods
        rough_segments = np.zeros(n_samples)
        n_rough = self.rng.integers(1, 4)  # 1-3 rough segments
        for _ in range(n_rough):
            start = int(self.rng.uniform(0, n_samples * 0.8))
            length = int(self.rng.uniform(15, 60) * sampling_rate)
            end = min(start + length, n_samples)
            rough_segments[start:end] = self.rng.uniform(0.2, 0.6) * (
                1 + 0.5 * np.sin(2 * np.pi * 2.0 * np.arange(end - start) / sampling_rate)
            )

        motion = baseline_vibration + bumps + rough_segments
        motion = np.clip(motion, 0, None)  # Motion magnitude is non-negative

        return motion

    def apply_motion_artifacts(
        self,
        signals: Dict[str, np.ndarray],
        motion: np.ndarray,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Apply motion-correlated artifacts to vital signs.

        When motion exceeds a threshold, SpO2 and HR are corrupted.
        The corruption is proportional to motion intensity.

        Args:
            signals: Dict of vital sign arrays (hr, spo2, sbp, dbp)
            motion: Motion signal array

        Returns:
            Tuple of (corrupted_signals, artifact_mask)
            artifact_mask: Boolean array, True where artifacts were injected
        """
        n = len(motion)
        artifact_mask = np.zeros(n, dtype=bool)

        # Identify high-motion windows
        motion_threshold = np.percentile(motion, 85)
        high_motion = motion > motion_threshold

        # Determine which high-motion regions cause artifacts (probabilistic)
        artifact_candidates = high_motion & (self.rng.random(n) < self.motion_prob * 10)

        corrupted = {k: v.copy() for k, v in signals.items()}

        if artifact_candidates.any():
            artifact_mask |= artifact_candidates

            # SpO2 drops proportional to motion intensity
            spo2_artifact = -motion[artifact_candidates] * self.rng.uniform(8, 20)
            corrupted["spo2"][artifact_candidates] += spo2_artifact

            # HR spikes proportional to motion
            hr_artifact = motion[artifact_candidates] * self.rng.uniform(10, 30)
            corrupted["hr"][artifact_candidates] += hr_artifact

        return corrupted, artifact_mask


class SensorDropoutModel:
    """Simulates sensor disconnection and reconnection events.

    Models:
    - Complete signal loss (NaN or frozen value)
    - Reconnection transient (brief spike/oscillation after reconnect)
    - Partial disconnection (increased noise before full dropout)
    """

    def __init__(self, config: dict, rng: np.random.Generator):
        self.rng = rng
        art_cfg = config.get("artifacts", {})
        self.dropout_prob = art_cfg.get("sensor_dropout_prob", 0.03)
        self.max_duration = art_cfg.get("dropout_max_duration_s", 15)

    def apply_dropouts(
        self,
        signals: Dict[str, np.ndarray],
        sampling_rate: float,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Apply sensor dropout events to vital sign signals.

        Args:
            signals: Dict of vital sign arrays
            sampling_rate: Samples per second

        Returns:
            Tuple of (signals_with_dropouts, dropout_mask)
        """
        n = list(signals.values())[0].shape[0]
        dropout_mask = np.zeros(n, dtype=bool)
        corrupted = {k: v.copy() for k, v in signals.items()}

        # Generate dropout events
        n_dropouts = self.rng.poisson(self.dropout_prob * n / sampling_rate)
        n_dropouts = min(n_dropouts, 5)  # Cap at 5 dropouts per patient

        for _ in range(n_dropouts):
            start = int(self.rng.uniform(0.05 * n, 0.9 * n))
            duration = int(self.rng.uniform(2, self.max_duration) * sampling_rate)
            end = min(start + duration, n)

            dropout_mask[start:end] = True

            # Choose which signals drop out (SpO2 most common)
            affected_signals = self.rng.choice(
                ["spo2", "hr", "sbp", "dbp"],
                size=self.rng.integers(1, 4),
                replace=False,
            )

            for sig_name in affected_signals:
                if sig_name in corrupted:
                    # Flat-line to last known value (sensor holds reading)
                    last_val = corrupted[sig_name][max(start - 1, 0)]
                    corrupted[sig_name][start:end] = last_val

                    # Reconnection transient — brief spike after dropout
                    transient_len = min(int(3 * sampling_rate), n - end)
                    if transient_len > 0:
                        transient = self.rng.normal(0, 5, transient_len)
                        transient *= np.exp(-2.0 * np.arange(transient_len) / transient_len)
                        corrupted[sig_name][end:end + transient_len] += transient

        return corrupted, dropout_mask


class BaselineWanderModel:
    """Simulates slow baseline drift from electrode/sensor movement.

    Over time, sensors can shift, electrodes dry out, or patient position
    changes. This causes slow, low-frequency drift in the baseline.
    """

    def __init__(self, config: dict, rng: np.random.Generator):
        self.rng = rng
        art_cfg = config.get("artifacts", {})
        self.wander_prob = art_cfg.get("baseline_wander_prob", 0.05)

    def apply_wander(
        self,
        signal: np.ndarray,
        sampling_rate: float,
        amplitude: float = 5.0,
    ) -> np.ndarray:
        """Add slow baseline wander to a signal.

        Args:
            signal: Input signal
            sampling_rate: Samples per second
            amplitude: Maximum wander amplitude

        Returns:
            Signal with baseline wander added
        """
        n = len(signal)

        if self.rng.random() > self.wander_prob:
            return signal.copy()

        # Generate low-frequency drift using random walk + smoothing
        t = np.arange(n) / sampling_rate
        n_components = self.rng.integers(1, 4)

        wander = np.zeros(n)
        for _ in range(n_components):
            freq = self.rng.uniform(0.001, 0.01)  # Very low frequency
            phase = self.rng.uniform(0, 2 * np.pi)
            amp = self.rng.uniform(0.3, 1.0) * amplitude
            wander += amp * np.sin(2 * np.pi * freq * t + phase)

        return signal + wander
