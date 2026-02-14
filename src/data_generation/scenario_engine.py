"""
Scenario Engine — Orchestrates distress events on top of baseline signals.

Takes a clean baseline signal and applies time-varying distress events
as defined in the patient profile. Each event modifies the signal using
physiologically plausible envelope functions (sigmoid onset, exponential
recovery) rather than abrupt step changes.

The engine also generates ground-truth labels for every timestep,
enabling proper evaluation of the anomaly detection pipeline.
"""

import numpy as np
from typing import Dict, List, Tuple
from .patient_profiles import PatientProfile, DistressEvent


class ScenarioEngine:
    """Applies clinical events to baseline vital sign signals.

    Generates time-varying modifications to simulate:
    1. Acute events (sudden onset, variable duration, gradual recovery)
    2. Gradual deterioration (slow ramp, no recovery)
    3. Ground truth labels for each timestep

    The envelope functions use:
    - Sigmoid for onset (physiologically, vital changes are not instantaneous)
    - Plateau for peak duration
    - Exponential decay for recovery (body's homeostatic return)
    """

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def _sigmoid_onset(self, t: np.ndarray, center: float, steepness: float = 8.0) -> np.ndarray:
        """Smooth sigmoid transition from 0 to 1.

        Args:
            t: Normalized time array [0, 1]
            center: Center of transition (0.5 = center)
            steepness: How sharp the transition is
        """
        return 1 / (1 + np.exp(-steepness * (t - center)))

    def _exponential_recovery(self, t: np.ndarray, tau: float = 0.3) -> np.ndarray:
        """Exponential decay from 1 to 0 for recovery phase.

        Args:
            t: Normalized time array [0, 1]
            tau: Decay time constant (fraction of total recovery time)
        """
        return np.exp(-t / tau)

    def _build_event_envelope(self, event: DistressEvent, n_total: int, sampling_rate: float) -> np.ndarray:
        """Create a smooth envelope for a distress event.

        The envelope ramps from 0 → 1 during onset, holds at 1 during peak,
        and decays 1 → 0 during recovery.

        Args:
            event: DistressEvent with timing parameters
            n_total: Total number of samples in the patient signal
            sampling_rate: Samples per second

        Returns:
            Array of shape (n_total,) with values in [0, 1]
        """
        envelope = np.zeros(n_total)
        start_idx = int(event.onset_time * sampling_rate)

        # --- Onset phase ---
        onset_samples = max(int(event.onset_duration * sampling_rate), 1)
        onset_end = min(start_idx + onset_samples, n_total)
        if onset_end > start_idx:
            t_onset = np.linspace(0, 1, onset_end - start_idx)
            if event.is_gradual:
                # Linear ramp for gradual events
                envelope[start_idx:onset_end] = t_onset
            else:
                # Sigmoid for acute events
                envelope[start_idx:onset_end] = self._sigmoid_onset(t_onset, 0.5)

        # --- Peak phase ---
        peak_start = onset_end
        peak_samples = max(int(event.peak_duration * sampling_rate), 1)
        peak_end = min(peak_start + peak_samples, n_total)
        if peak_end > peak_start:
            if event.is_gradual:
                # Continue gradual ramp during peak (sustained)
                envelope[peak_start:peak_end] = 1.0
            else:
                envelope[peak_start:peak_end] = 1.0

        # --- Recovery phase ---
        if event.recovery_duration > 0:
            recovery_start = peak_end
            recovery_samples = max(int(event.recovery_duration * sampling_rate), 1)
            recovery_end = min(recovery_start + recovery_samples, n_total)
            if recovery_end > recovery_start:
                t_recovery = np.linspace(0, 1, recovery_end - recovery_start)
                envelope[recovery_start:recovery_end] = self._exponential_recovery(t_recovery)
        else:
            # No recovery — event persists (e.g., ongoing hemorrhage)
            envelope[peak_end:] = 1.0

        return envelope

    def apply_events(
        self,
        baseline_signals: Dict[str, np.ndarray],
        profile: PatientProfile,
        sampling_rate: float,
    ) -> Tuple[Dict[str, np.ndarray], np.ndarray, List[Dict]]:
        """Apply all distress events from a patient profile to baseline signals.

        Args:
            baseline_signals: Dict with keys 'hr', 'spo2', 'sbp', 'dbp'
            profile: PatientProfile containing events
            sampling_rate: Samples per second

        Returns:
            Tuple of:
            - modified_signals: Signals with events applied
            - event_labels: Array of ints (0=normal, 1=event active)
            - event_annotations: List of dicts with event metadata
        """
        n_total = baseline_signals["hr"].shape[0]
        modified = {k: v.copy() for k, v in baseline_signals.items()}
        event_labels = np.zeros(n_total, dtype=int)
        event_annotations = []

        for event in profile.events:
            envelope = self._build_event_envelope(event, n_total, sampling_rate)
            active_mask = envelope > 0.05  # Event is "active" when envelope > 5%

            event_labels[active_mask] = 1

            # Apply vital sign deltas scaled by the envelope
            for vital_name, delta in event.vital_deltas.items():
                if vital_name in modified:
                    modification = envelope * delta
                    # Add small random variation to avoid perfectly smooth events
                    jitter = self.rng.normal(0, abs(delta) * 0.05, n_total) * (envelope > 0)
                    modified[vital_name] += modification + jitter

            # Record annotation for evaluation
            start_idx = int(event.onset_time * sampling_rate)
            end_idx = min(int(event.end_time * sampling_rate), n_total - 1)
            event_annotations.append({
                "event_type": event.event_type,
                "description": event.description,
                "start_time_s": event.onset_time,
                "end_time_s": event.end_time,
                "start_idx": start_idx,
                "end_idx": end_idx,
                "vital_deltas": event.vital_deltas,
                "is_gradual": event.is_gradual,
            })

        return modified, event_labels, event_annotations

    def generate_ground_truth_labels(
        self,
        event_labels: np.ndarray,
        artifact_mask: np.ndarray,
        dropout_mask: np.ndarray,
    ) -> np.ndarray:
        """Combine event labels with artifact/dropout masks for ground truth.

        Label encoding:
            0 = Normal (no event, no artifact)
            1 = Clinical event (true anomaly — should be detected)
            2 = Artifact (motion/noise — should be suppressed)
            3 = Dropout (missing data — should be handled gracefully)

        Args:
            event_labels: Array from apply_events (0=normal, 1=event)
            artifact_mask: Boolean array from motion artifact model
            dropout_mask: Boolean array from dropout model

        Returns:
            Combined ground truth array with labels 0-3
        """
        gt = np.zeros_like(event_labels)
        gt[event_labels == 1] = 1
        gt[artifact_mask] = 2
        gt[dropout_mask] = 3

        # If an artifact overlaps with a real event, mark as event (conservative)
        # This is a key safety decision: we'd rather flag it as real than dismiss it
        overlap = (event_labels == 1) & (artifact_mask | dropout_mask)
        gt[overlap] = 1

        return gt
