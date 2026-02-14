"""
Patient Profile Definitions for Synthetic Vital Sign Generation.

Each profile represents a clinically realistic patient archetype with
baseline vital sign parameters, expected variability, and scenario-specific
events that may occur during ambulance transport.

Clinical basis:
- HR ranges based on AHA resting heart rate guidelines
- SpO2 ranges based on WHO pulse oximetry interpretation
- BP ranges based on ACC/AHA hypertension classification
- Distress events modeled from critical care literature
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import yaml
import os


@dataclass
class VitalBaseline:
    """Baseline vital sign parameters for a patient profile."""
    mean: float
    std: float
    min_val: float
    max_val: float

    def sample_baseline(self, rng: np.random.Generator) -> float:
        """Sample a realistic baseline value, clamped to physiological limits."""
        val = rng.normal(self.mean, self.std)
        return float(np.clip(val, self.min_val, self.max_val))


@dataclass
class DistressEvent:
    """Definition of a clinical distress event that can occur during transport."""
    event_type: str
    description: str
    onset_time: float         # When this event starts (seconds from patient start)
    onset_duration: float     # How long it takes to reach peak severity (seconds)
    peak_duration: float      # How long peak severity lasts (seconds)
    recovery_duration: float  # How long recovery takes (seconds)
    vital_deltas: Dict[str, float]  # Changes to apply at peak (delta from baseline)
    is_gradual: bool = False  # If True, modeled as a slow ramp rather than event

    @property
    def total_duration(self) -> float:
        return self.onset_duration + self.peak_duration + self.recovery_duration

    @property
    def end_time(self) -> float:
        return self.onset_time + self.total_duration


@dataclass
class PatientProfile:
    """Complete patient profile for synthetic data generation.

    Encapsulates demographics, baseline vitals, and scheduled clinical events.
    Each profile is designed to test different aspects of the monitoring system.
    """
    patient_id: str
    category: str
    age: int
    description: str
    hr_baseline: VitalBaseline
    spo2_baseline: VitalBaseline
    sbp_baseline: VitalBaseline
    dbp_baseline: VitalBaseline
    events: List[DistressEvent] = field(default_factory=list)
    labels: Dict[str, str] = field(default_factory=dict)  # Ground truth annotations

    def summary(self) -> str:
        event_list = ", ".join(e.event_type for e in self.events) or "none"
        return (
            f"[{self.patient_id}] {self.category} | Age: {self.age} | "
            f"HR~{self.hr_baseline.mean:.0f} SpO2~{self.spo2_baseline.mean:.0f} "
            f"BP~{self.sbp_baseline.mean:.0f}/{self.dbp_baseline.mean:.0f} | "
            f"Events: {event_list}"
        )


def _make_baseline(cfg: dict) -> VitalBaseline:
    """Create a VitalBaseline from a config dictionary."""
    return VitalBaseline(
        mean=cfg["mean"], std=cfg["std"],
        min_val=cfg["min"], max_val=cfg["max"],
    )


def build_patient_profiles(
    clinical_ranges_path: str = "config/clinical_ranges.yaml",
    duration_seconds: int = 1800,
    rng: Optional[np.random.Generator] = None,
) -> List[PatientProfile]:
    """Build a diverse set of 10 patient profiles with realistic events.

    Each profile is hand-designed to test specific detection capabilities:
    - Normal transport (baseline comparison)
    - Sudden cardiac events (acute detection)
    - Gradual deterioration (trend detection)
    - Artifact-heavy scenarios (artifact rejection)
    - Multi-vital decline (cross-signal analysis)

    Args:
        clinical_ranges_path: Path to clinical_ranges.yaml
        duration_seconds: Total monitoring duration per patient
        rng: Random number generator for reproducibility

    Returns:
        List of 10 PatientProfile instances
    """
    if rng is None:
        rng = np.random.default_rng(42)

    with open(clinical_ranges_path, "r") as f:
        cr = yaml.safe_load(f)

    cats = cr["patient_categories"]

    profiles = []

    # -------- P001: Healthy adult — Normal transport (control case) --------
    c = cats["healthy_adult"]
    profiles.append(PatientProfile(
        patient_id="P001", category="healthy_adult",
        age=int(rng.integers(c["age_range"][0], c["age_range"][1])),
        description="Healthy adult, minor injury, stable transport. No clinical events expected. "
                    "Serves as a control/baseline for false positive analysis.",
        hr_baseline=_make_baseline(c["hr"]),
        spo2_baseline=_make_baseline(c["spo2"]),
        sbp_baseline=_make_baseline(c["sbp"]),
        dbp_baseline=_make_baseline(c["dbp"]),
        events=[],
        labels={"expected_outcome": "no_alerts"},
    ))

    # -------- P002: Cardiac patient — Tachycardia episode --------
    c = cats["cardiac_patient"]
    profiles.append(PatientProfile(
        patient_id="P002", category="cardiac_patient",
        age=int(rng.integers(c["age_range"][0], c["age_range"][1])),
        description="Cardiac history patient experiencing a tachycardia episode at ~10 minutes. "
                    "Tests acute HR spike detection with secondary SpO2 dip.",
        hr_baseline=_make_baseline(c["hr"]),
        spo2_baseline=_make_baseline(c["spo2"]),
        sbp_baseline=_make_baseline(c["sbp"]),
        dbp_baseline=_make_baseline(c["dbp"]),
        events=[
            DistressEvent(
                event_type="tachycardia_episode",
                description="SVT episode — HR rises sharply to ~160, SpO2 dips slightly",
                onset_time=600.0,  # 10 min
                onset_duration=15.0,
                peak_duration=120.0,
                recovery_duration=60.0,
                vital_deltas={"hr": 55.0, "spo2": -3.0, "sbp": -10.0},
            ),
        ],
        labels={"expected_outcome": "alert_tachycardia_at_600s"},
    ))

    # -------- P003: Respiratory distress — Desaturation event --------
    c = cats["respiratory_distress"]
    profiles.append(PatientProfile(
        patient_id="P003", category="respiratory_distress",
        age=int(rng.integers(c["age_range"][0], c["age_range"][1])),
        description="COPD exacerbation patient with SpO2 desaturation at ~7 minutes and "
                    "again at ~20 minutes. Tests repeated desaturation detection.",
        hr_baseline=_make_baseline(c["hr"]),
        spo2_baseline=_make_baseline(c["spo2"]),
        sbp_baseline=_make_baseline(c["sbp"]),
        dbp_baseline=_make_baseline(c["dbp"]),
        events=[
            DistressEvent(
                event_type="desaturation_event",
                description="First desaturation — SpO2 drops to ~78, HR compensatory rise",
                onset_time=420.0,
                onset_duration=30.0,
                peak_duration=90.0,
                recovery_duration=120.0,
                vital_deltas={"spo2": -12.0, "hr": 20.0},
            ),
            DistressEvent(
                event_type="desaturation_event",
                description="Second desaturation — recurrence, slower onset",
                onset_time=1200.0,
                onset_duration=45.0,
                peak_duration=60.0,
                recovery_duration=90.0,
                vital_deltas={"spo2": -8.0, "hr": 15.0},
            ),
        ],
        labels={"expected_outcome": "alert_desaturation_at_420s_and_1200s"},
    ))

    # -------- P004: Trauma patient — Hemorrhagic shock (gradual) --------
    c = cats["trauma_patient"]
    profiles.append(PatientProfile(
        patient_id="P004", category="trauma_patient",
        age=int(rng.integers(c["age_range"][0], c["age_range"][1])),
        description="Trauma patient with gradual hemorrhagic shock starting at ~5 min. "
                    "HR slowly rises, BP slowly drops over 20 minutes. Tests trend detection.",
        hr_baseline=_make_baseline(c["hr"]),
        spo2_baseline=_make_baseline(c["spo2"]),
        sbp_baseline=_make_baseline(c["sbp"]),
        dbp_baseline=_make_baseline(c["dbp"]),
        events=[
            DistressEvent(
                event_type="gradual_deterioration",
                description="Class II hemorrhage — compensatory tachycardia, falling BP",
                onset_time=300.0,
                onset_duration=600.0,  # 10-minute ramp
                peak_duration=600.0,   # Sustained 10 min
                recovery_duration=0.0,  # No recovery (ongoing bleed)
                vital_deltas={"hr": 35.0, "sbp": -30.0, "dbp": -20.0, "spo2": -4.0},
                is_gradual=True,
            ),
        ],
        labels={"expected_outcome": "alert_gradual_deterioration_from_300s"},
    ))

    # -------- P005: Elderly stable — False positive challenge --------
    c = cats["elderly_stable"]
    profiles.append(PatientProfile(
        patient_id="P005", category="elderly_stable",
        age=int(rng.integers(c["age_range"][0], c["age_range"][1])),
        description="Elderly patient with naturally low HR (~55) and high BP (~150/85). "
                    "Tests whether the system correctly avoids false bradycardia/hypertension alerts.",
        hr_baseline=_make_baseline(c["hr"]),
        spo2_baseline=_make_baseline(c["spo2"]),
        sbp_baseline=_make_baseline(c["sbp"]),
        dbp_baseline=_make_baseline(c["dbp"]),
        events=[],  # No true events — tests false positive suppression
        labels={"expected_outcome": "no_alerts_despite_unusual_baseline"},
    ))

    # -------- P006: Pediatric — Febrile seizure --------
    c = cats["pediatric"]
    profiles.append(PatientProfile(
        patient_id="P006", category="pediatric",
        age=int(rng.integers(c["age_range"][0], c["age_range"][1])),
        description="Pediatric patient with febrile seizure at ~15 min. "
                    "HR spikes dramatically, SpO2 drops from breath-holding. "
                    "Tests pediatric-range detection with high motion artifacts.",
        hr_baseline=_make_baseline(c["hr"]),
        spo2_baseline=_make_baseline(c["spo2"]),
        sbp_baseline=_make_baseline(c["sbp"]),
        dbp_baseline=_make_baseline(c["dbp"]),
        events=[
            DistressEvent(
                event_type="seizure_episode",
                description="Febrile seizure — extreme HR, SpO2 drop, massive motion",
                onset_time=900.0,
                onset_duration=5.0,
                peak_duration=90.0,
                recovery_duration=180.0,
                vital_deltas={"hr": 40.0, "spo2": -10.0, "sbp": 15.0},
            ),
        ],
        labels={"expected_outcome": "alert_seizure_at_900s"},
    ))

    # -------- P007: Hypertensive crisis --------
    c = cats["hypertensive_crisis"]
    profiles.append(PatientProfile(
        patient_id="P007", category="hypertensive_crisis",
        age=int(rng.integers(c["age_range"][0], c["age_range"][1])),
        description="Patient with hypertensive emergency, BP already elevated at baseline. "
                    "Experiences BP surge at ~12 minutes. Tests high-BP anomaly detection.",
        hr_baseline=_make_baseline(c["hr"]),
        spo2_baseline=_make_baseline(c["spo2"]),
        sbp_baseline=_make_baseline(c["sbp"]),
        dbp_baseline=_make_baseline(c["dbp"]),
        events=[
            DistressEvent(
                event_type="hypertensive_surge",
                description="Acute hypertensive crisis — SBP >220, headache onset",
                onset_time=720.0,
                onset_duration=30.0,
                peak_duration=180.0,
                recovery_duration=120.0,
                vital_deltas={"sbp": 45.0, "dbp": 25.0, "hr": 15.0},
            ),
        ],
        labels={"expected_outcome": "alert_hypertensive_crisis_at_720s"},
    ))

    # -------- P008: Sepsis — Multi-vital gradual decline --------
    c = cats["sepsis_patient"]
    profiles.append(PatientProfile(
        patient_id="P008", category="sepsis_patient",
        age=int(rng.integers(c["age_range"][0], c["age_range"][1])),
        description="Sepsis patient with progressive multi-organ decline. "
                    "All vitals deteriorate slowly from ~3 min. "
                    "The hardest detection challenge — gradual, multi-signal.",
        hr_baseline=_make_baseline(c["hr"]),
        spo2_baseline=_make_baseline(c["spo2"]),
        sbp_baseline=_make_baseline(c["sbp"]),
        dbp_baseline=_make_baseline(c["dbp"]),
        events=[
            DistressEvent(
                event_type="gradual_deterioration",
                description="Septic shock progression — all vitals worsen slowly",
                onset_time=180.0,
                onset_duration=900.0,  # 15-minute ramp
                peak_duration=600.0,
                recovery_duration=0.0,
                vital_deltas={"hr": 30.0, "spo2": -10.0, "sbp": -25.0, "dbp": -15.0},
                is_gradual=True,
            ),
        ],
        labels={"expected_outcome": "alert_gradual_multi_vital_decline_from_180s"},
    ))

    # -------- P009: Asthma exacerbation — Artifact-heavy scenario --------
    c = cats["asthma_exacerbation"]
    profiles.append(PatientProfile(
        patient_id="P009", category="asthma_exacerbation",
        age=int(rng.integers(c["age_range"][0], c["age_range"][1])),
        description="Asthma patient on rough road transport. Heavy motion artifacts throughout, "
                    "with a real bronchospasm at ~18 min. Tests artifact vs real event discrimination.",
        hr_baseline=_make_baseline(c["hr"]),
        spo2_baseline=_make_baseline(c["spo2"]),
        sbp_baseline=_make_baseline(c["sbp"]),
        dbp_baseline=_make_baseline(c["dbp"]),
        events=[
            DistressEvent(
                event_type="bronchospasm",
                description="Acute bronchospasm — SpO2 drops, HR rises, distinct from motion artifacts",
                onset_time=1080.0,
                onset_duration=20.0,
                peak_duration=120.0,
                recovery_duration=180.0,
                vital_deltas={"spo2": -14.0, "hr": 25.0, "sbp": 10.0},
            ),
        ],
        labels={"expected_outcome": "alert_bronchospasm_at_1080s_suppress_motion_artifacts"},
    ))

    # -------- P010: Diabetic emergency — Bradycardia + hypotension --------
    c = cats["diabetic_emergency"]
    profiles.append(PatientProfile(
        patient_id="P010", category="diabetic_emergency",
        age=int(rng.integers(c["age_range"][0], c["age_range"][1])),
        description="Diabetic patient with insulin shock at ~8 min. "
                    "Bradycardia + hypotension + diaphoresis (simulated via motion). "
                    "Tests low-HR + low-BP combined detection.",
        hr_baseline=_make_baseline(c["hr"]),
        spo2_baseline=_make_baseline(c["spo2"]),
        sbp_baseline=_make_baseline(c["sbp"]),
        dbp_baseline=_make_baseline(c["dbp"]),
        events=[
            DistressEvent(
                event_type="bradycardia_hypotension",
                description="Insulin shock — HR drops, BP drops, tremor artifacts",
                onset_time=480.0,
                onset_duration=60.0,
                peak_duration=240.0,
                recovery_duration=120.0,
                vital_deltas={"hr": -30.0, "sbp": -25.0, "dbp": -15.0},
            ),
        ],
        labels={"expected_outcome": "alert_bradycardia_hypotension_at_480s"},
    ))

    # Print summary
    print(f"Built {len(profiles)} patient profiles:")
    for p in profiles:
        print(f"  {p.summary()}")

    return profiles
