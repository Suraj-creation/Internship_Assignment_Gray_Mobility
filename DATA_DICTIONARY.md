# Data Dictionary — Synthetic Vital Sign Dataset

## Overview

This dataset contains synthetically generated vital sign data simulating ambulance patient transport. Data is generated at 1 Hz (one sample per second) for 30 minutes per patient, covering 10 clinically diverse patient profiles.

## Signal Specifications

| Signal | Column Name | Unit | Sampling Rate | Sensor Range | Clinical Normal |
|--------|-------------|------|---------------|--------------|-----------------|
| Heart Rate | `hr` | bpm | 1 Hz | 20–250 bpm | 60–100 bpm |
| SpO₂ | `spo2` | % | 1 Hz | 0–100% | 95–100% |
| Systolic BP | `sbp` | mmHg | 1 Hz | 20–300 mmHg | 90–140 mmHg |
| Diastolic BP | `dbp` | mmHg | 1 Hz | 10–200 mmHg | 60–90 mmHg |
| Motion | `motion` | g | 1 Hz | 0–5 g | 0–0.3 g |
| Timestamp | `timestamp_s` | seconds | — | 0–1800 | — |
| Patient ID | `patient_id` | string | — | — | — |
| Ground Truth | `ground_truth` | 0/1 | — | — | 0=normal, 1=event |

## Patient Categories

| ID | Category | Age | Conditions | Scheduled Events |
|----|----------|-----|------------|------------------|
| P001 | Healthy Adult | 35 | None | None (baseline control) |
| P002 | Cardiac (Elderly) | 72 | Atrial fibrillation | SVT at 5 min |
| P003 | Respiratory | 65 | COPD | Desaturation at 8 min |
| P004 | Trauma | 28 | Hemorrhagic shock | BP drop at 3 min |
| P005 | Pediatric | 8 | None | Febrile tachycardia at 10 min |
| P006 | Obstetric | 30 | Pre-eclampsia | BP spike at 7 min |
| P007 | Sepsis | 58 | Infection | Gradual deterioration 5–20 min |
| P008 | Diabetic | 45 | Type 2 diabetes | Hypoglycemic tachycardia at 12 min |
| P009 | Neurological | 55 | Stroke | Hypertensive crisis at 6 min |
| P010 | Multi-trauma | 40 | Multiple injuries | Two events (4 min, 15 min) |

## Noise Models Applied

1. **Gaussian Sensor Noise**: Simulates inherent measurement variability (±2 bpm for HR, ±1% for SpO2)
2. **Motion Artifacts**: Correlated with ambulance vibration signal, primarily affects SpO2 and HR
3. **Sensor Dropouts**: Random missing data segments (NaN), 0.5% probability per sample
4. **Baseline Wander**: Low-frequency drift from electrode impedance changes

## Ground Truth Labels

- `0` — Normal (includes periods with noise but no clinical event)
- `1` — Distress event (clinical deterioration that should trigger an alert)

Artifact periods are NOT labeled as events. The system must distinguish sensor artifacts from clinical events.

## Assumptions

1. **1 Hz sampling**: Real monitors sample at 50-500 Hz. We use 1 Hz to represent processed/averaged readings.
2. **Simple BP model**: Real BP is pulsatile. We model cycle-averaged systolic/diastolic.
3. **Independent noise**: In reality, noise sources may be correlated across channels.
4. **Instantaneous events**: Event envelopes use sigmoid onset; real deterioration may have more complex dynamics.

## Limitations

1. No respiratory rate signal (often not continuously monitored in ambulances)
2. No ECG waveform (would enable arrhythmia detection)
3. No capnography (EtCO₂ is increasingly used in advanced ambulances)
4. Synthetic data cannot capture the full complexity of real physiological responses
5. Patient interactions (movement, talking, procedures) are not modeled
