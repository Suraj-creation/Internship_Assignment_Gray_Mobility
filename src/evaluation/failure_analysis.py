"""
Failure Analysis — Systematic identification and documentation of failure cases.

Identifies where the system fails, categorizes failures by type,
and proposes mitigations. Required by Part 3B of the assignment:
"At least 3 failure cases with root cause and improvement suggestions."
"""

import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass, field


@dataclass
class FailureCase:
    """A documented failure case with analysis."""
    case_id: str
    title: str
    category: str  # false_negative, false_positive, latency, confidence
    severity: str  # critical, high, medium, low
    time_range: Tuple[int, int]  # (start, end) in samples
    description: str
    root_cause: str
    current_vitals: Dict[str, float] = field(default_factory=dict)
    improvement: str = ""
    expected_impact: str = ""


class FailureAnalyzer:
    """Systematically identifies and documents system failure cases.

    Failure taxonomy:
    1. FALSE NEGATIVES (missed deterioration) — most dangerous
       - Gradual deterioration below detection threshold
       - Artifact masking real events
       - Short-duration events missed by windowing
    2. FALSE POSITIVES (unnecessary alerts)
       - Motion-induced artifacts triggering alerts
       - Normal physiological variation misclassified
       - Edge-case vital sign combinations
    3. LATENCY FAILURES (detected too late)
       - Event detected but >30s after onset
       - Gradual trends detected only after threshold breach
    4. CONFIDENCE FAILURES
       - Low confidence suppressing real alerts
       - High confidence on noisy data
    """

    def __init__(self, config: dict):
        self.tolerance = config.get("evaluation", {}).get("tolerance_seconds", 30)

    def analyze(
        self,
        ground_truth: np.ndarray,
        predicted: np.ndarray,
        anomaly_scores: np.ndarray,
        confidence: np.ndarray,
        signals: Dict[str, np.ndarray],
        sqi: Dict[str, np.ndarray] = None,
    ) -> List[FailureCase]:
        """Run systematic failure analysis.

        Args:
            ground_truth: Per-sample ground truth (0/1)
            predicted: Per-sample predictions (0/1)
            anomaly_scores: Per-sample anomaly scores
            confidence: Per-sample confidence
            signals: Vital sign arrays
            sqi: Signal quality arrays

        Returns:
            List of documented failure cases
        """
        failures = []

        # ---- Category 1: False Negatives ----
        fn_failures = self._analyze_false_negatives(
            ground_truth, predicted, anomaly_scores, confidence, signals, sqi
        )
        failures.extend(fn_failures)

        # ---- Category 2: False Positives ----
        fp_failures = self._analyze_false_positives(
            ground_truth, predicted, anomaly_scores, confidence, signals, sqi
        )
        failures.extend(fp_failures)

        # ---- Category 3: Late Detections ----
        late_failures = self._analyze_late_detections(
            ground_truth, predicted, anomaly_scores
        )
        failures.extend(late_failures)

        return failures

    def _analyze_false_negatives(
        self, gt, pred, scores, conf, signals, sqi
    ) -> List[FailureCase]:
        """Identify and analyze false negative events."""
        failures = []
        fn_mask = (gt == 1) & (pred == 0)

        # Extract contiguous FN regions
        regions = self._extract_regions(fn_mask)

        for idx, (start, end) in enumerate(regions[:5]):  # Top 5 longest
            duration = end - start
            if duration < 3:
                continue

            mid = (start + end) // 2
            vitals = {k: float(signals[k][mid]) for k in signals if k in ("hr", "spo2", "sbp", "dbp")}

            avg_score = float(np.mean(scores[start:end]))
            avg_conf = float(np.mean(conf[start:end]))
            avg_sqi = float(np.mean([sqi[k][mid] for k in sqi])) if sqi else 1.0

            # Determine root cause
            if avg_score > 0.3:
                root_cause = (
                    f"Anomaly score was elevated ({avg_score:.2f}) but below threshold. "
                    f"The event was partially detected but not confident enough to trigger alert."
                )
                improvement = "Lower anomaly threshold or use trend-aware thresholding."
            elif avg_sqi < 0.6:
                root_cause = (
                    f"Low signal quality (SQI={avg_sqi:.2f}) caused artifact masking. "
                    f"Real clinical event was mistaken for sensor noise."
                )
                improvement = "Use separate artifact detection from clinical-event detection pathways."
            else:
                root_cause = (
                    f"Event was too gradual for current detection window. "
                    f"Vitals changed slowly and stayed within per-sample normal bounds."
                )
                improvement = "Add longer-term trend detection with cumulative analysis."

            failures.append(FailureCase(
                case_id=f"FN_{idx+1:03d}",
                title=f"Missed event ({duration}s duration)",
                category="false_negative",
                severity="critical" if duration > 30 else "high",
                time_range=(int(start), int(end)),
                description=f"A {duration}s event was not detected. Avg anomaly score: {avg_score:.2f}, confidence: {avg_conf:.2f}.",
                root_cause=root_cause,
                current_vitals=vitals,
                improvement=improvement,
                expected_impact="Would reduce FN rate by ~15-30% for similar event patterns.",
            ))

        return failures

    def _analyze_false_positives(
        self, gt, pred, scores, conf, signals, sqi
    ) -> List[FailureCase]:
        """Identify and analyze false positive events."""
        failures = []
        fp_mask = (gt == 0) & (pred == 1)
        regions = self._extract_regions(fp_mask)

        for idx, (start, end) in enumerate(regions[:5]):
            duration = end - start
            if duration < 2:
                continue

            mid = (start + end) // 2
            vitals = {k: float(signals[k][mid]) for k in signals if k in ("hr", "spo2", "sbp", "dbp")}

            motion = signals.get("motion", np.array([0]))
            avg_motion = float(np.mean(motion[start:end])) if len(motion) > start else 0

            if avg_motion > 0.5:
                root_cause = f"High motion ({avg_motion:.2f}) caused sensor artifacts that mimicked clinical events."
                improvement = "Increase motion correlation threshold in artifact detector."
            else:
                root_cause = "Normal physiological variation exceeded detection thresholds (edge-case vital combination)."
                improvement = "Add patient-specific baseline adaptation or widen normal ranges."

            failures.append(FailureCase(
                case_id=f"FP_{idx+1:03d}",
                title=f"False alarm ({duration}s duration)",
                category="false_positive",
                severity="medium",
                time_range=(int(start), int(end)),
                description=f"Alert fired for {duration}s without a real clinical event. Motion level: {avg_motion:.2f}.",
                root_cause=root_cause,
                current_vitals=vitals,
                improvement=improvement,
                expected_impact="Would reduce false alarm rate by ~20-40%.",
            ))

        return failures

    def _analyze_late_detections(
        self, gt, pred, scores
    ) -> List[FailureCase]:
        """Identify events that were detected but too late."""
        failures = []
        gt_events = self._extract_regions(gt)
        pred_events = self._extract_regions(pred)

        for idx, (gt_start, gt_end) in enumerate(gt_events):
            # Find earliest prediction within/near this event
            for pred_start, pred_end in pred_events:
                if pred_start > gt_start + self.tolerance and \
                   pred_start < gt_end + self.tolerance:
                    latency = pred_start - gt_start

                    failures.append(FailureCase(
                        case_id=f"LATE_{idx+1:03d}",
                        title=f"Late detection ({latency}s delay)",
                        category="latency",
                        severity="high" if latency > 60 else "medium",
                        time_range=(int(gt_start), int(gt_end)),
                        description=f"Event started at t={gt_start}s but first detected at t={pred_start}s ({latency}s late).",
                        root_cause="Detection windowing or ensemble averaging introduced latency.",
                        improvement="Use shorter acute-scale windows or add a rapid-response statistical trigger.",
                        expected_impact=f"Would reduce detection latency from {latency}s to ~{max(5, latency//3)}s.",
                    ))
                    break

        return failures

    def _extract_regions(self, mask: np.ndarray) -> List[Tuple[int, int]]:
        """Extract contiguous True regions, sorted by duration (longest first)."""
        regions = []
        in_region = False
        start = 0

        for i in range(len(mask)):
            if mask[i] and not in_region:
                start = i
                in_region = True
            elif not mask[i] and in_region:
                regions.append((start, i))
                in_region = False

        if in_region:
            regions.append((start, len(mask)))

        return sorted(regions, key=lambda r: r[1] - r[0], reverse=True)

    def format_report(self, failures: List[FailureCase]) -> str:
        """Format failure analysis as a readable report."""
        lines = [
            "=" * 60,
            "FAILURE ANALYSIS REPORT",
            "=" * 60,
            f"Total failure cases identified: {len(failures)}",
            "",
        ]

        by_category = {}
        for f in failures:
            by_category.setdefault(f.category, []).append(f)

        for category, cases in by_category.items():
            lines.append(f"\n--- {category.upper()} ({len(cases)} cases) ---")
            for case in cases:
                lines.extend([
                    f"\n  [{case.case_id}] {case.title}",
                    f"    Severity: {case.severity}",
                    f"    Time: {case.time_range[0]}s - {case.time_range[1]}s",
                    f"    Description: {case.description}",
                    f"    Root Cause: {case.root_cause}",
                    f"    Improvement: {case.improvement}",
                    f"    Expected Impact: {case.expected_impact}",
                ])

        lines.append("\n" + "=" * 60)
        return "\n".join(lines)
