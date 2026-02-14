"""
Domain-Specific Evaluation Metrics for Smart Ambulance Monitoring.

Implements metrics that go beyond standard classification metrics:
1. Event-based precision/recall (not sample-level)
2. Alert latency (how early before the ground-truth event?)
3. Asymmetric cost matrix (missed deterioration vs false alarm)
4. Time-aware false positive rate
5. Clinical utility metrics
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field


@dataclass
class EventMatch:
    """Represents a matched (or unmatched) event + detection pair."""
    event_start: int
    event_end: int
    event_type: str
    detected: bool
    detection_latency: Optional[int] = None  # seconds before/after event start
    confidence_at_detection: Optional[float] = None
    risk_level_at_detection: Optional[str] = None


@dataclass
class EvaluationReport:
    """Complete evaluation results."""
    # Standard metrics
    sample_precision: float = 0.0
    sample_recall: float = 0.0
    sample_f1: float = 0.0

    # Event-based metrics (what matters clinically)
    event_recall: float = 0.0  # % of real events detected
    event_precision: float = 0.0  # % of alerts that correspond to real events
    false_alarm_rate: float = 0.0  # false alerts per hour

    # Latency metrics
    mean_detection_latency: float = 0.0  # avg seconds before event (negative = early)
    median_detection_latency: float = 0.0
    early_detection_rate: float = 0.0  # % of events detected BEFORE onset

    # Clinical cost
    weighted_cost: float = 0.0

    # Detailed breakdowns
    matched_events: List[EventMatch] = field(default_factory=list)
    confusion_matrix: Dict = field(default_factory=dict)


class EvaluationMetrics:
    """Computes domain-specific evaluation metrics.

    Key design decisions:
    - Event-based metrics matter more than sample-level accuracy
    - Detection latency is as important as detection accuracy
    - False negatives (missed deterioration) cost 10x more than false positives
    - Metrics account for temporal tolerance (alert within ±30s of event is a hit)
    """

    def __init__(self, config: dict):
        eval_cfg = config.get("evaluation", {})
        self.tolerance_seconds = eval_cfg.get("tolerance_seconds", 30)
        self.fn_cost = eval_cfg.get("false_negative_cost", 10)
        self.fp_cost = eval_cfg.get("false_positive_cost", 1)
        self.tn_cost = 0
        self.tp_cost = 0

    def evaluate(
        self,
        ground_truth_labels: np.ndarray,
        predicted_flags: np.ndarray,
        anomaly_scores: np.ndarray = None,
        confidence: np.ndarray = None,
        risk_levels: np.ndarray = None,
        event_labels: np.ndarray = None,
    ) -> EvaluationReport:
        """Run full evaluation.

        Args:
            ground_truth_labels: Per-sample ground truth (0=normal, 1=event)
            predicted_flags: Per-sample predictions (0=normal, 1=anomaly)
            anomaly_scores: Per-sample anomaly scores
            confidence: Per-sample confidence scores
            risk_levels: Per-sample risk levels (0=GREEN, 1=AMBER, 2=RED)
            event_labels: Per-sample event type labels (for event-based eval)

        Returns:
            EvaluationReport with all metrics
        """
        report = EvaluationReport()

        # ---- Sample-level metrics ----
        report.sample_precision, report.sample_recall, report.sample_f1 = \
            self._sample_metrics(ground_truth_labels, predicted_flags)

        report.confusion_matrix = self._confusion_matrix(
            ground_truth_labels, predicted_flags
        )

        # ---- Event-based metrics ----
        gt_events = self._extract_events(ground_truth_labels)
        pred_events = self._extract_events(predicted_flags)

        matched = self._match_events(
            gt_events, pred_events, confidence, risk_levels
        )
        report.matched_events = matched

        n_matched = sum(1 for m in matched if m.detected)
        report.event_recall = n_matched / max(len(gt_events), 1)
        report.event_precision = n_matched / max(len(pred_events), 1)

        # ---- False alarm rate (per hour) ----
        n_hours = len(ground_truth_labels) / 3600  # assuming 1Hz
        n_false_alarms = report.confusion_matrix.get("FP", 0)
        # Count false alarm events, not samples
        fp_events = self._count_false_alarm_events(
            ground_truth_labels, predicted_flags
        )
        report.false_alarm_rate = fp_events / max(n_hours, 0.01)

        # ---- Detection latency ----
        latencies = [m.detection_latency for m in matched
                     if m.detected and m.detection_latency is not None]
        if latencies:
            report.mean_detection_latency = np.mean(latencies)
            report.median_detection_latency = np.median(latencies)
            report.early_detection_rate = np.mean(
                [l < 0 for l in latencies]  # Negative = detected before event
            )

        # ---- Weighted cost ----
        cm = report.confusion_matrix
        report.weighted_cost = (
            cm.get("FN", 0) * self.fn_cost +
            cm.get("FP", 0) * self.fp_cost +
            cm.get("TP", 0) * self.tp_cost +
            cm.get("TN", 0) * self.tn_cost
        )

        return report

    def _sample_metrics(
        self,
        ground_truth: np.ndarray,
        predicted: np.ndarray,
    ) -> Tuple[float, float, float]:
        """Standard sample-level precision, recall, F1."""
        tp = np.sum((ground_truth == 1) & (predicted == 1))
        fp = np.sum((ground_truth == 0) & (predicted == 1))
        fn = np.sum((ground_truth == 1) & (predicted == 0))

        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-6)

        return float(precision), float(recall), float(f1)

    def _confusion_matrix(
        self, ground_truth: np.ndarray, predicted: np.ndarray
    ) -> Dict[str, int]:
        """Compute confusion matrix counts."""
        return {
            "TP": int(np.sum((ground_truth == 1) & (predicted == 1))),
            "FP": int(np.sum((ground_truth == 0) & (predicted == 1))),
            "FN": int(np.sum((ground_truth == 1) & (predicted == 0))),
            "TN": int(np.sum((ground_truth == 0) & (predicted == 0))),
        }

    def _extract_events(
        self, labels: np.ndarray
    ) -> List[Tuple[int, int]]:
        """Extract contiguous event regions as (start, end) tuples."""
        events = []
        in_event = False
        start = 0

        for i in range(len(labels)):
            if labels[i] == 1 and not in_event:
                start = i
                in_event = True
            elif labels[i] == 0 and in_event:
                events.append((start, i))
                in_event = False

        if in_event:
            events.append((start, len(labels)))

        return events

    def _match_events(
        self,
        gt_events: List[Tuple[int, int]],
        pred_events: List[Tuple[int, int]],
        confidence: np.ndarray = None,
        risk_levels: np.ndarray = None,
    ) -> List[EventMatch]:
        """Match predicted events to ground truth events within tolerance.

        A prediction matches a ground truth event if it overlaps or
        falls within ±tolerance_seconds of the event boundaries.
        """
        matched = []
        used_preds = set()

        for gt_start, gt_end in gt_events:
            best_pred = None
            best_latency = float("inf")

            for j, (pred_start, pred_end) in enumerate(pred_events):
                if j in used_preds:
                    continue

                # Check if prediction overlaps or is within tolerance
                overlap = (pred_start <= gt_end + self.tolerance_seconds and
                           pred_end >= gt_start - self.tolerance_seconds)

                if overlap:
                    latency = pred_start - gt_start  # Negative = early detection
                    if abs(latency) < abs(best_latency):
                        best_pred = j
                        best_latency = latency

            if best_pred is not None:
                used_preds.add(best_pred)
                conf = float(confidence[gt_start]) if confidence is not None else None
                rl = (["GREEN", "AMBER", "RED"][int(risk_levels[gt_start])]
                      if risk_levels is not None else None)

                matched.append(EventMatch(
                    event_start=gt_start,
                    event_end=gt_end,
                    event_type="distress",
                    detected=True,
                    detection_latency=int(best_latency),
                    confidence_at_detection=conf,
                    risk_level_at_detection=rl,
                ))
            else:
                matched.append(EventMatch(
                    event_start=gt_start,
                    event_end=gt_end,
                    event_type="distress",
                    detected=False,
                ))

        return matched

    def _count_false_alarm_events(
        self,
        ground_truth: np.ndarray,
        predicted: np.ndarray,
    ) -> int:
        """Count false alarm events (contiguous FP regions)."""
        fp_mask = (ground_truth == 0) & (predicted == 1)
        fp_events = self._extract_events(fp_mask.astype(int))
        return len(fp_events)

    def format_report(self, report: EvaluationReport) -> str:
        """Format evaluation report as human-readable string."""
        lines = [
            "=" * 60,
            "EVALUATION REPORT — Smart Ambulance Monitoring System",
            "=" * 60,
            "",
            "--- Sample-Level Metrics ---",
            f"  Precision: {report.sample_precision:.4f}",
            f"  Recall:    {report.sample_recall:.4f}",
            f"  F1 Score:  {report.sample_f1:.4f}",
            "",
            "--- Confusion Matrix ---",
            f"  TP: {report.confusion_matrix.get('TP', 0):>6}  "
            f"FP: {report.confusion_matrix.get('FP', 0):>6}",
            f"  FN: {report.confusion_matrix.get('FN', 0):>6}  "
            f"TN: {report.confusion_matrix.get('TN', 0):>6}",
            "",
            "--- Event-Level Metrics (Clinical) ---",
            f"  Event Recall:    {report.event_recall:.4f}",
            f"  Event Precision: {report.event_precision:.4f}",
            f"  False Alarm Rate: {report.false_alarm_rate:.2f} per hour",
            "",
            "--- Detection Latency ---",
            f"  Mean Latency:  {report.mean_detection_latency:+.1f}s (negative=early)",
            f"  Median Latency: {report.median_detection_latency:+.1f}s",
            f"  Early Detection: {report.early_detection_rate:.1%}",
            "",
            "--- Cost Analysis ---",
            f"  FN cost weight: {self.fn_cost}x  FP cost weight: {self.fp_cost}x",
            f"  Total Weighted Cost: {report.weighted_cost:.0f}",
            "",
            "--- Clinical Interpretation ---",
        ]

        if report.event_recall >= 0.95:
            lines.append("  ✓ Excellent event detection rate (≥95%)")
        elif report.event_recall >= 0.85:
            lines.append("  ○ Good event detection (85-95%), some events missed")
        else:
            lines.append("  ✗ Insufficient event detection (<85%) — SAFETY CONCERN")

        if report.false_alarm_rate <= 2:
            lines.append("  ✓ Low false alarm rate (≤2/hour)")
        elif report.false_alarm_rate <= 5:
            lines.append("  ○ Moderate false alarm rate (2-5/hour)")
        else:
            lines.append("  ✗ High false alarm rate (>5/hour) — ALERT FATIGUE RISK")

        lines.append("=" * 60)
        return "\n".join(lines)
