"""
Multi-Scale Windowing for Anomaly Detection.

Implements sliding windows at multiple temporal scales to capture both
acute events and gradual trends — the key requirement from Part 2A.

Rationale for multi-scale approach:
- 5s (acute): Captures sudden cardiac arrest, sensor failure, seizure
- 30s (short-term): Captures rapid deterioration (desaturation, tachycardia)
- 5min (medium-term): Captures trending changes (gradual hemorrhage)
- 15min (long-term): Captures baseline drift, sustained abnormality
"""

import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass


@dataclass
class WindowConfig:
    """Configuration for a single temporal scale window."""
    name: str
    size_seconds: int
    stride_seconds: int  # Overlap stride

    @property
    def description(self) -> str:
        return f"{self.name} ({self.size_seconds}s, stride {self.stride_seconds}s)"


class MultiScaleWindowing:
    """Manages multi-scale sliding windows over time-series data.

    Creates overlapping windows at 4 temporal scales. Each scale
    is optimized for different types of clinical events.
    """

    DEFAULT_SCALES = [
        WindowConfig("acute", 5, 2),        # 5s window, 2s stride
        WindowConfig("short_term", 30, 10),  # 30s window, 10s stride
        WindowConfig("medium_term", 300, 60),  # 5min window, 1min stride
        WindowConfig("long_term", 900, 300),  # 15min window, 5min stride
    ]

    def __init__(self, config: dict, sampling_rate: float = 1.0):
        """
        Args:
            config: anomaly_detection.windows section from config
            sampling_rate: Samples per second
        """
        self.sampling_rate = sampling_rate
        windows_cfg = config.get("windows", {})

        self.scales = [
            WindowConfig("acute", windows_cfg.get("acute_seconds", 5), 2),
            WindowConfig("short_term", windows_cfg.get("short_term_seconds", 30), 10),
            WindowConfig("medium_term", windows_cfg.get("medium_term_seconds", 300), 60),
            WindowConfig("long_term", windows_cfg.get("long_term_seconds", 900), 300),
        ]

    def extract_windows(
        self,
        signal: np.ndarray,
        scale_name: str = None,
    ) -> List[Tuple[int, int, np.ndarray]]:
        """Extract sliding windows at a specific temporal scale.

        Args:
            signal: Input signal array
            scale_name: Name of the scale ('acute', 'short_term', etc.)
                       If None, returns windows for all scales

        Returns:
            List of (start_idx, end_idx, window_data) tuples
        """
        if scale_name is not None:
            scales = [s for s in self.scales if s.name == scale_name]
        else:
            scales = self.scales

        all_windows = []
        for scale in scales:
            win_size = int(scale.size_seconds * self.sampling_rate)
            stride = int(scale.stride_seconds * self.sampling_rate)
            n = len(signal)

            for start in range(0, n - win_size + 1, stride):
                end = start + win_size
                all_windows.append((start, end, signal[start:end]))

        return all_windows

    def extract_multi_signal_windows(
        self,
        signals: Dict[str, np.ndarray],
        scale_name: str,
    ) -> List[Tuple[int, int, Dict[str, np.ndarray]]]:
        """Extract synchronized windows across multiple signal channels.

        All channels share the same window boundaries, enabling
        cross-signal analysis (e.g., HR-SpO2 correlation in a window).

        Args:
            signals: Dict mapping signal name → array
            scale_name: Temporal scale name

        Returns:
            List of (start_idx, end_idx, {sig_name: window_data}) tuples
        """
        scale = next((s for s in self.scales if s.name == scale_name), self.scales[0])
        win_size = int(scale.size_seconds * self.sampling_rate)
        stride = int(scale.stride_seconds * self.sampling_rate)
        n = len(list(signals.values())[0])

        windows = []
        for start in range(0, n - win_size + 1, stride):
            end = start + win_size
            window_signals = {
                name: sig[start:end] for name, sig in signals.items()
            }
            windows.append((start, end, window_signals))

        return windows

    def get_scale_config(self, scale_name: str) -> WindowConfig:
        """Get configuration for a named scale."""
        return next((s for s in self.scales if s.name == scale_name), self.scales[0])
