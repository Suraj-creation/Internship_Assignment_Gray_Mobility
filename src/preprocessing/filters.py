"""
Signal Processing Filters for Vital Sign Preprocessing.

Implements clinically appropriate filters for removing noise
while preserving physiologically meaningful signal features.
"""

import numpy as np
from typing import Optional


def hampel_filter(signal: np.ndarray, window_size: int = 11, threshold: float = 3.0) -> tuple:
    """Hampel identifier — robust outlier detection using median absolute deviation.

    Unlike mean/std-based methods, the Hampel filter is resistant to the
    very outliers it's trying to detect (breakdown point = 50%).

    For vital signs, this is ideal because:
    - Motion artifacts create extreme but short-lived spikes
    - The median is unaffected by a few corrupted samples in the window

    Args:
        signal: Input signal array
        window_size: Half-window size (total window = 2*window_size + 1)
        threshold: Number of MADs to consider as outlier (3 = ~99.7% confidence)

    Returns:
        Tuple of (filtered_signal, outlier_indices)
    """
    n = len(signal)
    filtered = signal.copy()
    outlier_indices = []
    k = 1.4826  # Scale factor for MAD → std estimation (Gaussian assumption)

    half_win = window_size // 2

    for i in range(half_win, n - half_win):
        window = signal[i - half_win:i + half_win + 1]
        median = np.median(window)
        mad = k * np.median(np.abs(window - median))

        if mad < 1e-6:
            # All values nearly identical — skip
            continue

        if np.abs(signal[i] - median) > threshold * mad:
            filtered[i] = median
            outlier_indices.append(i)

    return filtered, np.array(outlier_indices, dtype=int)


def moving_median_filter(signal: np.ndarray, window_size: int = 5) -> np.ndarray:
    """Moving median filter — preserves edges better than moving average.

    For vital signs, median filters are preferred because:
    - They don't smooth out genuine rapid changes (e.g., onset of tachycardia)
    - They completely remove impulse noise (single-sample spikes)

    Args:
        signal: Input signal
        window_size: Window size (should be odd)

    Returns:
        Median-filtered signal
    """
    if window_size % 2 == 0:
        window_size += 1

    n = len(signal)
    filtered = np.zeros(n)
    half = window_size // 2

    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        filtered[i] = np.median(signal[start:end])

    return filtered


def exponential_moving_average(signal: np.ndarray, alpha: float = 0.1) -> np.ndarray:
    """Exponential Moving Average (EMA) — adaptive smoothing.

    Used for trend estimation. The alpha parameter controls the trade-off
    between responsiveness and smoothness:
    - Low alpha (0.01-0.05): smooth baseline estimation
    - High alpha (0.2-0.5): responsive trend following

    Args:
        signal: Input signal
        alpha: Smoothing factor (0 < alpha < 1)

    Returns:
        EMA-smoothed signal
    """
    ema = np.zeros_like(signal)
    ema[0] = signal[0]

    for i in range(1, len(signal)):
        if np.isnan(signal[i]):
            ema[i] = ema[i - 1]
        else:
            ema[i] = alpha * signal[i] + (1 - alpha) * ema[i - 1]

    return ema


def interpolate_gaps(
    signal: np.ndarray,
    gap_mask: np.ndarray,
    max_gap_length: int = 5,
) -> tuple:
    """Linear interpolation for short missing data gaps.

    Safety decision: Only interpolate gaps shorter than max_gap_length.
    Longer gaps are left marked as unreliable — we do not fabricate data
    over extended periods.

    Args:
        signal: Input signal with possible gaps
        gap_mask: Boolean mask (True = missing/unreliable)
        max_gap_length: Maximum gap length to interpolate (in samples)

    Returns:
        Tuple of (interpolated_signal, was_interpolated_mask)
    """
    interpolated = signal.copy()
    was_interpolated = np.zeros_like(gap_mask)

    # Find contiguous gap segments
    gap_changes = np.diff(gap_mask.astype(int))
    gap_starts = np.where(gap_changes == 1)[0] + 1
    gap_ends = np.where(gap_changes == -1)[0] + 1

    # Handle edge cases
    if gap_mask[0]:
        gap_starts = np.insert(gap_starts, 0, 0)
    if gap_mask[-1]:
        gap_ends = np.append(gap_ends, len(gap_mask))

    for start, end in zip(gap_starts, gap_ends):
        gap_length = end - start

        if gap_length <= max_gap_length and start > 0 and end < len(signal):
            # Linear interpolation between boundary values
            left_val = signal[start - 1]
            right_val = signal[min(end, len(signal) - 1)]
            interpolated[start:end] = np.linspace(left_val, right_val, gap_length)
            was_interpolated[start:end] = True

    return interpolated, was_interpolated
