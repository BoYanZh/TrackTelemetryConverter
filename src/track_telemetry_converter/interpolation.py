from __future__ import annotations

import numpy as np

# Largest sane sensor dropout interval (in milliseconds) before treating missing data
# as an intentional logging gap / dropout that should be masked as NaN.
DEFAULT_GAP_THRESHOLD_MS: float = 1000.0


def _interp_heading(times_target, times_src, values_src):
    """Interpolate GPS bearings along the shortest angular path, in degrees.

    Keep ordinary spans, exact source samples and endpoint holds identical to
    linear interpolation. Only the interiors of wrap-crossing spans need a
    correction. This also avoids propagating NaNs through an unwrapped array.
    """
    values = np.interp(times_target, times_src, values_src)
    delta = np.diff(values_src)
    wraps = np.isfinite(delta) & (np.abs(delta) > 180.0)
    if not np.any(wraps):
        return values
    left = np.searchsorted(times_src, times_target, side="right") - 1
    left = np.clip(left, 0, len(times_src) - 2)
    crossing = wraps[left] & (times_target > times_src[left]) & (times_target < times_src[left + 1])
    idx = left[crossing]
    fraction = (times_target[crossing] - times_src[idx]) / (times_src[idx + 1] - times_src[idx])
    shortest_delta = (delta[idx] + 180.0) % 360.0 - 180.0
    values[crossing] = (values_src[idx] + fraction * shortest_delta) % 360.0
    return values


def _interp_zoh(times_target, times_src, values_src):
    idx = np.searchsorted(times_src, times_target, side="right") - 1
    idx = np.clip(idx, 0, len(values_src) - 1)
    return values_src[idx]


def _mask_interp_outside_range(values, times_target, times_src):
    """Mark targets outside the source recording window as unavailable.

    Linear interpolation and zero-order hold otherwise extend the first/last
    sample indefinitely. Exact endpoint samples remain valid.
    """
    if len(times_src) == 0:
        return np.full_like(values, np.nan, dtype=np.float64)
    outside = (times_target < times_src[0]) | (times_target > times_src[-1])
    if not np.any(outside):
        return values
    masked = np.array(values, dtype=np.float64, copy=True)
    masked[outside] = np.nan
    return masked


def _mask_interp_gaps(values, times_target, times_src, gap_threshold_ms=DEFAULT_GAP_THRESHOLD_MS):
    """Set interpolated values to NaN where consecutive source samples are
    separated by more than gap_threshold_ms (dropped frames / gap artifacts).
    """
    if len(times_src) < 2:
        return values
    gap_ms = np.diff(times_src) * 1000.0
    gap_idx = np.where(gap_ms > gap_threshold_ms)[0]
    if len(gap_idx) == 0:
        return values
    values = np.array(values, dtype=np.float64, copy=True)
    if np.all(times_target[1:] >= times_target[:-1]):
        # Resampled clocks are sorted. Locate just the missing intervals rather
        # than scanning the entire output once per gap. Strict bounds preserve
        # recorded endpoints, including repeated target timestamps.
        starts = np.searchsorted(times_target, times_src[gap_idx], side="right")
        ends = np.searchsorted(times_target, times_src[gap_idx + 1], side="left")
        for start, end in zip(starts, ends, strict=True):
            values[start:end] = np.nan
    else:
        # Keep the helper's existing semantics for irregular caller-owned clocks.
        for i in gap_idx:
            t0, t1 = times_src[i], times_src[i + 1]
            values[(times_target > t0) & (times_target < t1)] = np.nan
    return values
