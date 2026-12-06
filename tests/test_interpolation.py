"""Gap-mask boundary and compatibility checks against the scalar definition."""

import numpy as np
import pytest

from track_telemetry_converter.interpolation import _mask_interp_gaps


def _reference(values, target, source, threshold=1000.0):
    expected = values.copy()
    for a, b in zip(source[:-1], source[1:], strict=True):
        if (b - a) * 1000.0 > threshold:
            expected[(target > a) & (target < b)] = np.nan
    return expected


@pytest.mark.parametrize("reverse", [False, True])
def test_gap_mask_preserves_endpoints_outside_samples_and_input(reverse):
    target = np.array([-1, 0, 0.5, 1, 1.25, 2, 3, 3, 3.25, 4, 4.25, 6, 7.0])
    if reverse:
        target = target[::-1]
    source = np.array([0, 1, 3, 4, 6.0])
    values = np.arange(target.size, dtype=float)
    values[0] = np.nan
    saved = values.copy()
    actual = _mask_interp_gaps(values, target, source)
    np.testing.assert_array_equal(actual, _reference(values, target, source))
    np.testing.assert_array_equal(values, saved)


@pytest.mark.parametrize("source", [[], [1], [0, 1], [0, 0, 1], [0, 1.000001]])
def test_gap_threshold_is_strict_and_empty_inputs_are_supported(source):
    source = np.array(source, dtype=float)
    target = np.array([0.0, 0.5, 1])
    values = np.ones(3)
    np.testing.assert_array_equal(
        _mask_interp_gaps(values, target, source), _reference(values, target, source),
    )
    assert _mask_interp_gaps(np.array([]), np.array([]), source).size == 0


def test_gap_mask_unsorted_clocks_and_nonfinite_targets_keep_legacy_semantics():
    source = np.array([0, 4, 2, 5, 5, 5.5])
    target = np.array([np.nan, 3, -np.inf, 0, 4, 2, np.inf, 5])
    values = np.arange(target.size, dtype=float)
    np.testing.assert_array_equal(
        _mask_interp_gaps(values, target, source), _reference(values, target, source),
    )


def test_many_gaps_match_reference_with_duplicates_and_custom_threshold():
    rng = np.random.default_rng(123)
    source = np.cumsum(rng.choice([0, 0.1, 0.75, 2.0], size=1000))
    target = np.sort(np.concatenate((rng.uniform(-1, source[-1] + 1, 5000), source)))
    values = np.cos(target)
    for threshold in (0, 750, 1000):
        np.testing.assert_array_equal(
            _mask_interp_gaps(values, target, source, threshold),
            _reference(values, target, source, threshold),
        )
