"""GPS course heading, angular resampling and signed yaw-rate derivation."""

import numpy as np
import pytest

from track_telemetry_converter.channels import (
    CH_CG_ACCEL_LAT,
    CH_GPS_HEADING,
    CH_GROUND_SPEED,
    CH_YAW_RATE,
)
from track_telemetry_converter.derived import (
    course_heading_from_gps,
    derive_cg_accel_lateral,
    derive_yaw_rate_from_gps_heading,
    ensure_gps_heading,
)
from track_telemetry_converter.log import DataLog
from track_telemetry_converter.models import Channel


def _log_with_gps(n=200, freq=20.0, lat0=39.0, lon0=-122.0, dlat=0.0, dlon=0.0001):
    log = DataLog()
    t = np.arange(n) / freq
    log.add_channel("GPS Latitude", "deg", float, 7)
    log.channels["GPS Latitude"].set_samples(t, lat0 + dlat * np.arange(n))
    log.add_channel("GPS Longitude", "deg", float, 7)
    log.channels["GPS Longitude"].set_samples(t, lon0 + dlon * np.arange(n))
    return log


def test_course_heading_cardinal():
    # Due east.
    h = course_heading_from_gps([39.0, 39.0, 39.0], [-122.0, -121.999, -121.998])
    np.testing.assert_allclose(h, [90, 90, 90], atol=0.5)
    # Due south.
    h = course_heading_from_gps([39.0, 38.999, 38.998], [-122.0, -122.0, -122.0])
    np.testing.assert_allclose(h, [180, 180, 180], atol=0.5)


def test_ensure_adds_missing_heading():
    log = _log_with_gps()
    assert ensure_gps_heading(log) is True
    assert "GPS Heading" in log.channels
    np.testing.assert_allclose(
        np.asarray(log.channels["GPS Heading"].values, dtype=float),
        np.full(200, 90.0),
        atol=1.0,
    )
    assert log.metadata.get("gps_heading_synthetic") is True


def test_ensure_keeps_recorded_heading():
    log = _log_with_gps()
    t = np.arange(200) / 20.0
    log.add_channel("GPS Heading", "deg", float, 3)
    log.channels["GPS Heading"].set_samples(t, np.full(200, 42.0))
    assert ensure_gps_heading(log) is False
    np.testing.assert_allclose(
        np.asarray(log.channels["GPS Heading"].values, dtype=float),
        np.full(200, 42.0),
    )


def test_ensure_without_gps_returns_false():
    log = DataLog()
    log.add_channel("Ground Speed", "km/h", float, 2)
    log.channels["Ground Speed"].set_samples([0.0, 0.1], [10.0, 10.0])
    assert ensure_gps_heading(log) is False
    assert "GPS Heading" not in log.channels


def test_ensure_handles_mismatched_clocks():
    log = DataLog()
    t_lat = np.arange(100) / 10.0
    t_lon = np.arange(200) / 20.0
    log.add_channel("GPS Latitude", "deg", float, 7)
    log.channels["GPS Latitude"].set_samples(t_lat, np.full(100, 39.0))
    log.add_channel("GPS Longitude", "deg", float, 7)
    log.channels["GPS Longitude"].set_samples(t_lon, -122.0 + 0.0001 * np.arange(200))
    assert ensure_gps_heading(log) is True
    vals = np.asarray(log.channels["GPS Heading"].values, dtype=float)
    assert len(vals) == 100
    assert np.all(np.isfinite(vals))


def _log_with_heading(times, headings, speed=None, speed_units="km/h"):
    log = DataLog()
    log.add_channel(CH_GPS_HEADING, "deg", float, 3)
    log.channels[CH_GPS_HEADING].set_samples(times, headings)
    if speed is not None:
        log.add_channel(CH_GROUND_SPEED, speed_units, float, 2)
        log.channels[CH_GROUND_SPEED].set_samples(times, speed)
    return log


@pytest.mark.parametrize(
    "headings, expected",
    [
        ([359, 1], [359, 359, 359.5, 0, 0.5, 1, 1]),
        ([1, 359], [1, 1, 0.5, 0, 359.5, 359, 359]),
    ],
)
@pytest.mark.parametrize("mask_gaps", [False, True])
def test_heading_resample_shortest_path_and_endpoint_hold(headings, expected, mask_gaps):
    channel = Channel(CH_GPS_HEADING, "deg", float, 3)
    channel.set_samples([0, 1], headings)
    channel.resample(-0.25, 1.5, 4, mask_interp_gaps=mask_gaps)
    np.testing.assert_array_equal(channel.timestamps, np.arange(-1, 6) / 4)
    np.testing.assert_allclose(channel.values, expected)


def test_heading_resample_recovers_after_missing_samples():
    channel = Channel(CH_GPS_HEADING, "deg", float, 3)
    channel.set_samples(np.arange(7), [359, 1, np.nan, 1, 359, np.nan, 45])
    channel.resample(0, 6.5, 2)
    np.testing.assert_allclose(
        channel.values,
        [359, 0, 1, np.nan, np.nan, np.nan, 1, 0, 359, np.nan, np.nan, np.nan, 45],
    )


def test_heading_resample_preserves_nonwrapping_spans_exactly():
    times = np.arange(4)
    headings = np.array([350.1234, 359.2345, 0.1234, 20.5678])
    channel = Channel(CH_GPS_HEADING, "deg", float, 3)
    channel.set_samples(times, headings)
    channel.resample(0, 4, 7)
    ordinary = (channel.timestamps <= 1) | (channel.timestamps >= 2)
    np.testing.assert_array_equal(
        channel.values[ordinary], np.interp(channel.timestamps[ordinary], times, headings),
    )
    np.testing.assert_array_equal(headings, [350.1234, 359.2345, 0.1234, 20.5678])


@pytest.mark.parametrize("mask_gaps", [False, True])
@pytest.mark.parametrize("name", [CH_GROUND_SPEED, CH_YAW_RATE, "Gear"])
def test_heading_fix_keeps_continuous_and_discrete_resampling(name, mask_gaps):
    channel = Channel(name, "", float, 2)
    channel.set_samples([0, 2], [359, 1])
    channel.resample(0, 2.5, 2, mask_interp_gaps=mask_gaps)
    if name == "Gear":
        expected = [359, 359, 359, 359, 1]
    elif mask_gaps:
        expected = [359, np.nan, np.nan, np.nan, 1]
    else:
        expected = [359, 269.5, 180, 90.5, 1]
    np.testing.assert_allclose(channel.values, expected)


@pytest.mark.parametrize(
    "headings, expected_yaw", [([350, 0, 10, 20], -20), ([10, 0, 350, 340], 20)],
)
def test_resampled_heading_retains_physical_yaw_and_lateral_sign(headings, expected_yaw):
    log = _log_with_heading(np.arange(4) / 2, headings, speed=np.full(4, 36.0))
    log.resample(4)
    derive_yaw_rate_from_gps_heading(log)
    derive_cg_accel_lateral(log)
    # GPS bearings increase clockwise; chassis yaw and lateral G are positive left.
    np.testing.assert_allclose(log.channels[CH_YAW_RATE].values, expected_yaw, atol=1e-12)
    np.testing.assert_allclose(
        log.channels[CH_CG_ACCEL_LAT].values, 10 * np.radians(expected_yaw) / 9.80665,
    )
    assert log.metadata["yaw_rate_source"] == "gps_heading_derivative"
    assert log.metadata["yaw_axis_sign_verified"] is False


def test_yaw_recovers_at_each_finite_run_without_smoothing_across_gaps():
    times = np.arange(34) / 20
    headings = np.full(34, np.nan)
    headings[1:13] = (358 + np.arange(12) * 0.5) % 360
    headings[14:26] = (2 - np.arange(12)) % 360
    headings[27] = 150  # No neighbouring heading: derivative is unavailable.
    headings[29:31] = [270, 272]  # Shorter than the four-sample smoothing window.
    log = _log_with_heading(times, headings)
    derive_yaw_rate_from_gps_heading(log)
    expected = np.full(34, np.nan)
    expected[1:13] = -10
    expected[14:26] = 20
    expected[29:31] = -40
    np.testing.assert_array_equal(log.channels[CH_YAW_RATE].timestamps, times)
    np.testing.assert_allclose(log.channels[CH_YAW_RATE].values, expected, atol=1e-10)


@pytest.mark.parametrize("headings", [[np.nan] * 5, [np.nan, 42, np.nan], [42]])
@pytest.mark.parametrize("speed", [0.0, 30.0])
def test_yaw_missing_and_singleton_runs_stay_unavailable_even_at_low_speed(headings, speed):
    log = _log_with_heading(np.arange(len(headings)) / 20, headings, np.full(len(headings), speed))
    derive_yaw_rate_from_gps_heading(log)
    yaw = log.channels[CH_YAW_RATE]
    assert len(yaw.values) == len(headings)
    assert np.all(np.isnan(yaw.values))


@pytest.mark.parametrize("headings, expected_yaw", [([359, 1], -2), ([1, 359], 2)])
def test_yaw_two_sample_run_uses_one_sided_derivative(headings, expected_yaw):
    log = _log_with_heading([0, 1], headings)
    derive_yaw_rate_from_gps_heading(log)
    np.testing.assert_allclose(log.channels[CH_YAW_RATE].values, expected_yaw)


@pytest.mark.parametrize("turn_sign", [-1, 1])
def test_masked_gap_keeps_heading_endpoints_and_yaw_recovers(turn_sign):
    # Each recording block is short; only the interval strictly inside (0.5, 2)
    # is missing. A completely different heading after the gap must not affect
    # derivatives on either side of it.
    times = np.array([0, 0.25, 0.5, 2, 2.25, 2.5])
    headings = np.array([359, 0, 1, 151, 150, 149]) * turn_sign % 360
    log = _log_with_heading(times, headings, np.full(6, 36.0))
    log.resample(20, mask_interp_gaps=True)
    heading = log.channels[CH_GPS_HEADING]
    gap = (heading.timestamps > 0.5) & (heading.timestamps < 2)
    assert np.all(np.isnan(heading.values[gap]))
    for time, expected in zip(times[:-1], headings[:-1], strict=True):
        np.testing.assert_allclose(heading.values[heading.timestamps == time], [expected])
    derive_yaw_rate_from_gps_heading(log)
    expected_yaw = np.full(len(heading.values), np.nan)
    expected_yaw[heading.timestamps <= 0.5] = -4 * turn_sign
    expected_yaw[heading.timestamps >= 2] = 4 * turn_sign
    np.testing.assert_allclose(log.channels[CH_YAW_RATE].values, expected_yaw, atol=1e-10)


@pytest.mark.parametrize("speed_units, speeds", [("km/h", [4, 5]), ("mph", [3, 4])])
def test_finite_yaw_keeps_legacy_smoothing_clipping_and_speed_gate(speed_units, speeds):
    times = np.arange(80) / 20
    headings = (350 + 60 * times + 15 * np.sin(8 * times)) % 360
    speed = np.resize(speeds, len(times))
    log = _log_with_heading(times, headings, speed, speed_units)
    # Match the existing fully finite calculation bit-for-bit, including its
    # global window width, edge padding, speed threshold and final clipping.
    expected = -np.gradient(np.degrees(np.unwrap(np.radians(headings))), times)
    w = max(1, int(0.2 * log.channels[CH_GPS_HEADING].avg_frequency()))
    padded = np.pad(expected, (w // 2, w - 1 - w // 2), mode="edge")
    expected = np.mean(np.lib.stride_tricks.sliding_window_view(padded, w), axis=1)
    speed_kmh = speed * 1.60934 if speed_units == "mph" else speed
    expected[speed_kmh < 5] = 0
    expected = np.clip(expected, -150, 150)
    derive_yaw_rate_from_gps_heading(log)
    np.testing.assert_array_equal(log.channels[CH_YAW_RATE].values, expected)


def test_recorded_yaw_is_not_overwritten():
    log = _log_with_heading([0, 1], [359, 1])
    log.add_channel(CH_YAW_RATE, "deg/s", float, 2)
    log.channels[CH_YAW_RATE].set_samples([0, 1], [10, 20])
    derive_yaw_rate_from_gps_heading(log)
    np.testing.assert_array_equal(log.channels[CH_YAW_RATE].values, [10, 20])
