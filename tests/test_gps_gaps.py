"""Regressions for synthesized GPS gaps and irregular heading clocks."""

from pathlib import Path

import numpy as np
import pytest
from conftest import EXAMPLES, _read_lines

from track_telemetry_converter._vendor.ldparser import ldData
from track_telemetry_converter.channels import CH_CG_ACCEL_LAT, CH_GPS_HEADING, CH_YAW_RATE
from track_telemetry_converter.conversion import ConversionOptions, ConversionRequest, convert
from track_telemetry_converter.derived import (
    course_heading_from_gps,
    derive_yaw_rate_from_gps_heading,
    ensure_gps_heading,
)
from track_telemetry_converter.log import DataLog


def test_synthetic_heading_and_yaw_preserve_resampled_position_gap():
    times = [0, 0.5, 1, 4, 4.5, 5]
    log = DataLog()
    for name, units, values in [
        ("GPS Latitude", "deg", [39, 39.001, 39.002, 39.01, 39.01, 39.01]),
        ("GPS Longitude", "deg", [-122, -122, -122, -122, -121.999, -121.998]),
        ("Ground Speed", "km/h", [90] * 6),
    ]:
        log.add_channel(name, units, float, 7)
        log.channels[name].set_samples(times, values)
    log.resample(10, mask_interp_gaps=True)
    assert ensure_gps_heading(log)
    derive_yaw_rate_from_gps_heading(log)
    heading = log.channels[CH_GPS_HEADING]
    yaw = log.channels[CH_YAW_RATE]
    gap = (heading.timestamps > 1) & (heading.timestamps < 4)
    assert np.all(np.isnan(heading.values[gap]))
    assert np.all(np.isnan(yaw.values[gap]))
    np.testing.assert_allclose(heading.values[heading.timestamps <= 1], 0, atol=0.01)
    np.testing.assert_allclose(heading.values[heading.timestamps >= 4], 90, atol=0.01)
    np.testing.assert_allclose(yaw.values[~gap], 0, atol=0.01)


def test_trackaddict_metric_ld_has_finite_yaw_at_duplicate_timestamp(tmp_path):
    output = tmp_path / "metric.ld"
    result = convert(ConversionRequest(
        source=str(Path(EXAMPLES) / "trackaddict_metric_sample.csv"),
        log_type="TRACKADDICT",
        options=ConversionOptions(output=str(output)),
    ))
    assert result.status == "success", result.error
    channels = {channel.name: channel for channel in ldData.fromfile(str(output)).channs}
    assert np.all(np.isfinite(channels[CH_GPS_HEADING].data))
    assert np.all(np.isfinite(channels[CH_YAW_RATE].data))


def test_synthetic_gap_survives_ld_export(tmp_path):
    source = tmp_path / "positions.csv"
    source.write_text(
        '"Time","Latitude","Longitude","Speed (Km/h)"\n'
        "0,39,-122,90\n"
        "0.5,39.001,-122,90\n"
        "1,39.002,-122,90\n"
        "4,39.01,-122,90\n"
        "4.5,39.01,-121.999,90\n"
        "5,39.01,-121.998,90\n",
        encoding="utf-8",
    )
    output = tmp_path / "positions.ld"
    result = convert(ConversionRequest(
        source=str(source),
        log_type="TRACKADDICT",
        options=ConversionOptions(output=str(output), frequency="10", mask_interp_gaps=True),
    ))
    assert result.status == "success", result.error
    channels = {channel.name: channel for channel in ldData.fromfile(str(output)).channs}
    heading = channels[CH_GPS_HEADING]
    yaw = channels[CH_YAW_RATE]
    assert heading.freq == yaw.freq == 10
    times = np.arange(heading.data_len) / heading.freq
    gap = (times > 1) & (times < 4)
    assert np.any(gap)
    assert np.all(np.isnan(heading.data[gap]))
    assert np.all(np.isnan(yaw.data[gap]))
    np.testing.assert_allclose(yaw.data[~gap], 0, atol=0.01)


@pytest.mark.parametrize(
    "lat, lon, expected",
    [
        ([], [], []),
        ([39], [-122], [np.nan]),
        ([np.nan], [-122], [np.nan]),
        ([39, np.nan, np.inf], [np.nan, -122, -122], [np.nan] * 3),
        ([39, 39, 39], [-122] * 3, [0] * 3),
        ([39, np.nan, 40], [-122] * 3, [np.nan] * 3),
    ],
)
def test_course_heading_empty_stationary_and_unavailable_runs(lat, lon, expected):
    np.testing.assert_allclose(course_heading_from_gps(lat, lon), expected)


@pytest.mark.parametrize("missing", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("axis", ["lat", "lon"])
def test_course_standstill_hold_is_local_to_finite_position_segments(missing, axis):
    # First block travels north then stops; the second starts stopped then
    # travels east. A third, wholly stationary block keeps the legacy zero.
    lat = np.array([39, 39.001, 39.002, 39.002, 39.002, 39, 40, 40, 40, 40, 40, 41, 41])
    lon = np.array([-122] * 6 + [-121, -121, -121, -120.999, -120.998, -120, -120])
    (lat if axis == "lat" else lon)[[5, 10]] = missing
    expected = [0] * 5 + [np.nan] + [90] * 4 + [np.nan, 0, 0]
    np.testing.assert_allclose(course_heading_from_gps(lat, lon), expected)


@pytest.mark.parametrize("turn_sign", [-1, 1])
def test_duplicate_heading_times_use_last_observation_without_changing_recording(turn_sign):
    times = np.array([0, 0, 1, 2, 2], dtype=float)
    headings = np.array([100, 350, 0, 15, 10], dtype=float) * turn_sign % 360
    log = DataLog()
    log.add_channel(CH_GPS_HEADING, "deg", float, 3)
    log.channels[CH_GPS_HEADING].set_samples(times, headings)
    derive_yaw_rate_from_gps_heading(log)
    np.testing.assert_array_equal(log.channels[CH_GPS_HEADING].timestamps, times)
    np.testing.assert_array_equal(log.channels[CH_GPS_HEADING].values, headings)
    np.testing.assert_array_equal(log.channels[CH_YAW_RATE].timestamps, times)
    np.testing.assert_allclose(log.channels[CH_YAW_RATE].values, -10 * turn_sign, atol=1e-10)


@pytest.mark.parametrize(
    "times, headings, expected",
    [
        ([0], [42], [np.nan]),
        ([0, 0, 0], [10, 20, 30], [np.nan] * 3),
        ([np.nan, np.inf, -np.inf], [0, 10, 20], [np.nan] * 3),
        ([0, 1, 0, 1], [0, 10, 160, 140], [-10, -10, 20, 20]),
        ([0, 1, 1, 1, 2, 3], [0, 10, np.nan, 170, 160, 150], [-10, -10, np.nan, 10, 10, 10]),
        ([0, 1, 1, 2], [0, 10, np.nan, 170], [-10, -10, np.nan, np.nan]),
        ([0, 1, np.nan, 3, 4], [0, 10, 90, 170, 160], [-10, -10, np.nan, 10, 10]),
        ([0, 1, np.inf, 3, 4], [0, 10, 90, 170, 160], [-10, -10, np.nan, 10, 10]),
        ([-np.inf, 0, 1, np.nan], [90, 0, 10, 90], [np.nan, -10, -10, np.nan]),
    ],
)
def test_yaw_irregular_clock_preserves_unavailable_segments(times, headings, expected):
    log = DataLog()
    log.add_channel(CH_GPS_HEADING, "deg", float, 3)
    log.channels[CH_GPS_HEADING].set_samples(times, headings)
    derive_yaw_rate_from_gps_heading(log)
    np.testing.assert_array_equal(log.channels[CH_YAW_RATE].timestamps, times)
    np.testing.assert_allclose(log.channels[CH_YAW_RATE].values, expected, atol=1e-10)


def test_empty_heading_clock_does_not_create_yaw():
    log = DataLog()
    log.add_channel(CH_GPS_HEADING, "deg", float, 3)
    derive_yaw_rate_from_gps_heading(log)
    assert CH_YAW_RATE not in log.channels


def _trackaddict_heading_gap_lines():
    return [
        '"Time","Heading","Speed (Km/h)","Latitude","Longitude"\n',
        "0,0,90,39,-122\n", "0.5,0,90,39.001,-122\n", "1,0,90,39.002,-122\n",
        "4,90,90,39.01,-122\n", "4.5,90,90,39.01,-121.999\n", "5,90,90,39.01,-121.998\n",
    ]


def test_eager_trackaddict_yaw_is_recomputed_after_gap_masking():
    log = DataLog()
    log.from_trackaddict_log(_trackaddict_heading_gap_lines())
    assert log.metadata["yaw_rate_source"] == "gps_heading_derivative"
    log.resample(10, mask_interp_gaps=True)
    log.calculate_math_channels()
    times = log.channels[CH_GPS_HEADING].timestamps
    gap = (times > 1) & (times < 4)
    for name in [CH_YAW_RATE, CH_CG_ACCEL_LAT]:
        assert np.all(np.isnan(log.channels[name].values[gap]))
        np.testing.assert_allclose(log.channels[name].values[~gap], 0, atol=1e-10)


def test_recorded_trackaddict_heading_gap_survives_ld_export(tmp_path):
    source = tmp_path / "recorded_heading.csv"
    source.write_text("".join(_trackaddict_heading_gap_lines()), encoding="utf-8")
    output = tmp_path / "recorded_heading.ld"
    result = convert(ConversionRequest(
        source=str(source),
        log_type="TRACKADDICT",
        options=ConversionOptions(output=str(output), frequency="10", mask_interp_gaps=True),
    ))
    assert result.status == "success", result.error
    channels = {channel.name: channel for channel in ldData.fromfile(str(output)).channs}
    heading = channels[CH_GPS_HEADING]
    times = np.arange(heading.data_len) / heading.freq
    gap = (times > 1) & (times < 4)
    for name in [CH_YAW_RATE, CH_CG_ACCEL_LAT]:
        assert np.all(np.isnan(channels[name].data[gap]))
        np.testing.assert_allclose(channels[name].data[~gap], 0, atol=1e-10)


def test_gap_masking_does_not_replace_recorded_yaw():
    log = DataLog()
    times = [0, 0.5, 1, 4, 4.5, 5]
    for name, units, values in [
        (CH_GPS_HEADING, "deg", [0, 0, 0, 90, 90, 90]),
        (CH_YAW_RATE, "deg/s", [12] * 6),
        ("Ground Speed", "km/h", [90] * 6),
    ]:
        log.add_channel(name, units, float, 3)
        log.channels[name].set_samples(times, values)
    log.resample(10, mask_interp_gaps=True)
    log.calculate_math_channels()
    yaw = log.channels[CH_YAW_RATE]
    gap = (yaw.timestamps > 1) & (yaw.timestamps < 4)
    assert np.all(np.isnan(yaw.values[gap]))
    np.testing.assert_allclose(yaw.values[~gap], 12)
    assert "yaw_rate_source" not in log.metadata


def test_trackaddict_metric_parser_preserves_duplicate_recorded_rows():
    lines = _read_lines("trackaddict_metric_sample.csv")
    header_idx = next(i for i, line in enumerate(lines) if line.startswith('"Time"'))
    headers = [value.strip().strip('"') for value in lines[header_idx].split(",")]
    heading_index = headers.index("Heading")
    rows = [line.split(",") for line in lines[header_idx + 1:] if line.strip() and not line.startswith("#")]
    times = np.array([float(row[0]) for row in rows])
    headings = np.array([float(row[heading_index]) for row in rows])
    assert np.count_nonzero(times == 149.292) == 2
    log = DataLog()
    log.from_trackaddict_log(lines)
    np.testing.assert_array_equal(log.channels[CH_GPS_HEADING].timestamps, times)
    np.testing.assert_array_equal(log.channels[CH_GPS_HEADING].values, headings)
    np.testing.assert_array_equal(log.channels[CH_YAW_RATE].timestamps, times)
    assert np.all(np.isfinite(log.channels[CH_YAW_RATE].values))
