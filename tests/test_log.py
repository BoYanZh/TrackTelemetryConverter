"""DataLog metadata extraction, sample-rate selection, and empty-data guards."""

import datetime

import numpy as np
import pytest

from track_telemetry_converter.log import DataLog


@pytest.mark.parametrize(
    ("filename", "lines", "expected"),
    [
        ("session_20240825_123456.csv", [], datetime.datetime(2024, 8, 25, 12, 34, 56)),
        ("20240825_1234.csv", [], datetime.datetime(2024, 8, 25, 12, 34)),
        ("20241325_1234.csv", ["Date,2024-08-25", "Time,12:34:56"], datetime.datetime(2024, 8, 25, 12, 34, 56)),
        ("", ["(invalid) can0 123#00", "Date,2024-08-25"], datetime.datetime(2024, 8, 25)),
        ("", ["(1700000000.5) can0 123#00"], datetime.datetime.fromtimestamp(1700000000.5, tz=datetime.timezone.utc)),
        ("20241325_1234.csv", [], None),
    ],
)
def test_datetime_extraction_prefers_valid_filename_then_headers(filename, lines, expected):
    assert DataLog()._extract_datetime_from_text(lines, filename) == expected


def test_header_metadata_overrides_filename_without_erasing_existing_values():
    log = DataLog()
    log.metadata = {"short_comment": "keep", "custom": "keep too"}
    log._extract_metadata(
        ["Driver,Header Driver", "Session,Practice", "Event,Club Day", "Notes,"],
        "Track_&_Car_&_Filename Driver_&_Qualifying.csv",
    )
    assert log.metadata == {
        "driver": "Header Driver", "vehicle_id": "Car", "venue_name": "Track",
        "event_session": "Practice", "event_name": "Club Day",
        "short_comment": "keep", "custom": "keep too",
    }
    log._extract_metadata(["Comment,Updated"])
    assert log.metadata["short_comment"] == "Updated"


@pytest.mark.parametrize(
    ("filename", "venue"),
    [("thunder-session.csv", "Thunderhill Raceway Park"), ("laguna.csv", "Laguna Seca"), ("sonoma.csv", "Sonoma Raceway")],
)
def test_metadata_infers_venue_from_filename(filename, venue):
    log = DataLog()
    log._extract_metadata(file_path=filename)
    assert log.metadata == {"venue_name": venue}


@pytest.mark.parametrize("frequency", [None, 0, -1, "auto", "10", 10])
def test_resample_frequency_forms_update_channel_metadata(frequency):
    log = DataLog("test")
    log.add_channel("Ground Speed", "km/h", float, 2)
    log.channels["Ground Speed"].set_samples(np.linspace(0, 1, 11), np.linspace(0, 100, 11))
    log.channel_metadata["Ground Speed"] = {"sample_rate": 11, "units": "km/h"}
    assert log.resample(frequency) == 10
    np.testing.assert_allclose(log.channels["Ground Speed"].timestamps, np.arange(10) / 10)
    np.testing.assert_allclose(log.channels["Ground Speed"].values, np.arange(10) * 10)
    assert log.channel_metadata["Ground Speed"] == {"sample_rate": 10, "units": "km/h", "resampled": True}
    assert "Log: test" in str(log)
    assert "Channel: Ground Speed" in str(log)


@pytest.mark.parametrize("frequency", [1, 5, 10, 20, 25, 50, 100])
@pytest.mark.parametrize("count", [2, 3, 19, 101])
def test_native_frequency_is_independent_of_clip_length(frequency, count):
    log = DataLog()
    log.add_channel("Ground Speed", "km/h", float, 2)
    log.channels["Ground Speed"].set_samples(np.arange(count) / frequency, np.ones(count))
    assert log.detect_native_frequency() == min(frequency, 50)


@pytest.mark.parametrize("timestamps", [[], [0], [1, 1], [2, 1], [0, np.nan], [0, np.inf]])
def test_native_frequency_skips_channels_without_usable_intervals(timestamps):
    log = DataLog()
    log.add_channel("Ground Speed", "km/h", float, 2)
    log.channels["Ground Speed"].set_samples(timestamps, np.ones(len(timestamps)))
    log.add_channel("GPS Latitude", "deg", float, 7)
    log.channels["GPS Latitude"].set_samples([0, 0.05], [37, 37])
    assert log.detect_native_frequency() == 20


def test_native_frequency_preserves_device_rate_priority_and_fallback():
    log = DataLog()
    assert log.detect_native_frequency() == 25
    log.add_channel("Unrecognized Sensor", "", float, 2)
    log.channels["Unrecognized Sensor"].set_samples([0, 0.04], [1, 2])
    assert log.detect_native_frequency() == 25
    log.add_channel("Ground Speed", "km/h", float, 2)
    log.channels["Ground Speed"].set_samples([0, 0.1], [1, 2])
    assert log.detect_native_frequency() == 10
    log.add_channel("device_update_rate", "Hz", float, 0)
    log.channels["device_update_rate"].set_samples([0], [100])
    assert log.detect_native_frequency() == 100


def test_native_frequency_caps_fast_input_and_missing_lap_raises():
    log = DataLog()
    log.add_channel("Ground Speed", "km/h", float, 2)
    log.channels["Ground Speed"].set_samples(np.arange(101) / 100, np.ones(101))
    assert log.detect_native_frequency() == 50
    with pytest.raises(KeyError, match="7"):
        log.get_lap(7)


@pytest.mark.parametrize("missing_gps", [True, False])
def test_beacons_require_complete_matching_gps_channels(missing_gps):
    log = DataLog()
    log.traps = [{"lat": 37.0, "lon": -122.0}]
    log.add_channel("GPS Latitude", "deg", float, 7)
    log.channels["GPS Latitude"].set_samples([0, 1], [37, 37])
    if not missing_gps:
        log.add_channel("GPS Longitude", "deg", float, 7)
        log.channels["GPS Longitude"].set_samples([0], [-122])
    assert log.detect_beacons() == []
