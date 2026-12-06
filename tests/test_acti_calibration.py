"""Recover a known ACTI track profile from a pair of on-disk MoTeC logs."""

import numpy as np
import pytest

from track_telemetry_converter.log import DataLog
from track_telemetry_converter.motec import MotecLog
from track_telemetry_converter.parsers.acti_parser import (
    EARTH_RADIUS_M,
    calibrate_track,
    probe_thunderhill_layout,
    transform_ac_to_gps,
)


def _write_laps(path, channels):
    # No Lap Time: the calibration must find the complete laps by Lap Number.
    # 400 samples at 10 Hz makes each lap longer than its 30-second minimum.
    log = DataLog()
    t = np.arange(800) / 10
    log.add_channel("Lap Number", "", float, 0)
    log.channels["Lap Number"].set_samples(t, np.repeat([1, 2], 400))
    for name, values in channels.items():
        gps = name.startswith("GPS")
        log.add_channel(name, "deg" if gps else "m", float, 7 if gps else 3)
        log.channels[name].set_samples(t, np.tile(values, 2))
    motec = MotecLog()
    motec.initialize()
    motec.add_all_channels(log)
    motec.write(str(path))


@pytest.fixture
def calibration_pair(tmp_path):
    # An asymmetric track makes the rotation identifiable. Independent reference
    # GPS corresponds to a 90-degree counterclockwise rotation of the sim track.
    angle = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    x = 300 * np.cos(angle) + 35 * np.cos(2 * angle)
    y = 200 * np.sin(angle)
    latitude = 39 + np.rad2deg(x / EARTH_RADIUS_M)
    longitude = -122 - np.rad2deg(y / (EARTH_RADIUS_M * np.cos(np.deg2rad(39))))
    reference = tmp_path / "gps.ld"
    sim = tmp_path / "sim.ld"
    _write_laps(reference, {"GPS Latitude": latitude, "GPS Longitude": longitude})
    _write_laps(sim, {"Car Coord X": x, "Car Coord Y": y})
    return reference, sim, x, y, latitude, longitude


def test_calibration_maps_sim_samples_back_to_reference_gps(calibration_pair):
    reference, sim, x, y, latitude, longitude = calibration_pair
    profile = calibrate_track(str(reference), str(sim), "test_loop")
    assert profile["name"] == "Test Loop"
    assert profile["scale"] == pytest.approx(1, abs=0.001)
    assert profile["theta_deg"] == pytest.approx(90, abs=0.1)
    lat, lon, _, _ = transform_ac_to_gps(x, y, profile)
    np.testing.assert_allclose(lat, latitude, atol=1e-5, rtol=0)
    np.testing.assert_allclose(lon, longitude, atol=1e-5, rtol=0)


def test_calibration_refuses_wrong_layout_and_missing_channels(calibration_pair):
    reference, sim, x, y, _, _ = calibration_pair
    with pytest.raises(ValueError, match="missing GPS channels"):
        calibrate_track(str(sim), str(reference), "swapped")
    with pytest.raises(ValueError, match="missing Car Coord channels"):
        calibrate_track(str(reference), str(reference), "not_sim")
    _write_laps(sim, {"Car Coord X": x * 2, "Car Coord Y": y * 2})
    with pytest.raises(ValueError, match="scale.*deviates"):
        calibrate_track(str(reference), str(sim), "wrong_scale")


@pytest.mark.parametrize(("xmin", "expected"), [(435, "thunderhill_east_bypass"), (436, "thunderhill_west")])
def test_layout_probe_uses_minimum_coordinate(tmp_path, xmin, expected):
    sim = tmp_path / "sim.ld"
    _write_laps(sim, {"Car Coord X": np.linspace(1000, xmin, 400)})
    assert probe_thunderhill_layout(str(sim)) == (expected, xmin)


def test_layout_probe_rejects_non_sim_file(calibration_pair):
    reference, *_ = calibration_pair
    with pytest.raises(ValueError, match="no Car Coord X"):
        probe_thunderhill_layout(str(reference))
