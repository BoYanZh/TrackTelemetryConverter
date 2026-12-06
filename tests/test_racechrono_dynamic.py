"""RaceChrono Format 2 display headers found during real-data acceptance."""
import numpy as np
import pytest

from track_telemetry_converter.log import DataLog


def test_inline_units_and_source_labels_preserve_gps_and_can_semantics():
    headers = [
        "Lap #", "Latitude (deg)", "Longitude (deg)", "Speed (m/s)",
        "Elapsed time (s)", "Distance (m)", "Bearing (deg)",
        "Accelerator position (%) *canbus", "Throttle position (%) *canbus",
        "Brake position (%) *canbus", "Brake pressure (kPa) *canbus",
        "RPM (rpm) *canbus", "Coolant temperature (.C) *canbus",
        "Air temperature (.C) *canbus", "Speed (m/s) *canbus",
    ]
    lines = ["This file is created using RaceChrono Pro v9.1.3\n", "Format,2\n",
             "Time (s)," + ",".join(headers) + "\n"]
    for i in range(3):
        lines.append(f"{1700000000 + i},{3 if i < 2 else 4},36.5,-121.7,10,"
                     f"{40 + i},{100 + i},215,80,20,5,123,3000,90,16,11\n")
    log = DataLog()
    log.from_racechrono_log(lines, target_lap="3")
    expected = {
        "GPS Latitude": 36.5, "GPS Longitude": -121.7,
        "Ground Speed": 36.0, "GPS Heading": 215.0,
        "Accelerator Pos": 80.0, "Throttle Pos": 20.0,
        "Brake Pos": 5.0, "Brake Press": 123.0, "Engine RPM": 3000.0,
        "Coolant Temp": 90.0, "Ambient Temp": 16.0, "Vehicle Speed": 39.6,
    }
    for name, value in expected.items():
        assert np.allclose(log.channels[name].values, [value, value]), name
    assert np.array_equal(log.channels["Running Time"].values, [40, 41])
    assert np.array_equal(log.channels["Corr Dist"].values, [100, 101])
    assert np.array_equal(log.channels["GPS Latitude"].timestamps, [1700000000, 1700000001])
    assert log.metadata["channel_provenance"]["Accelerator Pos"]["power_semantics"] == "accelerator_pedal"


@pytest.mark.parametrize("reverse", [False, True])
def test_dynamic_sources_do_not_replace_gps_speed_or_measured_acceleration(reverse):
    values = {
        "Speed (m/s) *calc": 99, "Speed (m/s)": 10, "Speed (m/s) *canbus": 11,
        "Lateral acceleration (G) *calc": 0.1, "Lateral acceleration (G) *canbus": 0.2,
        "Combined acceleration (G) *calc": 0.3, "Combined acceleration (G) *canbus": 0.4,
    }
    columns = list(values)[::(-1 if reverse else 1)]
    lines = ["Time (s)," + ",".join(columns) + "\n"]
    lines.extend(f"{i}," + ",".join(str(values[c]) for c in columns) + "\n" for i in range(2))
    log = DataLog()
    log.from_racechrono_log(lines)
    for name, value in {"Ground Speed": 36, "Vehicle Speed": 39.6,
                        "CG Accel Lateral": 0.2, "G Force Combined": 0.4}.items():
        assert np.allclose(log.channels[name].values, [value, value])


def test_dynamic_inline_units_convert_like_unit_rows():
    log = DataLog()
    log.from_racechrono_log([
        "Time (s),Speed (mph),Brake pressure (psi) *canbus,"
        "Coolant temperature (.F) *canbus,Yaw rate (deg/s) *canbus\n",
        "0,60,100,212,5\n", "1,60,100,212,5\n",
    ])
    for name, value in {"Ground Speed": 96.5604, "Brake Press": 689.476,
                        "Coolant Temp": 100, "Chassis Yaw Rate": -5}.items():
        assert np.allclose(log.channels[name].values, [value, value])
    assert log.metadata["yaw_axis_sign_verified"] is False


@pytest.mark.parametrize("header,name,unit,value", [
    ("Gearbox temperature (.F) *canbus", "Gearbox temperature (.F) *canbus", ".f", 212),
    ("Custom speed (mph)", "Custom speed", "mph", 60),
    ("Custom pressure (bar)", "Custom pressure", "bar", 2),
    ("Vehicle Speed (m/s)", "Vehicle Speed", "m/s", 10),
    ("Ground Speed (m/s)", "Ground Speed", "m/s", 10),
    ("Wheel Speed FL (m/s)", "Wheel Speed FL", "m/s", 10),
])
def test_unmapped_inline_channels_keep_original_values_and_units(header, name, unit, value):
    log = DataLog()
    log.from_racechrono_log([f"Time (s),{header},rpm\n",
                            f"0,{value},3000\n", f"1,{value},3000\n"])
    assert np.array_equal(log.channels[name].values, [value, value])
    assert log.channels[name].units == unit


@pytest.mark.parametrize("unit,factor", [("km", 1000), ("mi", 1609.344), ("ft", 0.3048)])
def test_inline_distance_units_convert_to_metres(unit, factor):
    log = DataLog()
    log.from_racechrono_log([f"Time (s),Distance ({unit}),Speed (m/s)\n",
                            "0,1,10\n", "1,2,10\n"])
    assert np.allclose(log.channels["Corr Dist"].values, [factor, 2 * factor])
    assert log.channels["Corr Dist"].units == "m"


def test_air_and_intake_temperature_are_distinct_pids():
    log = DataLog()
    log.from_racechrono_log([
        "Time (s),Air temperature (.C) *canbus,Intake temperature (.C) *canbus\n",
        "0,16,32\n", "1,17,33\n",
    ])
    assert np.array_equal(log.channels["Ambient Temp"].values, [16, 17])
    assert np.array_equal(log.channels["Intake Temp"].values, [32, 33])


def test_fragment_elapsed_resets_do_not_reset_exported_running_time():
    log = DataLog()
    log.from_racechrono_log([
        "Time (s),Session fragment #,Elapsed time (s),Speed (m/s)\n",
        "1700000000,0,0.04,10\n", "1700000001,0,1.04,10\n",
        "1700000010,1,0.04,10\n", "1700000011,1,1.04,10\n",
    ])
    assert np.allclose(log.channels["Running Time"].values, [0.04, 1.04, 10.04, 11.04])
    assert np.allclose(log.channels["RaceChrono Elapsed Time"].values, [0.04, 1.04, 0.04, 1.04])
    log.resample(2)
    times = log.channels["Running Time"].values
    assert np.allclose(times - times[0], np.arange(len(times)) / 2)
