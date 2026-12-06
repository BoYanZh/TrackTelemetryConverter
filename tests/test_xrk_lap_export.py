"""Selected XRK lap metadata and its actual MoTeC export clock."""

import copy
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
from conftest import EXAMPLES, _import_or_skip

from track_telemetry_converter._vendor.ldparser import ldData
from track_telemetry_converter.conversion import ConversionOptions, ConversionRequest, convert
from track_telemetry_converter.lap_view import ChannelView
from track_telemetry_converter.log import DataLog
from track_telemetry_converter.motec import MotecLog
from track_telemetry_converter.output import atomic_write_motec_pair
from track_telemetry_converter.parsers.xrk_parser import _filter_xrk_lap


def test_selected_xrk_lap_ldx_markers_fit_exported_telemetry(tmp_path):
    _import_or_skip("libxrk")
    output = tmp_path / "lap1.ld"
    result = convert(ConversionRequest(
        source=str(Path(EXAMPLES) / "aim_sample.xrk"),
        log_type="XRK",
        options=ConversionOptions(output=str(output), lap="1", frequency="25"),
    ))
    assert result.status == "success", result.error
    channels = ldData.fromfile(str(output)).channs
    duration = max(channel.data_len / channel.freq for channel in channels)
    root = ET.parse(output.with_suffix(".ldx")).getroot()
    markers = [float(marker.attrib["Time"]) / 1e6 for marker in root.findall(".//Marker")]
    details = {node.get("Id"): node.get("Value") for node in root.findall(".//Details/*")}
    assert 52 < duration < 54
    assert all(0 <= time <= duration for time in markers), (duration, markers)
    assert details["Total Laps"] == "1", details


def test_selected_xrk_parser_metadata_matches_native_lap_window():
    _import_or_skip("libxrk")
    log = DataLog()
    log.from_xrk_log(Path(EXAMPLES) / "aim_sample.xrk", target_lap="1", raw_channels="all")
    assert log.laps_info["total_laps"] == 1
    assert len(log.laps_info["laps"]) == 1
    lap = log.laps_info["laps"][0]
    assert lap["lap_num"] == 1
    assert log.laps_info["fastest_lap"] == 1
    assert log.laps_info["fastest_time"] == lap["duration"]
    assert log.laps_info["session_duration"] == lap["duration"]
    assert all(lap["start_time"] <= time <= lap["end_time"] for time, _ in log.laps_info["beacons"])
    assert lap["start_time"] > 80  # Keep the native session clock, not export zero.
    assert log.start() >= lap["start_time"]
    assert log.end() <= lap["end_time"]
    view = log.get_lap(1)
    for name, channel in log.channels.items():
        np.testing.assert_array_equal(view.channels[name].timestamps, channel.timestamps)
    for name, channel in log.raw_channels.items():
        selected = view.raw_channels[name]
        np.testing.assert_array_equal(selected.timestamps, channel.timestamps)
        np.testing.assert_array_equal(selected.source_timestamps, channel.source_timestamps)
        np.testing.assert_allclose(
            selected.timestamps,
            (selected.source_timestamps - selected.provenance["time_origin_ms"]) / 1000,
        )


@pytest.mark.parametrize("target", [None, "all", "99", "invalid"])
def test_xrk_missing_or_unselected_lap_preserves_session_metadata(target):
    info = {"laps": [{"lap_num": 1, "start_time": 10, "end_time": 20}], "total_laps": 1}
    log = DataLog()
    log.add_channel("Ground Speed", "km/h", float, 2)
    log.channels["Ground Speed"].set_samples([0, 10, 20, 30], [60] * 4)
    result = _filter_xrk_lap(log, info, target)
    assert result is info
    np.testing.assert_array_equal(log.channels["Ground Speed"].timestamps, [0, 10, 20, 30])


def test_xrk_selected_lap_filters_metadata_without_rebasing_native_samples():
    info = {
        "laps": [
            {"lap_num": 1, "start_time": 10, "end_time": 20, "duration": 10, "type": "Timed"},
            {"lap_num": 2, "start_time": 20, "end_time": 40, "duration": 20, "type": "Timed"},
        ],
        "total_laps": 2,
        "fastest_time": 10,
        "beacons": [(10, "Start/Finish"), (20, "Start/Finish"), (40, "Start/Finish")],
    }
    times = np.array([0, 10, 20, 30, 40, 50], dtype=float)
    log = DataLog()
    log.add_channel("Ground Speed", "km/h", float, 2)
    log.channels["Ground Speed"].set_samples(times, [60] * 6)
    log.raw_channels["speed"] = ChannelView(
        "speed", "km/h", times, np.full(6, 60), None, {}, source_timestamps=times * 1000,
    )
    result = _filter_xrk_lap(log, info, "2")
    assert result["laps"] == [info["laps"][1]]
    assert result["total_laps"] == 1
    assert result["fastest_lap"] == 2
    assert result["fastest_time"] == result["session_duration"] == 20
    assert result["beacons"] == [(20, "Start/Finish"), (40, "Start/Finish")]
    assert info["total_laps"] == 2
    assert len(info["laps"]) == 2
    np.testing.assert_array_equal(log.channels["Ground Speed"].timestamps, [20, 30, 40])
    np.testing.assert_array_equal(log.raw_channels["speed"].timestamps, [20, 30, 40])
    np.testing.assert_array_equal(log.raw_channels["speed"].source_timestamps, [20000, 30000, 40000])


@pytest.mark.parametrize("offset", [0, 100, -100, 1_700_000_000])
@pytest.mark.parametrize("source", ["recorded", "detected", "empty", "lap_records"])
def test_actual_pair_normalizes_markers_without_mutating_native_clocks(tmp_path, monkeypatch, offset, source):
    """All parsers share this boundary; explicit absence must beat fallback timing."""
    log = DataLog()
    times = offset + np.array([0, 1, 2], dtype=float)
    log.add_channel("Ground Speed", "km/h", float, 2)
    log.channels["Ground Speed"].set_samples(times, [60] * 3)
    native_markers = [(offset + value, "Start/Finish") for value in [-1, 0, 1, 2, 3]]
    lap = {
        "lap_num": 7, "start_time": offset - 1, "end_time": offset + 3,
        "duration": 4, "type": "Timed",
    }
    if source == "recorded":
        log.laps_info = {"laps": [lap], "beacons": native_markers}
    elif source == "empty":
        log.laps_info = {"laps": [lap], "beacons": []}
    elif source == "lap_records":
        log.laps_info = {"laps": [lap]}
    else:
        log.laps_info = {}
    log.laps_info.update({
        "sector_beacons": [(offset - 1, "Outside"), (offset, "S1")],
        "splits": [(offset + .5, "S2")],
        "sectors": [(offset + 2, "S3"), (offset + 3, "Outside")],
    })
    detected = native_markers + [(offset + 1.5, "T1")]
    monkeypatch.setattr(log, "detect_beacons", lambda: detected)
    original = copy.deepcopy(log.laps_info)
    motec = MotecLog()
    motec.initialize()
    motec.add_all_channels(log)
    output = tmp_path / "native.ld"
    atomic_write_motec_pair(motec, log, str(output), str(output.with_suffix(".ldx")))
    root = ET.parse(output.with_suffix(".ldx")).getroot()
    markers = {
        group.get("Name"): [float(item.attrib["Time"]) / 1e6 for item in group.findall("Marker")]
        for group in root.findall(".//MarkerGroup")
    }
    assert markers["Beacons"] == ([1] if source in ("recorded", "detected") else [])
    assert markers["Sections"] == [0, .5, 1.5, 2]
    assert log.laps_info == original
    np.testing.assert_array_equal(log.channels["Ground Speed"].timestamps, times)
    np.testing.assert_allclose(ldData.fromfile(str(output)).channs[0].data, [60] * 3)


@pytest.mark.parametrize("offset", [0, 100, -100])
def test_selected_lap_with_exact_sample_boundaries_has_no_phantom_laps(tmp_path, offset):
    log = DataLog()
    log.add_channel("Ground Speed", "km/h", float, 2)
    log.channels["Ground Speed"].set_samples(offset + np.arange(21), [60] * 21)
    log.laps_info = _filter_xrk_lap(log, {
        "laps": [{
            "lap_num": 2, "start_time": offset + 10, "end_time": offset + 20,
            "duration": 10, "type": "Timed",
        }],
        "beacons": [(offset + 10, "Start/Finish"), (offset + 20, "Start/Finish")],
    }, "2")
    motec = MotecLog()
    motec.initialize()
    motec.add_all_channels(log)
    output = tmp_path / "boundary.ld"
    atomic_write_motec_pair(motec, log, str(output), str(output.with_suffix(".ldx")))
    root = ET.parse(output.with_suffix(".ldx")).getroot()
    assert root.findall(".//Marker") == []
    details = {node.get("Id"): node.get("Value") for node in root.findall(".//Details/*")}
    assert details["Total Laps"] == "1"
    assert details["Fastest Lap"] == "2"
    assert details["Fastest Time"] == "0:10.000"


@pytest.mark.parametrize("offset", [0, 100, -100, 1_700_000_000])
def test_trackaddict_detected_beacon_uses_actual_ld_clock(tmp_path, offset):
    source = tmp_path / "native.csv"
    source.write_text(
        "# End Point: 37, -122 @ 0\n"
        '"Time","Heading","Speed (Km/h)","Latitude","Longitude"\n'
        f"{offset},0,60,36.999,-122\n"
        f"{offset + 20},0,60,37,-122\n"
        f"{offset + 40},0,60,37.001,-122\n",
        encoding="utf-8",
    )
    output = tmp_path / "native.ld"
    result = convert(ConversionRequest(
        source=str(source), log_type="TrackAddict",
        options=ConversionOptions(output=str(output), frequency="10"),
    ))
    assert result.status == "success", result.error
    channels = ldData.fromfile(str(output)).channs
    assert all(channel.data_len / channel.freq == 40 for channel in channels)
    root = ET.parse(output.with_suffix(".ldx")).getroot()
    times = [float(marker.attrib["Time"]) / 1e6 for marker in root.findall(".//Marker")]
    assert times == pytest.approx([20], abs=1e-5)
