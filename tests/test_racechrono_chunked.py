"""Public RaceChrono parser regressions for cell-local numeric conversion."""
import builtins

import numpy as np
import pytest

from track_telemetry_converter.log import DataLog
from track_telemetry_converter.parsers import racechrono_csv_parser as parser


def test_numeric_rows_do_not_call_python_float_for_every_channel(monkeypatch):
    calls = []

    def counted_float(value):
        calls.append(value)
        return builtins.float(value)

    # The parser module's scalar conversion is the fallback seam; clean numeric
    # columns should use bulk conversion, not one Python call per sample.
    monkeypatch.setattr(parser, "float", counted_float, raising=False)
    lines = ["Time (s),rpm,Speed (m/s),Coolant temperature (.F) *canbus\n"]
    lines.extend(f"{i},3000.25,10.0,212.0\n" for i in range(32))
    log = DataLog()
    log.from_racechrono_log(lines)
    assert np.array_equal(log.channels["Engine RPM"].values, [3000.25] * 32)
    assert np.array_equal(log.channels["Ground Speed"].values, [36.0] * 32)
    assert np.array_equal(log.channels["Coolant Temp"].values, [100.0] * 32)
    assert len(calls) <= 32


def test_invalid_cells_are_local_and_precision_uses_the_accepted_text():
    log = DataLog()
    log.from_racechrono_log([
        "Time (s),rpm,Custom,Speed (m/s)\n",
        "0,1.25,7,10\n",
        "1,broken,1.2.345678,20\n",
        '2,"3.0e-2",2.0,30\n',
        '3,\' 4.5 ",6.000000,40\n',  # double-then-single stripping accepts this
        "4,' 4.5 ',8,50\n",  # interior space survives quote stripping
        '5,"",9,60\n',
        "6,   ,10,70\n",
        "7,1_000,11,80\n",
        "8,١.٢,12,90\n",
        "9,12\n",
        '10,"2,3",13,100\n',  # deliberately retains comma-split semantics
        "oops,9.999999999,4.999999999,90\n",
    ])
    rpm = log.channels["Engine RPM"]
    assert np.array_equal(rpm.timestamps, [0, 2, 3, 4, 7, 8, 9, 10])
    assert np.array_equal(rpm.values, [1.25, 0.03, 4.5, 4.5, 1000, 1.2, 12, 2])
    assert rpm.decimals == 4  # "3.0e-2": suffix is "0e-2", not decimal places
    custom = log.channels["Custom"]
    assert np.array_equal(custom.timestamps, [0, 2, 3, 4, 5, 6, 7, 8, 10])
    assert np.array_equal(custom.values, [7, 2, 6, 8, 9, 10, 11, 12, 3])
    assert custom.decimals == 6  # invalid multiple-dot text never counts
    assert np.array_equal(log.channels["Ground Speed"].timestamps, [*range(9), 10])


@pytest.mark.parametrize("target", [None, "2", " 2 ", "ALL", ""])
def test_lap_filter_missing_labels_and_nonfinite_timestamps(target, monkeypatch):
    log = DataLog()
    # Supply a valid filename date so unrelated datetime inference never tries
    # to convert +Inf to a platform datetime.
    # The loader supplies this optional filename context dynamically.
    monkeypatch.setattr(log, "log_file_path", "session_20260214_120000.csv", raising=False)
    lines = [
        "Time (s),rpm,lap_number\n",
        "0,1,1\n", '"20",2,"2"\n', "30,3,2\n", "40,4\n",
        "bad,5,2\n", ",6,2\n", "NaN,7,2\n", "Inf,8,2\n",
        "-Inf,9,2\n", "50,10,\n", "60,11, 2 \n",
    ]
    log.from_racechrono_log(lines, target_lap=target)
    rpm = log.channels["Engine RPM"]
    expected = [2, 3, 4, 7, 8, 9, 11] if target in ("2", " 2 ") else [1, 2, 3, 4, 7, 8, 9, 10, 11]
    assert np.array_equal(rpm.values, expected)
    # Nonfinite timestamps remain samples; only float conversion errors skip.
    assert np.count_nonzero(np.isnan(rpm.timestamps)) == 1
    assert np.count_nonzero(np.isposinf(rpm.timestamps)) == 1
    assert np.count_nonzero(np.isneginf(rpm.timestamps)) == 1
    assert 40 in rpm.timestamps  # a missing lap cell bypasses the target filter


def test_transform_order_signed_zero_and_nonfinite_values():
    log = DataLog()
    log.from_racechrono_log([
        "Time (s),Speed (m/s),Coolant temperature (.F) *canbus,"
        "Yaw rate (deg/s) *canbus,Custom\n",
        "0,-0,-0,-0,-0\n", "1,NaN,NaN,NaN,-NaN\n",
        "2,Inf,Inf,Inf,-Inf\n", "3,-Inf,-Inf,-Inf,Inf\n",
        "4,1.23456789012345,32.00000000000001,1.23456789012345,1.23456789012345\n",
    ])
    speed = log.channels["Ground Speed"].values
    coolant = log.channels["Coolant Temp"].values
    yaw = log.channels["Chassis Yaw Rate"].values
    custom = log.channels["Custom"].values
    assert not np.signbit(speed[0])  # (+ offset) precedes multiplication
    assert np.signbit(yaw[0])
    assert np.signbit(custom[0])  # identity transforms must not add zero
    assert np.signbit(custom[1])
    assert speed[4] == (1.23456789012345 + 0.0) * 3.6
    assert coolant[4] == (32.00000000000001 - 32.0) * (5.0 / 9.0)
    assert yaw[4] == (1.23456789012345 + 0.0) * -1.0
    assert np.array_equal(np.isfinite(custom), [True, False, False, False, True])


def test_numeric_conversion_is_chunk_bounded_and_skips_per_cell_string_methods(monkeypatch):
    monkeypatch.setattr(parser, "_RACECHRONO_CHUNK_ROWS", 4)
    convert = parser._racechrono_numeric_column
    batches = []

    class NumericText(str):
        def strip(self, *args):
            pytest.fail("clean numeric cells must not use Python strip")

        def find(self, *args):
            pytest.fail("clean numeric cells must not use Python find")

    def counted_column(cells, *, track_decimals=True):
        batches.append((len(cells), track_decimals))
        cells = np.asarray([NumericText(s) for s in cells], dtype=object)
        return convert(cells, track_decimals=track_decimals)

    monkeypatch.setattr(parser, "_racechrono_numeric_column", counted_column)
    lines = ["Time (s),rpm,Speed (m/s)\n"]
    lines.extend(f"{i},3000.25, 1.0e-3 \t\n" for i in range(9))
    log = DataLog()
    log.from_racechrono_log(lines)
    assert batches == [(n, decimals) for n in (4, 4, 1) for decimals in (False, True, True)]
    assert np.array_equal(log.channels["Engine RPM"].timestamps, range(9))
    assert log.channels["Engine RPM"].decimals == 2
    assert log.channels["Ground Speed"].decimals == 4


@pytest.mark.parametrize("text,value,decimals", [
    (" 1.2e-3 \t", 0.0012, 4),
    (" 1.25 ", 1.25, 2),
    ("\n1.25\n", 1.25, 2),
    ("5. \t", 5, 0),
    ('"1.25 "', 1.25, 3),
    ("' 1.25 '", 1.25, 3),
    ("1_0.2_5e-3", 0.01025, 6),
])
def test_precision_counts_exact_accepted_suffix(text, value, decimals):
    log = DataLog()
    log.from_racechrono_log(["Time (s),rpm,Other\n", f"0,{text},1\n"])
    channel = log.channels["Engine RPM"]
    assert np.array_equal(channel.values, [value])
    assert channel.decimals == decimals


def test_chunk_boundaries_preserve_winners_channel_order_laps_and_fragment_clock(monkeypatch):
    monkeypatch.setattr(parser, "_RACECHRONO_CHUNK_ROWS", 2)
    lines = [
        "Time (s),Lap #,Speed (m/s) *calc,Speed (m/s),Elapsed time (s),"
        "Session fragment #,Lateral acceleration (G) *calc,RPM (rpm) *canbus,"
        "Lateral acceleration (G) *canbus,Accelerator position (%) *canbus,Empty\n",
    ]
    stamps = [100, 110, 120, 130, 150, 160]
    elapsed = [0.04, 10.04, 20.04, 0.04, 20.04, 30.04]
    for i, (stamp, local_time) in enumerate(zip(stamps, elapsed, strict=True)):
        lines.append(f"{stamp},{1 if i < 3 else 2},99,10,{local_time},"
                     f"{0 if i < 3 else 1},0.1,3000,0.2,80,invalid\n")
    log = DataLog()
    log.from_racechrono_log(lines)
    assert list(log.channels) == [
        "Lap Number", "Ground Speed", "Running Time", "Session fragment #",
        "CG Accel Lateral", "Engine RPM", "Accelerator Pos", "RaceChrono Elapsed Time",
    ]
    assert np.array_equal(log.channels["Ground Speed"].values, [36] * 6)
    assert np.array_equal(log.channels["CG Accel Lateral"].values, [0.2] * 6)
    assert np.array_equal(log.channels["RaceChrono Elapsed Time"].values, elapsed)
    assert np.array_equal(log.channels["Running Time"].values, [stamp - 100 + 0.04 for stamp in stamps])
    assert [(lap["lap_label"], lap["duration"]) for lap in log.laps_info["laps"]] == [("1", 20), ("2", 30)]
    assert log.laps_info["fastest_lap"] == 1
    assert log.laps_info["fastest_time"] == 20
    assert log.metadata["channel_provenance"]["Accelerator Pos"]["power_semantics"] == "accelerator_pedal"
    assert log.metadata["dropped_duplicate_columns"] == [
        {"canonical": "Ground Speed", "kept_raw": "Speed (m/s)", "dropped_raw": "Speed (m/s) *calc"},
        {"canonical": "CG Accel Lateral", "kept_raw": "Lateral acceleration (G) *canbus", "dropped_raw": "Lateral acceleration (G) *calc"},
    ]


@pytest.mark.parametrize("prefix", [
    ["bad,9,2\n", "also bad,8,2\n"],
    ["0,9,1\n", "10,8,1\n"],
    ["\n", ",9,2\n"],
])
def test_fully_rejected_chunks_do_not_lose_later_samples(monkeypatch, prefix):
    monkeypatch.setattr(parser, "_RACECHRONO_CHUNK_ROWS", 2)
    log = DataLog()
    log.from_racechrono_log([
        "Time (s),rpm,lap_number\n", *prefix, "30,3,2\n", "40,4,2\n",
    ], target_lap="2")
    assert np.array_equal(log.channels["Engine RPM"].timestamps, [30, 40])
    assert np.array_equal(log.channels["Engine RPM"].values, [3, 4])
    assert log.laps_info["laps"][0]["duration"] == 10


def test_all_ignored_columns_still_keep_lap_timing(monkeypatch):
    monkeypatch.setattr(parser, "_RACECHRONO_CHUNK_ROWS", 2)
    log = DataLog()
    log.from_racechrono_log([
        "Time (s),x_acc,y_acc\n", "0,1,2\n", "10,1,2\n", "20,1,2\n",
    ])
    assert not log.channels
    assert log.laps_info["laps"][0]["duration"] == 20
