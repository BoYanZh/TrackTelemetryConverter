"""Sample intervals must agree with the clock stored in MoTeC exports."""

import csv
from pathlib import Path

import numpy as np
import pytest
from conftest import EXAMPLES, _run_cli_in_process

from track_telemetry_converter._vendor.ldparser import ldData
from track_telemetry_converter.conversion import ConversionOptions, ConversionRequest, convert
from track_telemetry_converter.log import DataLog
from track_telemetry_converter.models import Channel
from track_telemetry_converter.motec import MotecLog


@pytest.mark.parametrize("start", [7.0, 1_700_000_000.0])
@pytest.mark.parametrize("frequency", [1, 5, 10, 20, 25, 50, 100])
@pytest.mark.parametrize("count", [2, 3, 19, 101])
def test_regular_channel_ld_header_preserves_actual_clock(tmp_path, frequency, count, start):
    source = Channel("Sensor", "", float, 2)
    source.set_samples(start + np.arange(count) / frequency, np.arange(count))
    log = MotecLog()
    log.initialize()
    log.add_channel(source)
    output = tmp_path / "regular.ld"
    log.write(str(output))

    exported = ldData.fromfile(str(output)).channs[0]
    assert exported.freq == frequency
    assert exported.data_len == count
    np.testing.assert_array_equal(exported.data, source.values)
    np.testing.assert_allclose(
        np.arange(count) / exported.freq, source.timestamps - source.start(),
        rtol=0, atol=max(1e-10, np.spacing(start)),
    )


def _write_trackaddict(path, times):
    path.write_text(
        "# RaceRender Data: TrackAddict\nTime,Latitude,Longitude,Speed (MPH)\n"
        + "".join(f"{time},37.0,-122.0,30\n" for time in times),
        encoding="utf-8",
    )


def _assert_export_clock(output, expected_frequency):
    with output.with_suffix(".csv").open(newline="", encoding="utf-8") as stream:
        times = np.array([float(row["Time (s)"]) for row in csv.DictReader(stream)])
    exported = ldData.fromfile(str(output))
    assert exported.channs
    for channel in exported.channs:
        assert channel.freq == expected_frequency, channel.name
        assert channel.data_len == len(times), channel.name
        np.testing.assert_allclose(
            np.arange(len(times)) / channel.freq, times - times[0], rtol=0, atol=1e-6,
        )
    return times


@pytest.mark.parametrize("frequency", ["2.5", "0.5", "0", "-1", "nan", "inf", "65536", "bad"])
def test_public_conversion_rejects_unsupported_frequency_before_output(tmp_path, frequency):
    source = tmp_path / "source.csv"
    _write_trackaddict(source, np.arange(11) * 0.4)
    output = tmp_path / "rejected.ld"
    result = convert(ConversionRequest(
        str(source), "TRACKADDICT",
        ConversionOptions(output=str(output), frequency=frequency, csv=True),
    ))
    assert result.status == "failed"
    assert result.error is not None and "frequency" in result.error["message"].lower()
    assert not output.exists()
    assert not output.with_suffix(".ldx").exists()
    assert not output.with_suffix(".csv").exists()


@pytest.mark.parametrize("frequency", ["2.5", "0.5", "nan", "inf", "0", "65536"])
def test_cli_rejects_unsupported_frequency_before_output(tmp_path, frequency):
    output = tmp_path / "rejected.ld"
    result = _run_cli_in_process([
        str(Path(EXAMPLES) / "trackaddict_sample.csv"), "TRACKADDICT",
        "--frequency", frequency, "--output", str(output),
    ])
    assert result.returncode == 1
    assert "whole number from 1 to 65535" in result.stdout
    assert not output.exists()


@pytest.mark.parametrize("same_stem", [False, True])
def test_invalid_frequency_with_force_preserves_existing_files(tmp_path, same_stem):
    source = tmp_path / "source.csv"
    _write_trackaddict(source, [0, 1, 2])
    output = source.with_suffix(".ld") if same_stem else tmp_path / "existing.ld"
    output.write_bytes(b"existing LD")
    output.with_suffix(".ldx").write_bytes(b"existing LDX")
    if not same_stem:
        output.with_suffix(".csv").write_bytes(b"existing CSV")
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    result = convert(ConversionRequest(
        str(source), "TRACKADDICT",
        ConversionOptions(output=str(output), frequency="2.5", force=True, csv=True),
    ))
    assert result.status == "failed"
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


@pytest.mark.parametrize("frequency", ["1", "25.0", "65535"])
def test_public_explicit_integer_frequency_storage_bounds(tmp_path, frequency):
    source = tmp_path / "source.csv"
    _write_trackaddict(source, [0, 0.0001])
    output = tmp_path / "bounds.ld"
    result = convert(ConversionRequest(
        str(source), "TRACKADDICT",
        ConversionOptions(output=str(output), frequency=frequency),
    ))
    assert result.status == "success", result.error
    assert all(ch.freq == int(float(frequency)) for ch in ldData.fromfile(str(output)).channs)


@pytest.mark.parametrize("detected, expected", [(0.5, 1), (70000, 65535)])
def test_auto_frequency_is_clamped_to_ld_storage_bounds(tmp_path, monkeypatch, detected, expected):
    source = tmp_path / "source.csv"
    _write_trackaddict(source, [0, 0.0001])
    monkeypatch.setattr(DataLog, "detect_native_frequency", lambda self: detected)
    output = tmp_path / "auto.ld"
    result = convert(ConversionRequest(
        str(source), "TRACKADDICT", ConversionOptions(output=str(output)),
    ))
    assert result.status == "success", result.error
    exported = ldData.fromfile(str(output))
    assert all(ch.freq == expected for ch in exported.channs)
    assert all(ch.data_len == max(1, int(0.0001 * expected)) for ch in exported.channs)


def test_zero_duration_clock_is_rejected_without_output(tmp_path):
    source = tmp_path / "source.csv"
    _write_trackaddict(source, [0, 0])
    output = tmp_path / "zero.ld"
    result = convert(ConversionRequest(
        str(source), "TRACKADDICT", ConversionOptions(output=str(output)),
    ))
    assert result.status == "failed"
    assert result.error is not None and "positive-duration" in result.error["message"]
    assert not output.exists()


@pytest.mark.parametrize("times", [[0], [0, 2], [0, 0.4], [0, 1 / 7.9], [0, 1 / 65536]])
def test_low_level_export_rejects_unrepresentable_inferred_frequency(times):
    source = Channel("Sensor", "", float, 2)
    source.set_samples(times, np.ones(len(times)))
    with pytest.raises(ValueError, match="frequency"):
        MotecLog().add_channel(source)


@pytest.mark.parametrize("existing", [False, True])
def test_singleton_dlap_rejection_preserves_source_and_all_outputs(tmp_path, existing):
    source = tmp_path / "source.csv"
    _write_trackaddict(source, [0, 0.05])
    output = tmp_path / "short.ld"
    if existing:
        for extension in (".ld", ".ldx", ".csv", ".dlap"):
            output.with_suffix(extension).write_bytes(b"existing output")
    before = {path: path.read_bytes() for path in tmp_path.iterdir()}
    result = convert(ConversionRequest(
        str(source), "TRACKADDICT",
        ConversionOptions(output=str(output), dlap=True, csv=True, force=existing),
    ))
    assert result.status == "failed"
    assert result.error is not None and "at least two resampled GPS samples" in result.error["message"]
    assert {path: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_singleton_export_cadence_applies_to_derived_channels(tmp_path, monkeypatch):
    original = DataLog.calculate_math_channels

    def derive_singleton(log, **kwargs):
        original(log, **kwargs)
        log.add_channel("Derived", "", float, 0)
        log.channels["Derived"].set_samples(log.channels["Ground Speed"].timestamps, [42])

    monkeypatch.setattr(DataLog, "calculate_math_channels", derive_singleton)
    source = tmp_path / "source.csv"
    _write_trackaddict(source, [0, 0.05])
    output = tmp_path / "derived.ld"
    result = convert(ConversionRequest(
        str(source), "TRACKADDICT", ConversionOptions(output=str(output), csv=True),
    ))
    assert result.status == "success", result.error
    assert len(_assert_export_clock(output, 20)) == 1
    assert "Derived" in {ch.name for ch in ldData.fromfile(str(output)).channs}


def test_public_auto_fractional_rate_uses_an_integer_sampling_grid(tmp_path):
    source = tmp_path / "source.csv"
    _write_trackaddict(source, np.arange(11) * 0.4)
    output = tmp_path / "auto.ld"
    result = convert(ConversionRequest(
        str(source), "TRACKADDICT", ConversionOptions(output=str(output), csv=True),
    ))
    assert result.status == "success", result.error
    _assert_export_clock(output, 2)


@pytest.mark.parametrize(
    ("times", "frequency", "expected"),
    [([0, 0.05], "auto", 20), ([0, 0.5, 1.5], "1", 1), ([0, 0.01], "25", 25)],
)
def test_public_singleton_export_retains_selected_frequency(tmp_path, times, frequency, expected):
    source = tmp_path / "source.csv"
    _write_trackaddict(source, times)
    output = tmp_path / "short.ld"
    result = convert(ConversionRequest(
        str(source), "TRACKADDICT",
        ConversionOptions(output=str(output), frequency=frequency, csv=True),
    ))
    assert result.status == "success", result.error
    assert len(_assert_export_clock(output, expected)) == 1


def test_shipped_xrk_auto_rate_matches_exported_clock(tmp_path):
    pytest.importorskip("libxrk")
    output = tmp_path / "aim.ld"
    result = convert(ConversionRequest(
        str(Path(EXAMPLES) / "aim_sample.xrk"), "XRK",
        ConversionOptions(output=str(output), csv=True),
    ))
    assert result.status == "success", result.error
    times = _assert_export_clock(output, 8)
    assert times[-1] > 598


def test_short_pbbuddy_export_header_matches_sample_spacing(tmp_path):
    output = tmp_path / "short.ld"
    result = convert(ConversionRequest(
        source=str(Path(EXAMPLES) / "pbbuddy_sample.csv"),
        log_type="PBBUDDY",
        options=ConversionOptions(output=str(output), frequency="25", csv=True),
    ))
    assert result.status == "success", result.error

    with output.with_suffix(".csv").open(newline="", encoding="utf-8") as stream:
        times = np.array([float(row["Time (s)"]) for row in csv.DictReader(stream)])
    assert len(times) == 19
    np.testing.assert_allclose(np.diff(times), 0.04, rtol=0, atol=1e-10)

    exported = ldData.fromfile(str(output))
    assert exported.channs
    for channel in exported.channs:
        assert channel.data_len == len(times), channel.name
        assert channel.freq == 25, channel.name
        np.testing.assert_allclose(np.arange(channel.data_len) / channel.freq, times - times[0])
