"""Exporter regressions exercised through files and real parser roundtrips."""

import datetime
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from conftest import EXAMPLES, _write_minimal_rcz

from track_telemetry_converter.conversion import (
    ConversionOptions,
    ConversionRequest,
    convert,
)
from track_telemetry_converter.exporters.dlap_export import write_dlap
from track_telemetry_converter.exporters.vbo_export import write_vbo
from track_telemetry_converter.log import DataLog
from track_telemetry_converter.models import Message

_OBD_CHANNELS = {
    "Engine RPM": ("rpm", 3500.0),
    "Accelerator Pos": ("%", 25.0),
    "Brake Press": ("kPa", 50.0),
    "Engine Oil Temp": ("C", 100.0),
    "Coolant Temp": ("C", 90.0),
    "Manifold Press": ("kPa", 110.0),
}


def _gps_log() -> DataLog:
    log = DataLog()
    for name, unit, value in (
        ("GPS Latitude", "deg", 39.5),
        ("GPS Longitude", "deg", -122.3),
        ("Ground Speed", "km/h", 50.0),
    ):
        log.add_channel(name, unit, float, 7)
        log.channels[name].messages = [Message(i * 0.04, value) for i in range(51)]
    return log


@pytest.mark.parametrize("available", [("Engine RPM",), ("Coolant Temp", "Manifold Press")])
def test_dlap_roundtrip_with_partial_obd_channels(tmp_path: Path, available: tuple[str, ...]):
    log = _gps_log()
    for name in available:
        unit, value = _OBD_CHANNELS[name]
        log.add_channel(name, unit, float, 2)
        log.channels[name].messages = [Message(i * 0.04, value) for i in range(51)]
    output = tmp_path / "partial.dlap"

    assert write_dlap(log, str(output))
    reparsed = DataLog()
    reparsed.from_dlap_log(str(output))

    assert set(reparsed.channels) & _OBD_CHANNELS.keys() == set(available)
    for name in (*available, "GPS Latitude", "GPS Longitude", "Ground Speed"):
        assert reparsed.channels[name].timestamps == pytest.approx(log.channels[name].timestamps)
        assert reparsed.channels[name].values == pytest.approx(log.channels[name].values)


def test_racechrono_conversion_to_dlap_with_missing_manifold_pressure(tmp_path: Path):
    output = tmp_path / "racechrono.ld"
    result = convert(ConversionRequest(
        source=str(Path(EXAMPLES) / "racechrono_sample.csv"),
        log_type="AUTO",
        # Keep at least two GPS samples in this 34 ms clip for DLAP.
        options=ConversionOptions(output=str(output), dlap=True, frequency="100"),
    ))

    assert result.status == "success", result.error
    archive = output.with_suffix(".dlap")
    assert str(archive) in result.output_paths
    reparsed = DataLog()
    reparsed.from_dlap_log(str(archive))
    assert reparsed.channels["Engine RPM"].values[0] == pytest.approx(5560.75)
    assert reparsed.channels["GPS Latitude"].values[0] == pytest.approx(39.5400169, abs=1e-6)
    assert set(reparsed.channels) & _OBD_CHANNELS.keys() == _OBD_CHANNELS.keys() - {"Manifold Press"}
    for name in ("Engine RPM", "GPS Latitude", "GPS Longitude", "Ground Speed"):
        assert np.isfinite(reparsed.channels[name].values).any()


@pytest.mark.parametrize("start", [12.5, 1_700_000_000.12])
def test_dlap_roundtrip_rebases_partial_obd_coverage_with_gps(tmp_path: Path, start: float):
    log = _gps_log()
    for channel in log.channels.values():
        channel.messages = [Message(m.timestamp + start, m.value) for m in channel.messages]
    log.add_channel("Engine RPM", "rpm", float, 2)
    log.channels["Engine RPM"].messages = [
        Message(start + i * 0.04, 3000.0 + i * 10) for i in range(10, 41)
    ]
    output = tmp_path / "nonzero.dlap"

    assert write_dlap(log, str(output))
    reparsed = DataLog()
    reparsed.from_dlap_log(str(output))

    rpm = reparsed.channels["Engine RPM"]
    assert rpm.timestamps == pytest.approx(np.arange(51) * 0.04, abs=1e-6)
    assert np.isnan(rpm.values[:10]).all()
    assert rpm.values[10:41] == pytest.approx(np.arange(3100.0, 3410.0, 10.0), abs=0.001)
    assert np.isnan(rpm.values[41:]).all()


def test_dlap_obd_rows_report_actual_sample_rate(tmp_path: Path):
    aes = pytest.importorskip("Crypto.Cipher.AES")
    log = _gps_log()
    log.add_channel("Engine RPM", "rpm", float, 0)
    log.channels["Engine RPM"].messages = [Message(i * 0.04, 3000.0) for i in range(51)]
    output = tmp_path / "rate.dlap"
    assert write_dlap(log, str(output))

    # Inspect the public archive format: AES group ZIP contains t,hz,... OBD rows.
    with zipfile.ZipFile(output) as outer:
        encrypted = outer.read(next(name for name in outer.namelist() if name.endswith(".group")))
    cipher = aes.new(
        bytes.fromhex("6932466c655a6e640000000000000000"),
        aes.MODE_CBC,
        bytes.fromhex("69336576386c656e0000000000000000"),
    )
    with zipfile.ZipFile(io.BytesIO(cipher.decrypt(encrypted))) as inner:
        text = inner.read(next(name for name in inner.namelist() if name.endswith(".obd"))).decode()
    rows = [line.split(",") for line in text.splitlines()]
    assert len(rows) == 51
    assert [float(row[1]) for row in rows] == [25.0] * 51


@pytest.mark.parametrize(
    ("origin_ms", "origin", "header", "first_time", "last_time"),
    [
        pytest.param(
            1_700_000_000_123, datetime.datetime(2000, 1, 1),
            "File created on 14/11/2023 @ 22:13", "221320.123", "221322.123",
            id="epoch-ms-takes-precedence",
        ),
        pytest.param(
            None, datetime.datetime(2026, 10, 3, 12, 34, 56, 125000),
            "File created on 03/10/2026 @ 12:34", "123456.125", "123458.125",
            id="naive-utc-fractional-seconds",
        ),
        pytest.param(
            None, datetime.datetime(2026, 10, 3, 23, 59, 59, 875000, datetime.timezone.utc),
            "File created on 03/10/2026 @ 23:59", "235959.875", "000001.875",
            id="aware-utc-midnight-rollover",
        ),
        pytest.param(
            None, datetime.datetime(
                2026, 10, 4, 1, 59, 59, 875000,
                datetime.timezone(datetime.timedelta(hours=2)),
            ),
            "File created on 03/10/2026 @ 23:59", "235959.875", "000001.875",
            id="aware-offset-normalized-to-utc",
        ),
        pytest.param(
            None, datetime.datetime(2026, 10, 3, 23, 59, 58, 999600),
            "File created on 03/10/2026 @ 23:59", "235959.000", "000001.000",
            id="fractional-rounding-carries-through-midnight",
        ),
        pytest.param(
            None, None, "File created by TrackTelemetryConverter", "000000.000", "000002.000",
            id="unknown-origin-keeps-elapsed-clock",
        ),
    ],
)
def test_vbo_roundtrip_preserves_utc_clock(
    tmp_path: Path,
    origin_ms: int | None,
    origin: datetime.datetime | None,
    header: str,
    first_time: str,
    last_time: str,
):
    log = _gps_log()
    log.time_origin_epoch_ms = origin_ms
    log.datetime_utc = origin
    output = tmp_path / "clock.vbo"

    assert write_vbo(log, str(output))
    text = output.read_text(encoding="utf-8")
    rows = text.split("[data]\n", 1)[1].splitlines()
    assert text.splitlines()[0] == header
    assert rows[0].split()[1] == first_time
    assert rows[-1].split()[1] == last_time
    assert all(float(row.split()[1][-6:]) < 60.0 for row in rows)
    reparsed = DataLog()
    reparsed.from_vbo_log(text.splitlines())
    for name in ("GPS Latitude", "Ground Speed"):
        assert reparsed.channels[name].timestamps == pytest.approx(log.channels[name].timestamps)
        assert reparsed.channels[name].values == pytest.approx(log.channels[name].values)


def test_rcz_conversion_to_vbo_keeps_recording_time(tmp_path: Path):
    source = tmp_path / "session.rcz"
    _write_minimal_rcz(str(source))
    output = tmp_path / "session.ld"
    result = convert(ConversionRequest(
        source=str(source),
        log_type="RCZ",
        options=ConversionOptions(output=str(output), vbo=True),
    ))

    assert result.status == "success", result.error
    vbo_path = output.with_suffix(".vbo")
    assert str(vbo_path) in result.output_paths
    text = vbo_path.read_text(encoding="utf-8")
    rows = text.split("[data]\n", 1)[1].splitlines()
    assert [row.split()[1] for row in rows[:4]] == [
        "221320.000", "221320.100", "221320.200", "221320.300",
    ]
    reparsed = DataLog()
    reparsed.from_vbo_log(text.splitlines())
    assert reparsed.channels["Ground Speed"].values[:4] == pytest.approx([36.0, 43.2, 50.4, 57.6])
    assert reparsed.channels["Ground Speed"].timestamps[:4] == pytest.approx([0.0, 0.1, 0.2, 0.3])
