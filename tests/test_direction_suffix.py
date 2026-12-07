"""Tests for the opt-in --direction-suffix output naming (cw/ccw from GPS heading)."""

import json
import math
import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from conftest import EXAMPLES, ROOT, _run_cli_in_process, _write_minimal_rcz

from track_telemetry_converter.log import DataLog
from track_telemetry_converter.motec import MotecLog
from track_telemetry_converter.parsers.acti_parser import heading_direction


def _loop(n=400, radius=300.0, clockwise=False):
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    if clockwise:
        t = -t
    return np.column_stack([radius * np.cos(t), radius * np.sin(t)])


def _write_synthetic_ld(path, clockwise=False, laps=2, freq=20.0):
    """Minimal ACTI-shaped .ld: circular trajectory + speed + Lap Time sawtooth."""
    n_lap = 400
    n = n_lap * laps
    t = np.arange(n) / freq
    xy = np.vstack([_loop(n_lap, clockwise=clockwise) for _ in range(laps)])
    log = DataLog()
    log.add_channel("Car Coord X", "m", float, 3)
    log.channels["Car Coord X"].set_samples(t, xy[:, 0])
    log.add_channel("Car Coord Y", "m", float, 3)
    log.channels["Car Coord Y"].set_samples(t, xy[:, 1])
    log.add_channel("Ground Speed", "km/h", float, 2)
    log.channels["Ground Speed"].set_samples(t, np.full(n, 100.0))
    log.add_channel("Lap Time", "s", float, 3)
    log.channels["Lap Time"].set_samples(
        t, np.tile(np.linspace(0, n_lap / freq, n_lap), laps))
    ml = MotecLog()
    ml.driver = "Test Driver"
    ml.vehicle_id = "test_car"
    ml.venue_name = "Test Venue"
    ml.initialize()
    ml.add_all_channels(log)
    ml.write(path)
    return path


def _write_anchor(path, bidirectional=True):
    profile = {
        "name": "Test Loop",
        "ref_lat": 39.0,
        "ref_lon": -122.0,
        "theta_deg": 0.0,
        "dx_m": 0.0,
        "dy_m": 0.0,
    }
    if bidirectional:
        profile["bidirectional"] = True
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"test_loop": profile}, handle)
    return path


def test_heading_direction_cw_ramp():
    direction, total = heading_direction([0, 90, 180, 270, 180 + 180])
    assert direction == "cw"
    assert total == pytest.approx(360.0)


def test_heading_direction_ccw_ramp():
    direction, total = heading_direction([0, 270, 180, 90, 0])
    assert direction == "ccw"
    assert total == pytest.approx(-360.0)


def test_heading_direction_wrap_safe():
    # A full clockwise circle crossing the 0/360 seam must stay positive.
    seq = [350.0, 0.0, 10.0, 90.0, 180.0, 270.0, 350.0]
    direction, total = heading_direction(seq)
    assert direction == "cw"
    assert total == pytest.approx(360.0)
    # Same circle driven the other way.
    direction, total = heading_direction(list(reversed(seq)))
    assert direction == "ccw"
    assert total == pytest.approx(-360.0)


def test_heading_direction_indeterminate():
    assert heading_direction([0.0]) == (None, 0.0)
    assert heading_direction([]) == (None, 0.0)
    assert heading_direction([np.nan, np.nan])[0] is None
    direction, _ = heading_direction([0, 10, 20, 15])
    assert direction is None


def _convert_acti(tmp_path, name, clockwise, extra_args=()):
    src = str(tmp_path / name)
    _write_synthetic_ld(src, clockwise=clockwise)
    anchor = _write_anchor(str(tmp_path / "anchors.json"))
    args = [src, "ACTI", "--track", "test_loop", "--anchor", anchor,
            *extra_args]
    return _run_cli_in_process(args), tmp_path


def test_cli_direction_suffix_ccw(tmp_path):
    result, tmp_path = _convert_acti(tmp_path, "ccw_run.ld", clockwise=False,
                                     extra_args=["--direction-suffix"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert os.path.isfile(str(tmp_path / "ccw_run_ccw.ld"))
    assert os.path.isfile(str(tmp_path / "ccw_run_ccw.ldx"))
    assert "ccw" in result.stdout


def test_cli_direction_suffix_cw(tmp_path):
    result, tmp_path = _convert_acti(tmp_path, "cw_run.ld", clockwise=True,
                                     extra_args=["--direction-suffix"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert os.path.isfile(str(tmp_path / "cw_run_cw.ld"))
    assert os.path.isfile(str(tmp_path / "cw_run_cw.ldx"))


def test_cli_direction_suffix_default_off(tmp_path):
    src = str(tmp_path / "plain_run.ld")
    _write_synthetic_ld(src)
    anchor = _write_anchor(str(tmp_path / "anchors.json"))
    wanted = str(tmp_path / "plain_out.ld")
    result = _run_cli_in_process(
        [src, "ACTI", "--track", "test_loop", "--anchor", anchor,
         "--output", wanted])
    assert result.returncode == 0, result.stdout + result.stderr
    assert os.path.isfile(wanted)
    assert not os.path.exists(str(tmp_path / "plain_out_ccw.ld"))
    assert not os.path.exists(str(tmp_path / "plain_out_cw.ld"))
    assert "_ccw" not in result.stdout and "_cw" not in result.stdout


def test_cli_direction_suffix_explicit_output_wins(tmp_path):
    src = str(tmp_path / "run.ld")
    _write_synthetic_ld(src)
    anchor = _write_anchor(str(tmp_path / "anchors.json"))
    wanted = str(tmp_path / "my_name.ld")
    result = _run_cli_in_process(
        [src, "ACTI", "--track", "test_loop", "--anchor", anchor,
         "--output", wanted, "--direction-suffix"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert os.path.isfile(wanted)
    assert not os.path.exists(str(tmp_path / "my_name_ccw.ld"))
    assert not os.path.exists(str(tmp_path / "my_name_cw.ld"))
    assert "WARNING" in result.stdout and "--output" in result.stdout


def test_cli_no_gps_skips_output(tmp_path):
    """GPS-less logs no longer produce an .ld: no position, no valid output."""
    src = str(tmp_path / "nogps.csv")
    with open(src, "w", encoding="utf-8") as handle:
        handle.write("Time,Throttle Pos\n")
        for i in range(50):
            handle.write(f"{i * 0.1:.1f},{float(i):.1f}\n")
    result = _run_cli_in_process([src, "CSV", "--direction-suffix"])
    assert result.returncode == 1, result.stdout + result.stderr
    assert not os.path.exists(str(tmp_path / "nogps.ld"))
    assert not os.path.exists(str(tmp_path / "nogps.ldx"))
    assert "No usable GPS position" in result.stdout


def test_cli_manifest_csv_skips_output(tmp_path):
    """A download-manifest CSV (no numeric telemetry) yields no .ld."""
    src = str(tmp_path / "manifest_drive_pending.csv")
    with open(src, "w", encoding="utf-8") as handle:
        handle.write("file_id,url,sender,date,source_channel,message_id\n")
        handle.write("abc123,https://example.com/x,tor,2024-01-01T00:00:00+00:00,ch,1\n")
        handle.write("def456,https://example.com/y,tor,2024-01-02T00:00:00+00:00,ch,2\n")
    result = _run_cli_in_process([src, "CSV"])
    assert result.returncode == 1, result.stdout + result.stderr
    assert not os.path.exists(str(tmp_path / "manifest_drive_pending.ld"))
    assert not os.path.exists(str(tmp_path / "manifest_drive_pending.ldx"))
    assert "skipping .ld output" in result.stdout


def test_cli_map_trace_csv_skips_output(tmp_path):
    """Video map traces (numeric but no GPS) yield no .ld."""
    src = str(tmp_path / "clip_record.csv")
    with open(src, "w", encoding="utf-8") as handle:
        handle.write("video_t,map_x,map_y,speed_mph\n")
        for i in range(50):
            handle.write(f"{i * 0.5:.1f},{1669.7 + i:.1f},{977.3 + i:.1f},{92.0 + i * 0.1:.1f}\n")
    result = _run_cli_in_process([src, "CSV"])
    assert result.returncode == 1, result.stdout + result.stderr
    assert not os.path.exists(str(tmp_path / "clip_record.ld"))
    assert not os.path.exists(str(tmp_path / "clip_record.ldx"))
    assert "No usable GPS position" in result.stdout


def test_batch_direction_suffix(tmp_path):
    _write_synthetic_ld(str(tmp_path / "a.ld"), clockwise=False)
    _write_synthetic_ld(str(tmp_path / "b.ld"), clockwise=True)
    anchor = _write_anchor(str(tmp_path / "anchors.json"))
    result = _run_cli_in_process(
        [str(tmp_path), "ACTI", "--track", "test_loop", "--anchor", anchor,
         "--direction-suffix"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert os.path.isfile(str(tmp_path / "a_gps_ccw.ld"))
    assert os.path.isfile(str(tmp_path / "b_gps_cw.ld"))


def test_batch_output_dir_acti_writes_single_gps_name(tmp_path):
    """Batch ACTI + --output-dir + --direction-suffix lands one file per input.

    Regression test: the batch ``_gps`` stem composed with the ``_cw``/``_ccw``
    suffix must yield exactly one .ld/.ldx pair per input in the output dir,
    never a ``foo_cw`` twin next to ``foo_gps_cw``; a --force rerun keeps the
    same file set instead of regrowing twins.
    """
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    out_dir.mkdir()
    _write_synthetic_ld(str(src_dir / "a.ld"), clockwise=False)
    _write_synthetic_ld(str(src_dir / "b.ld"), clockwise=True)
    anchor = _write_anchor(str(tmp_path / "anchors.json"))
    args = [
        str(src_dir), "ACTI", "--track", "test_loop", "--anchor", anchor,
        "--output-dir", str(out_dir), "--direction-suffix",
    ]
    result = _run_cli_in_process(args)
    assert result.returncode == 0, result.stdout + result.stderr
    expected = ["a_gps_ccw.ld", "a_gps_ccw.ldx", "b_gps_cw.ld", "b_gps_cw.ldx"]
    assert sorted(os.listdir(str(out_dir))) == expected
    assert sorted(os.listdir(str(src_dir))) == ["a.ld", "b.ld"]
    rerun = _run_cli_in_process([*args, "--force"])
    assert rerun.returncode == 0, rerun.stdout + rerun.stderr
    assert sorted(os.listdir(str(out_dir))) == expected


def test_direction_suffix_rerun_resolves_direction_before_skipping(tmp_path):
    """One existing direction cannot prove the target before reading telemetry.

    It may belong to another source or opposite direction. Resolve the actual
    target, then skip without modifying outputs; never trade correctness for the
    old skip-before-parse shortcut on ambiguous bidirectional ACTI inputs.
    """
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    out_dir.mkdir()
    _write_synthetic_ld(str(src_dir / "a.ld"), clockwise=False)
    _write_synthetic_ld(str(src_dir / "b.ld"), clockwise=True)
    anchor = _write_anchor(str(tmp_path / "anchors.json"))
    args = [
        str(src_dir), "ACTI", "--track", "test_loop", "--anchor", anchor,
        "--output-dir", str(out_dir), "--direction-suffix",
    ]
    first = _run_cli_in_process(args)
    assert first.returncode == 0, first.stdout + first.stderr
    assert "Parsed" in first.stdout
    mtimes = {p: os.path.getmtime(str(out_dir / p)) for p in os.listdir(str(out_dir))}
    rerun = _run_cli_in_process(args)
    assert rerun.returncode == 0, rerun.stdout + rerun.stderr
    assert "2 skipped" in rerun.stdout
    assert "Parsed" in rerun.stdout
    assert {p: os.path.getmtime(str(out_dir / p)) for p in os.listdir(str(out_dir))} == mtimes


def _ldx_detail(ldx_path, detail_id):
    root = ET.parse(ldx_path).getroot()
    for elem in root.iter("String"):
        if elem.get("Id") == detail_id:
            value = elem.get("Value")
            assert value is not None, f"{detail_id!r} has no Value in {ldx_path}"
            return value
    raise AssertionError(f"{detail_id!r} detail missing in {ldx_path}")


def test_venue_suffix_ccw(tmp_path):
    result, tmp_path = _convert_acti(tmp_path, "vccw_run.ld", clockwise=False,
                                     extra_args=["--direction-suffix"])
    assert result.returncode == 0, result.stdout + result.stderr
    ldx = str(tmp_path / "vccw_run_ccw.ldx")
    assert os.path.isfile(ldx)
    assert _ldx_detail(ldx, "Venue") == "Test Loop CCW"
    # Only the venue carries direction; event/session metadata are untouched.
    assert _ldx_detail(ldx, "Event") == "Test Loop Track Day"


def test_venue_suffix_cw(tmp_path):
    result, tmp_path = _convert_acti(tmp_path, "vcw_run.ld", clockwise=True,
                                     extra_args=["--direction-suffix"])
    assert result.returncode == 0, result.stdout + result.stderr
    ldx = str(tmp_path / "vcw_run_cw.ldx")
    assert os.path.isfile(ldx)
    assert _ldx_detail(ldx, "Venue") == "Test Loop CW"
    assert _ldx_detail(ldx, "Event") == "Test Loop Track Day"


def test_venue_explicit_wins(tmp_path):
    result, tmp_path = _convert_acti(tmp_path, "vexp_run.ld", clockwise=False,
                                     extra_args=["--direction-suffix",
                                                 "--venue_name", "My Track"])
    assert result.returncode == 0, result.stdout + result.stderr
    ldx = str(tmp_path / "vexp_run_ccw.ldx")
    assert os.path.isfile(ldx)
    assert _ldx_detail(ldx, "Venue") == "My Track"
    assert "WARNING" in result.stdout and "--venue_name" in result.stdout


def test_venue_default_off(tmp_path):
    src = str(tmp_path / "voff_run.ld")
    _write_synthetic_ld(src)
    anchor = _write_anchor(str(tmp_path / "anchors.json"))
    wanted = str(tmp_path / "voff_out.ld")
    result = _run_cli_in_process(
        [src, "ACTI", "--track", "test_loop", "--anchor", anchor,
         "--output", wanted])
    assert result.returncode == 0, result.stdout + result.stderr
    ldx = str(tmp_path / "voff_out.ldx")
    assert _ldx_detail(ldx, "Venue") == "Test Loop"


def test_venue_no_gps_skips_output(tmp_path):
    """Without GPS there is no venue to write: no .ldx at all."""
    src = str(tmp_path / "vnogps.csv")
    with open(src, "w", encoding="utf-8") as handle:
        handle.write("Time,Throttle Pos\n")
        for i in range(50):
            handle.write(f"{i * 0.1:.1f},{float(i):.1f}\n")
    result = _run_cli_in_process([src, "CSV", "--direction-suffix"])
    assert result.returncode == 1, result.stdout + result.stderr
    assert not os.path.exists(str(tmp_path / "vnogps.ldx"))
    assert "No usable GPS position" in result.stdout


def test_batch_venue_suffix(tmp_path):
    _write_synthetic_ld(str(tmp_path / "va.ld"), clockwise=False)
    _write_synthetic_ld(str(tmp_path / "vb.ld"), clockwise=True)
    anchor = _write_anchor(str(tmp_path / "anchors.json"))
    result = _run_cli_in_process(
        [str(tmp_path), "ACTI", "--track", "test_loop", "--anchor", anchor,
         "--direction-suffix"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert _ldx_detail(str(tmp_path / "va_gps_ccw.ldx"), "Venue") == "Test Loop CCW"
    assert _ldx_detail(str(tmp_path / "vb_gps_cw.ldx"), "Venue") == "Test Loop CW"


def test_direction_suffix_skipped_for_single_direction_track(tmp_path):
    """--direction-suffix is a no-op for single-direction ACTI profiles.

    The flag stays global, but only bidirectional profiles take _cw/_ccw:
    sonoma-style tracks keep plain names with a notice, no venue suffix.
    """
    _write_synthetic_ld(str(tmp_path / "a.ld"), clockwise=False)
    anchor = _write_anchor(str(tmp_path / "anchors.json"), bidirectional=False)
    result = _run_cli_in_process(
        [str(tmp_path), "ACTI", "--track", "test_loop", "--anchor", anchor,
         "--direction-suffix"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert os.path.isfile(str(tmp_path / "a_gps.ld"))
    assert os.path.isfile(str(tmp_path / "a_gps.ldx"))
    assert not os.path.exists(str(tmp_path / "a_gps_ccw.ld"))
    assert not os.path.exists(str(tmp_path / "a_gps_cw.ld"))
    assert "not applicable" in result.stdout
    assert _ldx_detail(str(tmp_path / "a_gps.ldx"), "Venue") == "Test Loop"


def test_venue_is_bidirectional_matches_nothing_shipped():
    from track_telemetry_converter.conversion import _venue_is_bidirectional

    # All shipped tracks keep plain names even with --direction-suffix;
    # only custom ACTI anchors opt in (via acti_bidirectional, not here).
    assert not _venue_is_bidirectional("Thunderhill West")
    assert not _venue_is_bidirectional("Thunderhill 5 Mile West Bypass")
    assert not _venue_is_bidirectional("thunderhill_west")
    assert not _venue_is_bidirectional("THill WST")
    assert not _venue_is_bidirectional("Buttonwillow 1A CCW")
    assert not _venue_is_bidirectional("buttonwillow_raceway_park")
    assert not _venue_is_bidirectional("Sonoma Raceway")
    assert not _venue_is_bidirectional("Thunderhill East Bypass")
    assert not _venue_is_bidirectional("Laguna Seca")
    assert not _venue_is_bidirectional("CA-9 S")
    assert not _venue_is_bidirectional("")
    assert not _venue_is_bidirectional(None)


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("extension", ["csv", "rcz"])
def test_direction_flag_does_not_skip_plain_input_beside_converted_cw_name(tmp_path, jobs, extension):
    """A neighbour's plain output is not this non-ACTI input's directional output."""
    # Two independent new inputs must still run in parallel beside a cheap skip.
    for stem in ("session", "session_cw", "independent"):
        path = tmp_path / f"{stem}.{extension}"
        if extension == "csv":
            shutil.copyfile(os.path.join(EXAMPLES, "aim_solo_sample.csv"), path)
        else:
            _write_minimal_rcz(str(path))
    first = subprocess.run(
        [sys.executable, "-m", "track_telemetry_converter", str(tmp_path / f"session_cw.{extension}"), "AUTO"],
        capture_output=True, text=True, cwd=ROOT, timeout=30,
    )
    assert first.returncode == 0, first.stdout + first.stderr
    previous = (tmp_path / "session_cw.ld").read_bytes()
    command = [
        sys.executable, "-m", "track_telemetry_converter", str(tmp_path), "AUTO",
        "--direction-suffix", "--jobs", str(jobs),
    ]
    result = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "session.ld").is_file(), result.stdout + result.stderr
    assert (tmp_path / "session.ldx").is_file()
    assert (tmp_path / "session_cw.ld").read_bytes() == previous
    assert (tmp_path / "independent.ld").is_file()
    assert (tmp_path / "independent.ldx").is_file()
    assert "2 converted" in result.stdout and "1 skipped" in result.stdout
    if jobs == 2:
        assert "using serial conversion" not in result.stdout.lower(), result.stdout
        assert "Batch parallel mode: 3 files with 2 workers" in result.stdout
    rerun = subprocess.run(command, capture_output=True, text=True, cwd=ROOT, timeout=30)
    assert rerun.returncode == 0, rerun.stdout + rerun.stderr
    assert "0 converted, 3 skipped, 0 failed" in rerun.stdout
    assert "Batch parallel mode" not in rerun.stdout
    assert "Parsed" not in rerun.stdout


@pytest.mark.parametrize("existing", ["cw", "plain"])
def test_acti_direction_unknown_does_not_skip_for_other_possible_destination(tmp_path, existing):
    source = tmp_path / "src"
    output = tmp_path / "out"
    source.mkdir()
    output.mkdir()
    _write_synthetic_ld(str(source / "run.ld"), clockwise=False)
    anchor = _write_anchor(str(tmp_path / "anchors.json"))
    stem = "run_gps_cw" if existing == "cw" else "run_gps"
    previous = [output / f"{stem}.{extension}" for extension in ("ld", "ldx")]
    for path in previous:
        path.write_bytes(b"unrelated existing output")
    result = _run_cli_in_process([
        str(source), "ACTI", "--track", "test_loop", "--anchor", anchor,
        "--output-dir", str(output), "--direction-suffix",
    ])
    assert result.returncode == 0, result.stdout + result.stderr
    assert (output / "run_gps_ccw.ld").is_file(), result.stdout
    assert (output / "run_gps_ccw.ldx").is_file()
    assert all(path.read_bytes() == b"unrelated existing output" for path in previous)


def test_single_direction_acti_ignores_unrelated_suffixed_outputs(tmp_path):
    source = tmp_path / "src"
    output = tmp_path / "out"
    source.mkdir()
    output.mkdir()
    _write_synthetic_ld(str(source / "run.ld"))
    anchor = _write_anchor(str(tmp_path / "anchors.json"), bidirectional=False)
    for extension in ("ld", "ldx"):
        (output / f"run_gps_ccw.{extension}").write_bytes(b"unrelated")
    args = [
        str(source), "ACTI", "--track", "test_loop", "--anchor", anchor,
        "--output-dir", str(output), "--direction-suffix",
    ]
    result = _run_cli_in_process(args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (output / "run_gps.ld").is_file(), result.stdout
    rerun = _run_cli_in_process(args)
    assert rerun.returncode == 0, rerun.stdout + rerun.stderr
    assert "1 skipped" in rerun.stdout
    assert "Parsed" not in rerun.stdout


def test_acti_explicit_output_does_not_preflight_unused_direction_name(tmp_path):
    source = tmp_path / "run.ld"
    _write_synthetic_ld(str(source))
    anchor = _write_anchor(str(tmp_path / "anchors.json"))
    for extension in ("ld", "ldx"):
        (tmp_path / f"explicit_cw.{extension}").write_bytes(b"unrelated")
    result = _run_cli_in_process([
        str(source), "ACTI", "--track", "test_loop", "--anchor", anchor,
        "--output", str(tmp_path / "explicit.ld"), "--direction-suffix",
    ])
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "explicit.ld").is_file(), result.stdout


def test_bidirectional_acti_skips_before_parse_only_when_every_destination_is_blocked(tmp_path):
    source = tmp_path / "src"
    output = tmp_path / "out"
    source.mkdir()
    output.mkdir()
    _write_synthetic_ld(str(source / "run.ld"))
    anchor = _write_anchor(str(tmp_path / "anchors.json"))
    previous = []
    for suffix in ("", "_cw", "_ccw"):
        for extension in ("ld", "ldx"):
            path = output / f"run_gps{suffix}.{extension}"
            path.write_bytes(b"existing")
            previous.append(path)
    args = [
        str(source), "ACTI", "--track", "test_loop", "--anchor", anchor,
        "--output-dir", str(output), "--direction-suffix",
    ]
    result = _run_cli_in_process(args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 skipped" in result.stdout
    assert "Parsed" not in result.stdout
    assert all(path.read_bytes() == b"existing" for path in previous)
    forced = _run_cli_in_process([*args, "--force"])
    assert forced.returncode == 0, forced.stdout + forced.stderr
    assert "1 converted" in forced.stdout
    assert "Parsed" in forced.stdout
    assert (output / "run_gps_ccw.ld").read_bytes() != b"existing"
    assert (output / "run_gps_cw.ld").read_bytes() == b"existing"
    assert (output / "run_gps.ld").read_bytes() == b"existing"
