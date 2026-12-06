"""Cheap rejection must precede expensive source replay, never replace proof."""

import builtins
import os
import shutil
from pathlib import Path

import pytest
from conftest import EXAMPLES, _run_cli_in_process
from test_batch import _classified_batch_files

from track_telemetry_converter import input_loading


@pytest.mark.parametrize("wallclock", [False, True])
def test_non_export_csv_header_does_not_replay_neighbor(tmp_path, monkeypatch, wallclock):
    source = tmp_path / "session.csv"
    shutil.copyfile(Path(EXAMPLES) / "racechrono_sample.csv", source)
    converted = _run_cli_in_process([str(source), "AUTO"])
    assert converted.returncode == 0, converted.stdout + converted.stderr
    neighbor = tmp_path / "session_export.csv"
    shutil.copyfile(Path(EXAMPLES) / "aim_solo_sample.csv", neighbor)
    calls = []
    real_load = input_loading.load_log_data

    def counted_load(*args, **kwargs):
        calls.append(args)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(input_loading, "load_log_data", counted_load)
    assert _classified_batch_files(tmp_path, csv_wallclock=wallclock) == {str(source), str(neighbor)}
    assert not calls, "a CSV with an impossible export header triggered full source replay"


@pytest.mark.parametrize("wallclock", [False, True])
def test_plausible_csv_header_still_requires_complete_replay(tmp_path, monkeypatch, wallclock):
    source = tmp_path / "session.csv"
    shutil.copyfile(Path(EXAMPLES) / "racechrono_sample.csv", source)
    args = [str(source), "AUTO", "--csv"]
    if wallclock:
        args.append("--csv-wallclock")
    converted = _run_cli_in_process(args)
    assert converted.returncode == 0, converted.stdout + converted.stderr
    calls = []
    real_load = input_loading.load_log_data

    def counted_load(*args, **kwargs):
        calls.append(args)
        return real_load(*args, **kwargs)

    monkeypatch.setattr(input_loading, "load_log_data", counted_load)
    assert _classified_batch_files(tmp_path, csv_wallclock=wallclock) == {str(source)}
    assert len(calls) == 1
    neighbor = tmp_path / "session_export.csv"
    lines = neighbor.read_text(encoding="utf-8").splitlines(keepends=True)
    fields = lines[-1].strip().split(",")
    fields[-1] = "123456789"
    lines[-1] = ",".join(fields) + "\n"
    neighbor.write_text("".join(lines), encoding="utf-8")
    calls.clear()
    assert _classified_batch_files(tmp_path, csv_wallclock=wallclock) == {str(source), str(neighbor)}
    assert len(calls) == 1, "matching the header must not bypass full-content verification"


@pytest.mark.parametrize("real_fifo", [False, True])
def test_nonregular_csv_is_not_opened_during_ownership_filter(tmp_path, monkeypatch, real_fifo):
    mkfifo = getattr(os, "mkfifo", None)
    if real_fifo and mkfifo is None:
        pytest.skip("real FIFOs require POSIX; simulated nonregular candidate is covered")
    source = tmp_path / "session.csv"
    source.write_text(
        "Time,GPS Latitude,GPS Longitude,Ground Speed\n"
        "0.0,36.50,-121.70,10\n0.1,36.51,-121.71,11\n0.2,36.52,-121.72,12\n",
        encoding="utf-8",
    )
    neighbor = tmp_path / "session_export.csv"
    if real_fifo:
        assert mkfifo is not None
        mkfifo(neighbor)
    else:
        neighbor.touch()
        real_isfile = os.path.isfile

        def isfile(path):
            return False if Path(path) == neighbor else real_isfile(path)

        monkeypatch.setattr(os.path, "isfile", isfile)
    opened = []
    real_open = builtins.open

    def guarded_open(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and Path(path) == neighbor:
            opened.append(path)
            raise AssertionError("opening this candidate would block on a FIFO")
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", guarded_open)
    result = _run_cli_in_process([str(tmp_path), "CSV", "--recursive", "--jobs", "1"])
    assert not opened, "ownership prefilter opened a nonregular CSV before conversion rejected it"
    assert result.returncode == 1
    assert "1 converted, 0 skipped, 1 failed" in result.stdout
    assert f"  failed: {neighbor}" in result.stdout
