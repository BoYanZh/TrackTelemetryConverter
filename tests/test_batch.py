"""Tests for batch directory mode (smart per-file format detection)."""

import os
import shutil
import tempfile
import zipfile
from pathlib import Path

import pytest
from conftest import EXAMPLES, _run_cli_in_process, _write_backup_rcz, _write_minimal_rcz


def _copy_fixture(name, dest):
    shutil.copy(os.path.join(EXAMPLES, name), dest)


def _run_batch_ok(args):
    result = _run_cli_in_process(args)
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def _assert_batch_rerun(args, output_dir, force, *, recursive=False, originals=None):
    """Two-input reruns must neither ingest exports nor modify original sources."""
    pattern = "**/*" if recursive else "*"
    outputs = set(output_dir.glob(pattern))
    rerun = _run_batch_ok(args + (["--force"] if force else []))
    assert ("2 converted, 0 skipped, 0 failed" if force else
            "0 converted, 2 skipped, 0 failed") in rerun.stdout, rerun.stdout
    assert set(output_dir.glob(pattern)) == outputs
    for source, contents in (originals or {}).items():
        assert source.read_bytes() == contents


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("auxiliary", ["vbo", "dlap"])
def test_batch_unrelated_converter_export_is_not_owned_by_neighbor(tmp_path, jobs, auxiliary):
    directory = tmp_path / "batch"
    directory.mkdir()
    source = directory / "session.csv"
    _copy_fixture("racechrono_sample.csv", source)
    first = _run_cli_in_process([str(source), "AUTO", f"--{auxiliary}", "--frequency", "100"])
    assert first.returncode == 0, first.stdout + first.stderr
    other = tmp_path / "independent.csv"
    _copy_fixture("pbbuddy_sample.csv", other)
    second = _run_cli_in_process([str(other), "AUTO", f"--{auxiliary}"])
    assert second.returncode == 0, second.stdout + second.stderr
    independent = source.with_suffix(f".{auxiliary}")
    shutil.copyfile(other.with_suffix(f".{auxiliary}"), independent)
    before = independent.read_bytes()
    rerun = _run_cli_in_process([
        str(directory), "AUTO", f"--{auxiliary}", "--frequency", "100", "--force", "--jobs", str(jobs),
    ])
    assert independent.read_bytes() == before, rerun.stdout + rerun.stderr
    assert rerun.returncode != 0
    assert "protected batch input" in rerun.stdout or "refusing to replace input" in rerun.stdout


@pytest.mark.parametrize("change", ["tail_value", "tail_time", "truncated", "extra_row"])
def test_batch_csv_matching_first_row_does_not_establish_ownership(tmp_path, change):
    source = tmp_path / "session.csv"
    _copy_fixture("aim_solo_sample.csv", source)
    first = _run_cli_in_process([str(source), "AUTO", "--csv"])
    assert first.returncode == 0, first.stdout + first.stderr
    export = tmp_path / "session_export.csv"
    lines = export.read_text(encoding="utf-8").splitlines()
    assert len(lines) > 2
    if change == "truncated":
        lines.pop()
    elif change == "extra_row":
        lines.append(lines[-1])
    else:
        row = lines[-1].split(",")
        row[1 if change == "tail_value" else 0] = "999"
        lines[-1] = ",".join(row)
    export.write_text("\n".join(lines), encoding="utf-8")
    before = export.read_bytes()
    rerun = _run_cli_in_process([str(tmp_path), "AUTO", "--csv", "--force"])
    assert export.read_bytes() == before, rerun.stdout + rerun.stderr
    assert rerun.returncode != 0
    assert "protected batch input" in rerun.stdout or "refusing to replace input" in rerun.stdout


@pytest.mark.parametrize("auxiliary", ["csv", "vbo", "dlap"])
def test_batch_absolute_timestamp_mismatch_stays_protected(tmp_path, auxiliary):
    source = tmp_path / "session.csv"
    _copy_fixture("pbbuddy_sample.csv", source)
    first = _run_cli_in_process([str(source), "AUTO", f"--{auxiliary}", "--csv-wallclock"])
    assert first.returncode == 0, first.stdout + first.stderr
    export = tmp_path / ("session_export.csv" if auxiliary == "csv" else f"session.{auxiliary}")
    if auxiliary == "dlap":
        import io

        from track_telemetry_converter.exporters.dlap_export import _new_aes_cipher
        from track_telemetry_converter.parsers.dlap_parser import _open_inner_zip

        with _open_inner_zip(str(export)) as inner:
            members = {name: inner.read(name) for name in inner.namelist()}
        loop = next(name for name in members if name.startswith("loopdata_"))
        rows = [line.split(",") for line in members[loop].decode().splitlines()]
        for row in rows:
            row[25] = f"{float(row[25]) + 86400:.2f}"
        members[loop] = ("\n".join(",".join(row) for row in rows) + "\n").encode()
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for name, data in members.items():
                archive.writestr(name, data)
        plain = buffer.getvalue()
        pad = 16 - len(plain) % 16
        with zipfile.ZipFile(export) as outer:
            group = outer.namelist()[0]
        with zipfile.ZipFile(export, "w") as outer:
            outer.writestr(group, _new_aes_cipher().encrypt(plain + bytes([pad]) * pad))
    elif auxiliary == "vbo":
        lines = export.read_text(encoding="utf-8").splitlines()
        # Shift every absolute time by a second, retaining the relative clock.
        for index in range(lines.index("[data]") + 1, len(lines)):
            row = lines[index].split()
            row[1] = f"{float(row[1]) + 1:.3f}"
            lines[index] = " ".join(row)
        export.write_text("\n".join(lines), encoding="utf-8")
    else:
        lines = export.read_text(encoding="utf-8").splitlines()
        for index in range(1, len(lines)):
            row = lines[index].split(",")
            row[0] = f"{float(row[0]) + 86400:.3f}"
            lines[index] = ",".join(row)
        export.write_text("\n".join(lines), encoding="utf-8")
    before = export.read_bytes()
    rerun = _run_cli_in_process([str(tmp_path), "AUTO", f"--{auxiliary}", "--csv-wallclock", "--force"])
    assert export.read_bytes() == before, rerun.stdout + rerun.stderr
    assert rerun.returncode != 0


def test_batch_dlap_outer_timestamp_mismatch_stays_protected(tmp_path):
    source = tmp_path / "session.csv"
    _copy_fixture("pbbuddy_sample.csv", source)
    first = _run_cli_in_process([str(source), "AUTO", "--dlap"])
    assert first.returncode == 0, first.stdout + first.stderr
    export = tmp_path / "session.dlap"
    with zipfile.ZipFile(export) as outer:
        group = outer.namelist()[0]
        payload = outer.read(group)
    with zipfile.ZipFile(export, "w") as outer:
        outer.writestr("ttc_20000101000000.group", payload)
    before = export.read_bytes()
    rerun = _run_cli_in_process([str(tmp_path), "AUTO", "--dlap", "--force"])
    assert export.read_bytes() == before, rerun.stdout + rerun.stderr
    assert rerun.returncode != 0


def test_batch_acti_same_first_position_different_tail_stays_protected(tmp_path):
    from test_acti_align import _write_synthetic_ld

    from track_telemetry_converter._vendor.ldparser import ldData

    source = tmp_path / "session.ld"
    _write_synthetic_ld(source)
    args = ["ACTI", "--track", "laguna_seca"]
    independent = tmp_path / "session_gps.ld"
    first = _run_cli_in_process([str(source), *args, "--output", str(independent)])
    assert first.returncode == 0, first.stdout + first.stderr
    log = ldData.fromfile(str(independent))
    for channel in log.channs:
        values = channel.data
        if channel.name == "Car Coord X":
            values[-1] += 500
    log.write(str(independent))
    before = independent.read_bytes()
    rerun = _run_cli_in_process([str(tmp_path), *args, "--force"])
    assert independent.read_bytes() == before, rerun.stdout + rerun.stderr
    assert rerun.returncode != 0


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("auxiliary", ["csv", "vbo", "dlap"])
@pytest.mark.parametrize("backup", [False, True])
def test_batch_rcz_fanout_rerun_does_not_ingest_exports(tmp_path, jobs, force, auxiliary, backup):
    source = tmp_path / "session.rcz"
    (_write_backup_rcz if backup else _write_root_multistint_rcz)(source)
    _copy_fixture("aim_solo_sample.csv", tmp_path / "other.csv")
    args = [str(tmp_path), "AUTO", f"--{auxiliary}", "--jobs", str(jobs), "--recursive"]
    if backup:
        args += ["--session", "all"]
    _run_batch_ok(args)
    _assert_batch_rerun(args, tmp_path, force, recursive=True,
                        originals={source: source.read_bytes()})


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("auxiliary", ["csv", "vbo", "dlap"])
def test_batch_rerun_does_not_ingest_its_auxiliary_exports(tmp_path, jobs, force, auxiliary):
    originals = {}
    for stem in ("session", "other"):
        source = tmp_path / f"{stem}.csv"
        _copy_fixture("aim_solo_sample.csv", source)
        originals[source] = source.read_bytes()
    args = [str(tmp_path), "AUTO", f"--{auxiliary}", "--jobs", str(jobs)]
    first = _run_batch_ok(args)
    assert "2 converted, 0 skipped, 0 failed" in first.stdout
    _assert_batch_rerun(args, tmp_path, force, originals=originals)


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("force", [False, True])
def test_batch_recursive_redirected_rerun_ignores_only_linked_exports(tmp_path, jobs, force):
    source = tmp_path / "sources"
    output = source / "converted"
    source.mkdir()
    originals = {}
    for stem in ("session.1", "session.2"):
        folder = source / stem
        folder.mkdir()
        path = folder / f"{stem}.csv"
        _copy_fixture("aim_solo_sample.csv", path)
        originals[path] = path.read_bytes()
    args = [str(source), "AUTO", "--recursive", "--output-dir", str(output),
            "--csv", "--vbo", "--dlap", "--jobs", str(jobs)]
    _run_batch_ok(args)
    _assert_batch_rerun(args, output, force, originals=originals)


def _classified_batch_files(directory, log_type="AUTO", **options):
    from track_telemetry_converter.cli import (
        _BATCH_TYPE_EXTENSIONS,
        _batch_collect_files,
        _batch_filter_generated,
        build_parser,
    )
    from track_telemetry_converter.parsers import SUPPORTED_INPUT_EXTENSIONS

    args = build_parser().parse_args([str(directory), log_type])
    for name, value in options.items():
        setattr(args, name, value)
    wanted = tuple(SUPPORTED_INPUT_EXTENSIONS) if log_type == "AUTO" else _BATCH_TYPE_EXTENSIONS[log_type]
    gathered = _batch_collect_files(str(directory), wanted, False)
    assert gathered is not None
    return set(_batch_filter_generated(args, *gathered)[1])


def test_batch_replay_cache_releases_telemetry_between_sources(tmp_path, monkeypatch):
    import gc
    import weakref

    from track_telemetry_converter import input_loading
    from track_telemetry_converter._vendor.ldparser import ldChan

    for stem in ("first", "second"):
        source = tmp_path / f"{stem}.csv"
        _copy_fixture("aim_solo_sample.csv", source)
        first = _run_cli_in_process([str(source), "AUTO", "--csv", "--vbo", "--dlap"])
        assert first.returncode == 0, first.stdout + first.stderr

    real_load = input_loading.load_log_data
    data_refs = []
    ld_refs = []
    original_data = ldChan.data.fget
    assert original_data is not None

    def channel_data(channel):
        values = original_data(channel)
        if not ld_refs:
            ld_refs.append(weakref.ref(values))
        return values

    def loaded(*args, **kwargs):
        if data_refs:
            gc.collect()
            assert data_refs[0]() is None, "prior source replay remained cached"
            assert ld_refs and ld_refs[0]() is None, "prior companion LD samples remained cached"
        data_log, messages = real_load(*args, **kwargs)
        if not data_refs:
            data_refs.append(weakref.ref(data_log))
        return data_log, messages

    monkeypatch.setattr(input_loading, "load_log_data", loaded)
    monkeypatch.setattr(ldChan, "data", property(channel_data))
    assert _classified_batch_files(tmp_path) == {
        str(tmp_path / "first.csv"), str(tmp_path / "second.csv"),
    }
    assert len(data_refs) == 1


@pytest.mark.parametrize("name", ["session_export.csv", "session_gps.csv", "session_export.vbo"])
def test_batch_generated_looking_genuine_sources_remain_inputs(tmp_path, name):
    _copy_fixture("aim_solo_sample.csv", tmp_path / "session.csv")
    fixture = "vbo_sample.vbo" if name.endswith(".vbo") else "pbbuddy_sample.csv"
    source = tmp_path / name
    _copy_fixture(fixture, source)
    before = source.read_bytes()
    result = _run_cli_in_process([str(tmp_path), "AUTO"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 converted, 0 skipped, 0 failed" in result.stdout
    assert source.read_bytes() == before
    assert str(source) in _classified_batch_files(tmp_path)


@pytest.mark.parametrize("auxiliary", ["csv", "vbo", "dlap"])
def test_batch_orphan_export_remains_input_without_live_original(tmp_path, auxiliary):
    source = tmp_path / "session.csv"
    _copy_fixture("aim_solo_sample.csv", source)
    first = _run_cli_in_process([str(source), "AUTO", f"--{auxiliary}"])
    assert first.returncode == 0, first.stdout + first.stderr
    source.unlink()
    export = tmp_path / ("session_export.csv" if auxiliary == "csv" else f"session.{auxiliary}")
    assert _classified_batch_files(tmp_path) == {str(export)}


@pytest.mark.parametrize("broken", ["missing_ld", "missing_ldx", "bad_ld", "bad_ldx", "cycle_ld", "dtd_ldx"])
def test_batch_malformed_companions_do_not_establish_export_ownership(tmp_path, broken):
    source = tmp_path / "session.csv"
    _copy_fixture("aim_solo_sample.csv", source)
    first = _run_cli_in_process([str(source), "AUTO", "--csv"])
    assert first.returncode == 0, first.stdout + first.stderr
    if broken.startswith("missing"):
        source.with_suffix(".ld" if broken == "missing_ld" else ".ldx").unlink()
    elif broken == "bad_ld":
        source.with_suffix(".ld").write_bytes(b"malformed LD")
    elif broken == "bad_ldx":
        source.with_suffix(".ldx").write_text("<not-ldx>", encoding="utf-8")
    elif broken == "dtd_ldx":
        source.with_suffix(".ldx").write_text(
            '<!DOCTYPE LDXFile [<!ENTITY x "data">]><LDXFile Version="1.6">&x;</LDXFile>',
            encoding="utf-8",
        )
    else:
        import struct

        from track_telemetry_converter.motec import MotecLog

        with source.with_suffix(".ld").open("r+b") as stream:
            stream.seek(MotecLog.HEADER_PTR + 4)
            stream.write(struct.pack("<I", MotecLog.HEADER_PTR))
    assert _classified_batch_files(tmp_path) == {str(source), str(tmp_path / "session_export.csv")}


@pytest.mark.parametrize("alias", ["hardlink", "symlink"])
@pytest.mark.parametrize("jobs", [1, 2])
def test_batch_generated_looking_source_aliases_are_never_filtered(tmp_path, alias, jobs):
    source = tmp_path / "session.csv"
    _copy_fixture("aim_solo_sample.csv", source)
    first = _run_cli_in_process([str(source), "AUTO", "--csv"])
    assert first.returncode == 0, first.stdout + first.stderr
    generated = tmp_path / "session_export.csv"
    other = tmp_path / "independent.csv"
    generated.rename(other)
    try:
        if alias == "hardlink":
            os.link(other, generated)
        else:
            generated.symlink_to(other)
    except OSError as exc:
        pytest.skip(f"cannot create {alias}: {exc}")
    before = {path: path.read_bytes() for path in (source, other, generated)}
    assert str(generated) in _classified_batch_files(tmp_path)
    result = _run_cli_in_process([str(tmp_path), "AUTO", "--csv", "--force", "--jobs", str(jobs)])
    assert result.returncode == 1, result.stdout + result.stderr
    assert "refusing to replace input file" in result.stdout
    for path, contents in before.items():
        assert path.read_bytes() == contents


def test_batch_different_stem_sources_do_not_claim_generated_looking_inputs(tmp_path):
    source = tmp_path / "session.csv"
    _copy_fixture("aim_solo_sample.csv", source)
    first = _run_cli_in_process([str(source), "AUTO", "--csv"])
    assert first.returncode == 0, first.stdout + first.stderr
    unrelated = tmp_path / "unrelated_export.csv"
    (tmp_path / "session_export.csv").rename(unrelated)
    assert _classified_batch_files(tmp_path) == {str(source), str(unrelated)}


def test_batch_acti_genuine_gps_named_source_is_not_filtered_by_gps_alone(tmp_path):
    import numpy as np
    from test_acti_align import _write_synthetic_ld

    from track_telemetry_converter._vendor.ldparser import ldData

    _write_synthetic_ld(str(tmp_path / "session.ld"))
    source = tmp_path / "session_gps.ld"
    parsed = ldData.fromfile(str(tmp_path / "session.ld"))
    from track_telemetry_converter.log import DataLog
    from track_telemetry_converter.motec import MotecLog

    log = DataLog()
    for channel in parsed.channs:
        log.add_channel(channel.name, channel.unit, float, 3)
        values = channel.data + 500.0 if channel.name == "Car Coord X" else channel.data
        log.channels[channel.name].set_samples(np.arange(channel.data_len) / channel.freq, values)
    # Genuine ACTI logs may already carry GPS. Keep unrelated coordinates.
    for name, value in (("GPS Latitude", 37.0), ("GPS Longitude", -122.0)):
        log.add_channel(name, "deg", float, 7)
        times = log.channels["Car Coord X"].timestamps
        log.channels[name].set_samples(times, np.full(len(times), value))
    motec = MotecLog()
    motec.initialize()
    motec.add_all_channels(log)
    motec.write(str(source))
    source.with_suffix(".ldx").write_text('<LDXFile Version="1.6" />', encoding="utf-8")
    assert _classified_batch_files(tmp_path, "ACTI") == {str(tmp_path / "session.ld"), str(source)}


def test_batch_companion_metadata_is_read_once_for_all_auxiliary_exports(tmp_path, monkeypatch):
    from collections import Counter

    from track_telemetry_converter._vendor.ldparser import ldChan, ldHead

    source = tmp_path / "session.csv"
    _copy_fixture("aim_solo_sample.csv", source)
    first = _run_cli_in_process([str(source), "AUTO", "--csv", "--vbo", "--dlap"])
    assert first.returncode == 0, first.stdout + first.stderr
    head_calls, channel_calls = Counter(), Counter()
    read_head, read_channel = ldHead.fromfile, ldChan.fromfile

    def count_head(stream):
        head_calls[stream.name] += 1
        return read_head(stream)

    def count_channel(path, pointer):
        channel_calls[(path, pointer)] += 1
        return read_channel(path, pointer)

    monkeypatch.setattr(ldHead, "fromfile", count_head)
    monkeypatch.setattr(ldChan, "fromfile", count_channel)
    assert _classified_batch_files(tmp_path) == {str(source)}
    assert head_calls == {str(source.with_suffix(".ld")): 1}
    assert channel_calls and max(channel_calls.values()) == 1


@pytest.mark.parametrize("change", ["empty", "header", "value", "short_row"])
def test_batch_csv_format_mismatch_stays_a_protected_input(tmp_path, change):
    source = tmp_path / "session.csv"
    _copy_fixture("aim_solo_sample.csv", source)
    first = _run_cli_in_process([str(source), "AUTO", "--csv"])
    assert first.returncode == 0, first.stdout + first.stderr
    export = tmp_path / "session_export.csv"
    lines = export.read_text(encoding="utf-8").splitlines()
    if change == "empty":
        lines = []
    elif change == "header":
        lines[0] = lines[0].replace("GPS Latitude", "Other Latitude")
    elif change == "value":
        values = lines[1].split(",")
        values[1] = "1000"
        lines[1] = ",".join(values)
    else:
        lines[1] = lines[1].rsplit(",", 1)[0]
    export.write_text("\n".join(lines), encoding="utf-8")
    assert _classified_batch_files(tmp_path) == {str(source), str(export)}


def test_batch_generated_looking_input_with_own_companions_is_not_claimed(tmp_path):
    source = tmp_path / "session.csv"
    _copy_fixture("aim_solo_sample.csv", source)
    first = _run_cli_in_process([str(source), "AUTO", "--csv"])
    assert first.returncode == 0, first.stdout + first.stderr
    independent = tmp_path / "session_export.csv"
    # Explicit single-file conversion establishes this otherwise ambiguous file
    # as an independent source with its own LD/LDX pair.
    second = _run_cli_in_process([str(independent), "AUTO"])
    assert second.returncode == 0, second.stdout + second.stderr
    assert _classified_batch_files(tmp_path) == {str(source), str(independent)}


def test_batch_unresolved_output_source_cycle_remains_protected(tmp_path):
    source = tmp_path / "source.csv"
    _copy_fixture("aim_solo_sample.csv", source)
    first = _run_cli_in_process([str(source), "AUTO", "--csv", "--dlap"])
    assert first.returncode == 0, first.stdout + first.stderr
    source.unlink()
    (tmp_path / "source_export.csv").rename(tmp_path / "source.csv")
    # With only converter-shaped CSV/DLAP and their shared pair left, neither
    # filename/content proves which is the original. Do not guess or overwrite.
    assert _classified_batch_files(tmp_path) == {str(source), str(source.with_suffix(".dlap"))}


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("log_type", ["VBO", "DLAP"])
def test_batch_native_format_export_suffix_reruns_do_not_reingest(tmp_path, jobs, force, log_type):
    for stem in ("session", "other"):
        if log_type == "VBO":
            _copy_fixture("vbo_sample.vbo", tmp_path / f"{stem}.vbo")
        else:
            seed = tmp_path.parent / f"{tmp_path.name}_{stem}.csv"
            _copy_fixture("aim_solo_sample.csv", seed)
            converted = _run_cli_in_process([
                str(seed), "AUTO", "--dlap", "--output", str(tmp_path / f"{stem}.ld"),
            ])
            assert converted.returncode == 0, converted.stdout + converted.stderr
    args = [str(tmp_path), "AUTO", f"--{log_type.lower()}", "--jobs", str(jobs)]
    first = _run_batch_ok(args + ["--force"])
    assert "2 converted, 0 skipped, 0 failed" in first.stdout
    _assert_batch_rerun(args, tmp_path, force)


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("force", [False, True])
def test_batch_acti_rerun_does_not_reingest_gps_exports(tmp_path, jobs, force):
    from test_acti_align import _write_synthetic_ld

    for stem in ("session", "other"):
        _write_synthetic_ld(str(tmp_path / f"{stem}.ld"))
    originals = {path: path.read_bytes() for path in tmp_path.iterdir()}
    args = [str(tmp_path), "ACTI", "--track", "laguna_seca", "--jobs", str(jobs)]
    first = _run_batch_ok(args)
    assert "2 converted, 0 skipped, 0 failed" in first.stdout
    _assert_batch_rerun(args, tmp_path, force, originals=originals)


def test_batch_auto_converts_mixed_formats():
    with tempfile.TemporaryDirectory() as tmp_dir:
        _copy_fixture("racechrono_sample.csv", os.path.join(tmp_dir, "a.csv"))
        _copy_fixture("ibt_sample.ibt", os.path.join(tmp_dir, "b.ibt"))
        _write_minimal_rcz(os.path.join(tmp_dir, "c.rcz"))

        result = _run_cli_in_process([tmp_dir, "AUTO"])
        assert result.returncode == 0, result.stdout + result.stderr
        assert "3 converted, 0 skipped, 0 failed" in result.stdout
        for stem in ("a", "b", "c"):
            assert os.path.isfile(os.path.join(tmp_dir, stem + ".ld"))
            assert os.path.isfile(os.path.join(tmp_dir, stem + ".ldx"))


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("force", [False, True])
def test_batch_output_dir_keeps_dotted_names_distinct(tmp_path, jobs, force):
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    for name in ("session.1", "session.2"):
        _copy_fixture("racechrono_sample.csv", source / f"{name}.csv")
    args = [str(source), "AUTO", "--output-dir", str(output), "--jobs", str(jobs)]
    if force:
        args.append("--force")
    result = _run_cli_in_process(args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 converted, 0 skipped, 0 failed" in result.stdout
    assert sorted(p.name for p in output.iterdir()) == [
        "session.1.ld", "session.1.ldx", "session.2.ld", "session.2.ldx",
    ]
    rerun = _run_cli_in_process(args)
    assert rerun.returncode == 0, rerun.stdout + rerun.stderr
    assert ("2 converted, 0 skipped" if force else "0 converted, 2 skipped") in rerun.stdout


@pytest.mark.parametrize("redirect", [False, True])
def test_batch_acti_dotted_output_preserves_gps_suffix(tmp_path, redirect):
    from argparse import Namespace

    from track_telemetry_converter.cli import _batch_output_override
    from track_telemetry_converter.conversion import _output_paths

    source = str(tmp_path / "session.1.ld")
    output_dir = str(tmp_path / "output") if redirect else None
    override = _batch_output_override(source, "ACTI", output_dir)
    actual, _, _ = _output_paths(Namespace(log=source), override)
    expected_dir = tmp_path / "output" if redirect else tmp_path
    assert actual == str(expected_dir / "session.1_gps.ld")


def test_dotted_rcz_stints_keep_distinct_names(tmp_path):
    source = tmp_path / "session.1.rcz"
    _write_root_multistint_rcz(source)
    result = _run_cli_in_process([str(source), "RCZ"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "session.1_stint0.ld").is_file()
    assert (tmp_path / "session.1_stint1.ld").is_file()
    assert not (tmp_path / "session.ld").exists()


def test_dotted_backup_name_keeps_selected_session_suffix(tmp_path):
    source = tmp_path / "backup.1.rcz"
    _write_backup_rcz(source)
    result = _run_cli_in_process([str(source), "RCZ", "--session", "session_20260101_1000"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "backup.1_session_20260101_1000.ld").is_file()
    assert not (tmp_path / "backup.ld").exists()


@pytest.mark.parametrize("force", [False, True])
def test_parallel_batch_flattened_identical_names_follow_serial_overwrite_rules(tmp_path, force):
    source, output = tmp_path / "source", tmp_path / "output"
    for folder, fixture in (("a", "racechrono_sample.csv"), ("b", "pbbuddy_sample.csv")):
        directory = source / folder
        directory.mkdir(parents=True)
        _copy_fixture(fixture, directory / "session.csv")
    args = [str(source), "AUTO", "--recursive", "--output-dir", str(output), "--jobs", "2"]
    if force:
        args.append("--force")
    result = _run_cli_in_process(args)
    assert result.returncode == 0, result.stdout + result.stderr
    expected = "2 converted, 0 skipped" if force else "1 converted, 1 skipped"
    assert expected in result.stdout
    assert "overlapping output" in result.stdout.lower()
    assert sorted(p.name for p in output.iterdir()) == ["session.ld", "session.ldx"]

    import numpy as np

    from track_telemetry_converter._vendor.ldparser import ldData

    expected_output = tmp_path / "expected.ld"
    winner = source / ("b" if force else "a") / "session.csv"
    control = _run_cli_in_process([str(winner), "AUTO", "--output", str(expected_output)])
    assert control.returncode == 0, control.stdout + control.stderr
    actual = ldData.fromfile(str(output / "session.ld")).channs
    expected_channels = ldData.fromfile(str(expected_output)).channs
    assert [channel.name for channel in actual] == [channel.name for channel in expected_channels]
    for channel, expected_channel in zip(actual, expected_channels, strict=True):
        np.testing.assert_array_equal(channel.data, expected_channel.data)


@pytest.mark.parametrize("count", [40, 400])
def test_batch_source_normalization_scales_linearly(tmp_path, monkeypatch, count):
    from collections import Counter

    inputs = set()
    for index in range(count):
        source = tmp_path / f"session{index}.csv"
        source.write_text("Time,Latitude,Longitude\n0,37,-122\n1,37,-122\n", encoding="utf-8")
        source.with_suffix(".ld").write_bytes(b"existing output")
        inputs.add(str(source))
    calls = Counter()
    realpath = os.path.realpath

    def counted_realpath(path, *args, **kwargs):
        if os.fspath(path) in inputs:
            calls[os.fspath(path)] += 1
        return realpath(path, *args, **kwargs)

    monkeypatch.setattr(os.path, "realpath", counted_realpath)
    result = _run_cli_in_process([str(tmp_path), "TRACKADDICT"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert f"0 converted, {count} skipped" in result.stdout
    assert sum(calls.values()) <= 3 * len(inputs)


def test_parallel_batch_sends_input_index_only_at_worker_initialization(tmp_path, monkeypatch):
    import concurrent.futures

    from track_telemetry_converter import cli

    for index in range(3):
        source = tmp_path / f"session{index}.csv"
        _copy_fixture("racechrono_sample.csv", source)
        source.with_suffix(".ld").write_bytes(b"existing output")
    initialized = []
    submitted = []
    monkeypatch.setattr(cli, "_batch_worker_sources", frozenset())
    monkeypatch.setattr(cli, "_batch_worker_file_ids", frozenset())

    class InlinePool:
        def __init__(self, *, max_workers, initializer, initargs):
            assert max_workers == 2
            initialized.append(initargs[0])
            initializer(*initargs)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def submit(self, worker, task):
            assert not hasattr(task[2], "_protected_sources")
            assert not hasattr(task[2], "_protected_file_ids")
            submitted.append(task[1])
            future = concurrent.futures.Future()
            future.set_result(worker(task))
            return future

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", InlinePool)
    result = _run_cli_in_process([str(tmp_path), "AUTO", "--jobs", "2"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "0 converted, 3 skipped" in result.stdout
    assert len(initialized) == 1 and len(initialized[0]) == 3
    assert isinstance(initialized[0], frozenset)
    assert len(submitted) == 3


def test_conversion_namespace_reuses_immutable_batch_protection():
    from track_telemetry_converter.conversion import (
        ConversionOptions,
        ConversionRequest,
        _namespace,
    )

    protected = frozenset({os.path.normcase(os.path.realpath("session.csv"))})
    options = ConversionOptions(_protected_sources=protected)
    assert _namespace(ConversionRequest("session.csv", options=options))._protected_sources is protected


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize("auxiliary", ["vbo", "csv"])
def test_batch_auxiliary_export_never_replaces_another_input(tmp_path, jobs, force, auxiliary):
    source = tmp_path / "session.csv"
    _copy_fixture("racechrono_sample.csv", source)
    if auxiliary == "vbo":
        other = tmp_path / "session.vbo"
        _copy_fixture("vbo_sample.vbo", other)
    else:
        # Different stems keep the worker-process path active with --jobs 2.
        other = tmp_path / "session_export.csv"
        _copy_fixture("pbbuddy_sample.csv", other)
    originals = {path: path.read_bytes() for path in (source, other)}
    args = [str(tmp_path), "AUTO", "--jobs", str(jobs), f"--{auxiliary}"]
    if force:
        args.append("--force")
    result = _run_cli_in_process(args)
    for path, contents in originals.items():
        assert path.read_bytes() == contents, f"batch replaced input {path.name}"
    assert result.returncode == 1, result.stdout + result.stderr
    assert "refusing to replace input file" in result.stdout
    assert "1 converted, 0 skipped, 1 failed" in result.stdout
    if auxiliary == "csv":
        assert not (tmp_path / "session.ld").exists()
        assert (tmp_path / "session_export.ld").is_file()


@pytest.mark.parametrize("jobs", [1, 2])
def test_batch_backup_session_all_accepts_output_dir(tmp_path, jobs):
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    _write_backup_rcz(source / "backup.rcz")
    args = [str(source), "AUTO", "--session", "all", "--output-dir", str(output),
            "--jobs", str(jobs)]
    expected = {
        f"{stem}.{suffix}"
        for stem in ("session_20260101_1000", "session_20260102_1100_stint0", "session_20260102_1100_stint1")
        for suffix in ("ld", "ldx")
    }
    for extra, summary in (([], "1 converted, 0 skipped"), ([], "0 converted, 1 skipped"),
                           (["--force"], "1 converted, 0 skipped")):
        result = _run_cli_in_process(args + extra)
        assert result.returncode == 0, result.stdout + result.stderr
        assert summary in result.stdout
        assert {path.name for path in output.iterdir()} == expected


@pytest.mark.parametrize("force", [False, True])
def test_parallel_backups_sharing_output_dir_follow_serial_rules(tmp_path, force):
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    for stem in ("first", "second"):
        _write_backup_rcz(source / f"{stem}.rcz")
    args = [str(source), "AUTO", "--session", "all", "--output-dir", str(output), "--jobs", "2"]
    if force:
        args.append("--force")
    result = _run_cli_in_process(args)
    assert result.returncode == 0, result.stdout + result.stderr
    expected = "2 converted, 0 skipped" if force else "1 converted, 1 skipped"
    assert expected in result.stdout
    assert "serial conversion within each conflict group" in result.stdout
    assert len(list(output.glob("*.ld"))) == 3


@pytest.mark.parametrize("force", [False, True])
def test_parallel_stint_fanout_collision_follows_serial_rules(tmp_path, force):
    _write_root_multistint_rcz(tmp_path / "multi.rcz")
    _copy_fixture("racechrono_sample.csv", tmp_path / "multi_stint0.csv")
    args = [str(tmp_path), "AUTO", "--jobs", "2"]
    if force:
        args.append("--force")
    result = _run_cli_in_process(args)
    assert result.returncode == 0, result.stdout + result.stderr
    assert ("2 converted, 0 skipped" if force else "1 converted, 1 skipped") in result.stdout
    assert "serial conversion within each conflict group" in result.stdout


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("backup", [False, True])
def test_batch_fanout_preserves_other_input_files(tmp_path, jobs, backup):
    source = tmp_path / "source"
    source.mkdir()
    archive = source / "multi.rcz"
    if backup:
        _write_backup_rcz(archive)
        other = source / "session_20260101_1000.vbo"
    else:
        _write_root_multistint_rcz(archive)
        other = source / "multi_stint0.vbo"
    _copy_fixture("vbo_sample.vbo", other)
    original = other.read_bytes()
    args = [str(source), "AUTO", "--output-dir", str(source), "--jobs", str(jobs),
            "--force", "--vbo"]
    if backup:
        args.extend(["--session", "all"])
    result = _run_cli_in_process(args)
    assert other.read_bytes() == original
    assert result.returncode == 1, result.stdout + result.stderr
    assert "refusing to replace input file" in result.stdout
    assert "1 converted, 0 skipped, 1 failed" in result.stdout
    if backup:
        # All backup destinations are checked before any session is written.
        assert not (source / "session_20260102_1100_stint0.ld").exists()


def test_batch_second_run_skips_existing_without_force():
    with tempfile.TemporaryDirectory() as tmp_dir:
        _copy_fixture("racechrono_sample.csv", os.path.join(tmp_dir, "a.csv"))

        first = _run_cli_in_process([tmp_dir, "AUTO"])
        assert first.returncode == 0, first.stdout + first.stderr

        second = _run_cli_in_process([tmp_dir, "AUTO"])
        assert second.returncode == 0, second.stdout + second.stderr
        assert "0 converted, 1 skipped, 0 failed" in second.stdout
        assert "already exists" in second.stdout


def test_batch_recursive_and_explicit_type_filter():
    with tempfile.TemporaryDirectory() as tmp_dir:
        sub_dir = os.path.join(tmp_dir, "sub")
        os.mkdir(sub_dir)
        _copy_fixture("racechrono_sample.csv", os.path.join(tmp_dir, "a.csv"))
        _copy_fixture("ibt_sample.ibt", os.path.join(sub_dir, "b.ibt"))

        flat = _run_cli_in_process([tmp_dir, "AUTO"])
        assert flat.returncode == 0, flat.stdout + flat.stderr
        assert "1 converted" in flat.stdout
        assert not os.path.exists(os.path.join(sub_dir, "b.ld"))

        filtered = _run_cli_in_process([tmp_dir, "IBT", "--recursive"])
        assert filtered.returncode == 0, filtered.stdout + filtered.stderr
        assert "1 converted" in filtered.stdout
        assert os.path.isfile(os.path.join(sub_dir, "b.ld"))


def test_batch_skips_backup_archive_without_session_all():
    with tempfile.TemporaryDirectory() as tmp_dir:
        _write_backup_rcz(os.path.join(tmp_dir, "backup.rcz"))
        _copy_fixture("racechrono_sample.csv", os.path.join(tmp_dir, "a.csv"))

        result = _run_cli_in_process([tmp_dir, "AUTO"])
        assert result.returncode == 0, result.stdout + result.stderr
        assert "1 converted, 1 skipped, 0 failed" in result.stdout
        assert "backup archive" in result.stdout
        assert os.path.isfile(os.path.join(tmp_dir, "a.ld"))


def test_batch_session_all_expands_backup_archive():
    with tempfile.TemporaryDirectory() as tmp_dir:
        _write_backup_rcz(os.path.join(tmp_dir, "backup.rcz"))

        result = _run_cli_in_process([tmp_dir, "AUTO", "--session", "all"])
        assert result.returncode == 0, result.stdout + result.stderr
        sessions_dir = os.path.join(tmp_dir, "backup_sessions")
        assert os.path.isfile(os.path.join(sessions_dir, "session_20260101_1000.ld"))
        assert os.path.isfile(os.path.join(sessions_dir, "session_20260102_1100_stint0.ld"))
        assert os.path.isfile(os.path.join(sessions_dir, "session_20260102_1100_stint1.ld"))


def test_batch_rejects_single_file_options():
    with tempfile.TemporaryDirectory() as tmp_dir:
        _copy_fixture("racechrono_sample.csv", os.path.join(tmp_dir, "a.csv"))

        for extra in (["--output", "out.ld"], ["--session", "session_1"],
                      ["--stint", "0"], ["--lap", "1"], ["--list-sessions"]):
            result = _run_cli_in_process([tmp_dir, "AUTO"] + extra)
            assert result.returncode != 0, extra
            assert "ERROR" in result.stdout


def test_batch_empty_directory_errors():
    with tempfile.TemporaryDirectory() as tmp_dir:
        result = _run_cli_in_process([tmp_dir, "AUTO"])
        assert result.returncode != 0
        assert "No convertible logs" in result.stdout


def test_batch_exclude_dir_skips_ignored_subtree():
    with tempfile.TemporaryDirectory() as tmp_dir:
        ignored = os.path.join(tmp_dir, "ignore")
        os.mkdir(ignored)
        _copy_fixture("racechrono_sample.csv", os.path.join(tmp_dir, "a.csv"))
        _copy_fixture("racechrono_sample.csv", os.path.join(ignored, "b.csv"))

        result = _run_cli_in_process([tmp_dir, "AUTO", "--recursive", "--exclude-dir", "ignore"])
        assert result.returncode == 0, result.stdout + result.stderr
        assert "1 converted, 0 skipped, 0 failed" in result.stdout
        assert os.path.isfile(os.path.join(tmp_dir, "a.ld"))
        assert not os.path.exists(os.path.join(ignored, "b.ld"))
        assert "ignore" not in result.stdout


@pytest.mark.parametrize("relative_path", [False, True])
def test_batch_recursive_scan_never_enters_excluded_dirs(tmp_path, monkeypatch, relative_path):
    from track_telemetry_converter.cli import _batch_collect_files

    root = tmp_path / "Archive"  # The scan root matches the name exclusion.
    event = root / "event"
    by_name = event / root.name
    by_path = event / "Practice"
    sibling = event / "Practice-old"
    same_name_elsewhere = root / by_path.name
    for directory in (by_name, by_path, sibling, same_name_elsewhere):
        directory.mkdir(parents=True)
        (directory / "lap.csv").touch()
    (root / "root.csv").touch()
    (by_path / "notes.txt").touch()

    monkeypatch.chdir(tmp_path)  # Relative exclusions resolve from cwd, not the scan root.
    path_arg = by_path.relative_to(tmp_path).as_posix() if relative_path else os.path.normcase(str(by_path))
    exclusions = [os.path.normcase(root.name), path_arg]
    visited = set()
    real_scandir = os.scandir

    def record_scandir(path):
        visited.add(Path(path))
        return real_scandir(path)

    monkeypatch.setattr(os, "scandir", record_scandir)
    gathered = _batch_collect_files(str(root), (".csv",), True, exclusions)

    assert visited == {root, event, sibling, same_name_elsewhere}
    expected = sorted(str(p) for p in (root / "root.csv", sibling / "lap.csv", same_name_elsewhere / "lap.csv"))
    assert gathered is not None
    candidates, files = gathered
    assert sorted(candidates) == files == expected


@pytest.mark.parametrize("recursive", [False, True])
def test_batch_explicit_root_exclusion_still_scans_root(tmp_path, recursive):
    from track_telemetry_converter.cli import _batch_collect_files

    (tmp_path / "root.csv").touch()
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "lap.csv").touch()

    gathered = _batch_collect_files(str(tmp_path), (".csv",), recursive, [str(tmp_path)])

    assert gathered is not None
    expected = [str(tmp_path / "root.csv")]
    if recursive:
        expected.append(str(sub / "lap.csv"))
    assert gathered[1] == expected


def test_auto_whitelist_matches_shared_constant():
    from track_telemetry_converter.cli import _BATCH_AUTO_EXTENSIONS
    from track_telemetry_converter.parsers import SUPPORTED_INPUT_EXTENSIONS

    assert set(_BATCH_AUTO_EXTENSIONS) == set(SUPPORTED_INPUT_EXTENSIONS)
    # Spot-check: convertible formats in, video/outputs/sidecars out.
    for ext in (".rcz", ".csv", ".vbo", ".dlap", ".ibt",
                ".xrk", ".xrz", ".fit", ".log", ".can", ".trc", ".asc"):
        assert ext in SUPPORTED_INPUT_EXTENSIONS
    for ext in (".mp4", ".mkv", ".webm", ".ld", ".ldx", ".dbc",
                ".yaml", ".txt", ".png", ""):
        assert ext not in SUPPORTED_INPUT_EXTENSIONS


def test_batch_auto_skips_video_and_unrelated_files():
    with tempfile.TemporaryDirectory() as tmp_dir:
        _copy_fixture("racechrono_sample.csv", os.path.join(tmp_dir, "a.csv"))
        for name, content in (("clip.mp4", b"\x00\x00\x00 ftyp"),
                              ("clip.mkv", b"\x1a\x45\xdf\xa3"),
                              ("notes.txt", b"hello"),
                              ("job.yaml", b"key: value")):
            with open(os.path.join(tmp_dir, name), "wb") as handle:
                handle.write(content)

        result = _run_cli_in_process([tmp_dir, "AUTO"])
        assert result.returncode == 0, result.stdout + result.stderr
        assert "1 converted, 4 skipped, 0 failed" in result.stdout
        assert "unsupported extension" in result.stdout
        assert os.path.isfile(os.path.join(tmp_dir, "a.ld"))


def test_batch_help_lists_whitelisted_extensions():
    from track_telemetry_converter.cli import build_parser

    help_text = build_parser().format_help()
    assert ".rcz" in help_text
    assert ".mp4" not in help_text


def _write_root_multistint_rcz(path):
    """Flatten the two-stint second session from the nested-backup fixture."""
    backup = path.with_name("nested_backup_fixture.rcz")
    _write_backup_rcz(backup)
    session_prefix = "sessions/session_20260102_1100/"
    with zipfile.ZipFile(backup, "r") as source:
        entries = [
            (item.filename[len(session_prefix):], source.read(item.filename))
            for item in source.infolist()
            if item.filename.startswith(session_prefix)
        ]
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, contents in entries:
            archive.writestr(name, contents)
    backup.unlink()


@pytest.mark.parametrize("jobs", [1, 2])
def test_batch_backup_session_all_second_run_is_skipped(tmp_path, jobs):
    _write_backup_rcz(tmp_path / "backup.rcz")

    first = _run_cli_in_process(
        [str(tmp_path), "AUTO", "--session", "all", "--jobs", str(jobs)],
    )
    assert first.returncode == 0, first.stdout + first.stderr
    assert "1 converted, 0 skipped, 0 failed" in first.stdout

    second = _run_cli_in_process(
        [str(tmp_path), "AUTO", "--session", "all", "--jobs", str(jobs)],
    )
    assert second.returncode == 0, second.stdout + second.stderr
    assert "0 converted, 1 skipped, 0 failed" in second.stdout


@pytest.mark.parametrize("jobs", [1, 2])
def test_batch_root_multistint_second_run_is_skipped(tmp_path, jobs):
    source = tmp_path / "multi_stint.rcz"
    _write_root_multistint_rcz(source)

    first = _run_cli_in_process([str(tmp_path), "AUTO", "--jobs", str(jobs)])
    assert first.returncode == 0, first.stdout + first.stderr
    assert "1 converted, 0 skipped, 0 failed" in first.stdout
    assert (tmp_path / "multi_stint_stint0.ld").is_file()
    assert (tmp_path / "multi_stint_stint1.ld").is_file()

    second = _run_cli_in_process([str(tmp_path), "AUTO", "--jobs", str(jobs)])
    assert second.returncode == 0, second.stdout + second.stderr
    assert "0 converted, 1 skipped, 0 failed" in second.stdout


def test_batch_parallel_vbo_custom_channel_spec_is_picklable(tmp_path):
    for stem in ("first", "second"):
        _copy_fixture("racechrono_sample.csv", tmp_path / f"{stem}.csv")

    result = _run_cli_in_process(
        [
            str(tmp_path), "AUTO", "--jobs", "2", "--vbo",
            "--vbo-columns", "MyRPM=Engine RPM",
        ],
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "2 converted, 0 skipped, 0 failed" in result.stdout
    for stem in ("first", "second"):
        vbo = tmp_path / f"{stem}.vbo"
        assert vbo.is_file()
        assert "MyRPM" in vbo.read_text(encoding="utf-8")
