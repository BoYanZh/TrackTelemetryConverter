"""CLI validation and compatibility behavior at the conversion boundary."""

import shutil
from pathlib import Path

import pytest
from conftest import EXAMPLES, _import_or_skip, _run_cli_in_process, _write_backup_rcz

from track_telemetry_converter.cli import build_parser, process_one_file


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--frequency", "0"], "must be positive"),
        (["--frequency", "fast"], "Invalid --frequency"),
        (["--gear-ratio-thresholds", "not,numbers"], "comma-separated numbers"),
        (["--gear-ratio-thresholds", "6,5,4,4,2,1"], "six strictly descending"),
        (["--gear-ratio-thresholds", "2,1"], "six strictly descending"),
        (["--debug-report", "unused.json"], "requires --inspect"),
    ],
)
def test_cli_rejects_invalid_options_before_opening_input(tmp_path, flags, message):
    result = _run_cli_in_process([str(tmp_path / "absent.csv"), "CSV", *flags])
    assert result.returncode != 0
    assert message in result.stdout + result.stderr
    assert not list(tmp_path.iterdir())


def test_compatibility_helper_applies_session_stint_and_output_overrides(tmp_path):
    backup = tmp_path / "backup.rcz"
    _write_backup_rcz(backup)
    args = build_parser().parse_args([str(backup), "RCZ"])
    output = tmp_path / "selected.ld"
    overrides = {"session_override": "session_20260102_1100", "stint_override": "1", "output_override": str(output)}
    paths = process_one_file(args, **overrides)
    assert set(paths) == {str(output), str(output.with_suffix(".ldx"))}
    assert all(Path(path).is_file() for path in paths)
    with pytest.raises(FileExistsError, match="already exists"):
        process_one_file(args, **overrides)
    with pytest.raises(ValueError, match="Unknown RCZ session"):
        process_one_file(args, session_override="missing-id")
    assert args.session is None and args.stint == "all" and args.output is None


def test_cli_requires_dbc_and_refuses_to_export_can_without_gps(tmp_path):
    _import_or_skip("cantools")
    source = tmp_path / "drive.log"
    source.write_text(
        "not a frame\n(1700000000.0) can0 0D1#00000A00\n(1700000001.0) can0 0D1#00001400\n",
        encoding="ascii",
    )
    dbc = Path(EXAMPLES) / "sample_can_spec.dbc"
    output = tmp_path / "drive.ld"
    args = [str(source), "CAN", "--output", str(output)]
    missing = _run_cli_in_process(args)
    assert missing.returncode == 1 and "DBC file" in missing.stdout
    assert not output.exists()
    decoded = _run_cli_in_process([*args, "--dbc", str(dbc), "--frequency", "10"])
    # BRAKE and SPEED decode, but this DBC has no position channels: the
    # exporter must report the GPS guard rather than create an unusable LD.
    assert decoded.returncode == 1
    assert "No usable GPS position" in decoded.stdout
    assert not output.exists() and not output.with_suffix(".ldx").exists()


def test_batch_keeps_valid_result_and_reports_corrupt_rcz_and_skipped_can(tmp_path):
    shutil.copyfile(Path(EXAMPLES) / "racechrono_sample.csv", tmp_path / "good.csv")
    (tmp_path / "broken.rcz").write_bytes(b"not a zip")
    (tmp_path / "no-database.can").write_text("", encoding="ascii")
    dest = tmp_path / "output"
    result = _run_cli_in_process([str(tmp_path), "AUTO", "--output-dir", str(dest)])
    assert result.returncode == 1
    assert "Failed to inspect RCZ" in result.stdout
    assert "CAN log requires --dbc" in result.stdout
    assert "1 converted, 1 skipped, 1 failed" in result.stdout
    assert {p.name for p in dest.iterdir()} == {"good.ld", "good.ldx"}


@pytest.mark.parametrize(
    ("contents", "message"),
    [(None, "does not exist"), ("{", "Invalid anchor file"), ("[]", "must contain a JSON object")],
)
def test_invalid_acti_anchor_stops_before_writing_outputs(tmp_path, contents, message):
    anchor = tmp_path / "profile.json"
    if contents is not None:
        anchor.write_text(contents, encoding="utf-8")
    source = tmp_path / "sim.ld"
    source.write_bytes(b"not read before profile validation")
    output = tmp_path / "new.ld"
    result = _run_cli_in_process([str(source), "ACTI", "--track", "custom", "--anchor", str(anchor), "--output", str(output)])
    assert result.returncode == 1
    assert message in result.stdout
    assert not output.exists() and not output.with_suffix(".ldx").exists()
