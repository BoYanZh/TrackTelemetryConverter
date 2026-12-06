"""Output guards must protect file identity, not only pathname spellings."""

import os
import shutil

import pytest
from conftest import EXAMPLES, _run_cli_in_process

from track_telemetry_converter.output import ensure_output_targets


@pytest.mark.parametrize("force", [False, True])
def test_output_guard_rejects_hardlink_to_source(tmp_path, force):
    source, target = tmp_path / "source.csv", tmp_path / "alias.csv"
    source.write_bytes(b"original telemetry")
    os.link(source, target)
    with pytest.raises(ValueError, match="refusing to replace input file"):
        ensure_output_targets([target], force=force, source_path=source)
    assert source.read_bytes() == target.read_bytes() == b"original telemetry"


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("other_input", [False, True])
@pytest.mark.parametrize("auxiliary", ["csv", "vbo", "dlap"])
def test_batch_auxiliary_hardlink_preserves_all_inputs(tmp_path, jobs, other_input, auxiliary):
    source_dir, output_dir = tmp_path / "source", tmp_path / "output"
    source_dir.mkdir()
    output_dir.mkdir()
    source = source_dir / "session.csv"
    shutil.copy(os.path.join(EXAMPLES, "racechrono_sample.csv"), source)
    victim = source
    if other_input:
        victim = source_dir / "another.csv"
        shutil.copy(os.path.join(EXAMPLES, "pbbuddy_sample.csv"), victim)
    alias = output_dir / f"session.{auxiliary}"
    os.link(victim, alias)
    originals = {path: path.read_bytes() for path in {source, victim}}
    result = _run_cli_in_process([
        str(source_dir), "AUTO", "--output-dir", str(output_dir), f"--{auxiliary}", "--force", "--jobs", str(jobs),
    ])
    for path, contents in originals.items():
        assert path.read_bytes() == contents, f"output changed input {path} through hardlink"
    assert alias.read_bytes() == originals[victim]
    assert result.returncode == 1, result.stdout + result.stderr
    assert "refusing to replace input file" in result.stdout
    assert not (output_dir / "session.ld").exists()
    assert not (output_dir / "session.ldx").exists()


@pytest.mark.parametrize("jobs", [1, 2])
@pytest.mark.parametrize("auxiliary", ["csv", "vbo", "dlap", "gpx", "kml"])
def test_linked_auxiliary_outputs_become_independent_files(tmp_path, jobs, auxiliary):
    source_dir, output_dir, control_dir = (tmp_path / name for name in ("source", "output", "control"))
    for directory in (source_dir, output_dir, control_dir):
        directory.mkdir()
    sources = {"a": "racechrono_sample.csv", "b": "pbbuddy_sample.csv"}
    options = [f"--{auxiliary}", "--frequency", "100"]
    for stem, fixture in sources.items():
        source = source_dir / f"{stem}.csv"
        shutil.copy(os.path.join(EXAMPLES, fixture), source)
        control = _run_cli_in_process([
            str(source), "AUTO", "--output", str(control_dir / f"{stem}.ld"), *options,
        ])
        assert control.returncode == 0, control.stdout + control.stderr
    first, second = (output_dir / f"{stem}.{auxiliary}" for stem in sources)
    first.write_bytes(b"old shared output")
    os.link(first, second)
    original_inputs = {path: path.read_bytes() for path in source_dir.iterdir()}
    result = _run_cli_in_process([
        str(source_dir), "AUTO", "--output-dir", str(output_dir), *options, "--force", "--jobs", str(jobs),
    ])
    assert result.returncode == 0, result.stdout + result.stderr
    assert not os.path.samefile(first, second), "exports still share one writable inode"
    for source, contents in original_inputs.items():
        assert source.read_bytes() == contents
    for stem in sources:
        actual, expected = (directory / f"{stem}.{auxiliary}" for directory in (output_dir, control_dir))
        if auxiliary == "dlap":
            # ZIP member creation timestamps need not match between conversions.
            from track_telemetry_converter.log import DataLog

            logs = [DataLog(), DataLog()]
            for log, path in zip(logs, (actual, expected), strict=True):
                log.from_dlap_log(str(path))
            assert logs[0].channels.keys() == logs[1].channels.keys()
            for name in logs[0].channels:
                for field in ("timestamps", "values"):
                    assert getattr(logs[0].channels[name], field) == pytest.approx(
                        getattr(logs[1].channels[name], field), nan_ok=True,
                    )
        else:
            assert actual.read_bytes() == expected.read_bytes()
    assert not list(output_dir.glob(".motec_*"))
