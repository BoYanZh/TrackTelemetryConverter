"""Output verification rejects corruption and rolls back a partially committed pair."""

from types import SimpleNamespace

import numpy as np
import pytest

from track_telemetry_converter import output


def test_duplicate_output_targets_are_rejected_even_with_force(tmp_path):
    target = tmp_path / "session.ld"
    with pytest.raises(ValueError, match="same file"):
        output.ensure_output_targets([target, tmp_path / "." / "session.ld"], force=True)
    assert not target.exists()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"name": "RPM"}, "read back as"),
        ({"data": np.array([1])}, "samples, expected"),
        ({"freq": 20}, "frequency"),
        ({"data": np.array([1, 3])}, "data changed"),
    ],
)
def test_verification_rejects_changed_channel_payload(tmp_path, monkeypatch, change, message):
    expected = SimpleNamespace(name="Speed", freq=10, _data=np.array([1, 2]))
    fields = {"name": "Speed", "freq": 10, "data": np.array([1, 2])}
    fields.update(change)
    monkeypatch.setattr(output.ldData, "fromfile", lambda _: SimpleNamespace(channs=[SimpleNamespace(**fields)]))
    with pytest.raises(RuntimeError, match=message):
        output.verify_motec_pair("unused.ld", str(tmp_path / "unused.ldx"), [expected])


def test_verification_rejects_missing_channels(monkeypatch):
    monkeypatch.setattr(output.ldData, "fromfile", lambda _: SimpleNamespace(channs=[]))
    with pytest.raises(RuntimeError, match="expected 1 channels, found 0"):
        output.verify_motec_pair("unused.ld", "unused.ldx", [object()])


@pytest.mark.parametrize(
    ("xml", "message"),
    [
        ("<Other/>", "unexpected root"),
        ('<LDXFile><MarkerGroup><Marker Time="nan"/></MarkerGroup></LDXFile>', "not finite"),
        ('<LDXFile><MarkerGroup><Marker Time="2"/><Marker Time="1"/></MarkerGroup></LDXFile>', "not sorted"),
        ('<LDXFile><Lap Time="0"/></LDXFile>', "duration must be positive"),
        ('<LDXFile><Lap Time="-1"/></LDXFile>', "duration must be positive"),
        ('<LDXFile><Lap Time="inf"/></LDXFile>', "duration must be positive"),
    ],
)
def test_verification_rejects_invalid_ldx(tmp_path, monkeypatch, xml, message):
    ldx = tmp_path / "session.ldx"
    ldx.write_text(xml, encoding="utf-8")
    monkeypatch.setattr(output.ldData, "fromfile", lambda _: SimpleNamespace(channs=[]))
    with pytest.raises(RuntimeError, match=message):
        output.verify_motec_pair("unused.ld", str(ldx), [])


@pytest.mark.parametrize("existing", [False, True])
def test_pair_commit_rolls_back_first_target_when_second_replace_fails(tmp_path, monkeypatch, existing):
    staged = [tmp_path / "first.tmp", tmp_path / "second.tmp"]
    targets = [tmp_path / "first.ld", tmp_path / "second.ldx"]
    for path in staged:
        path.write_bytes(b"new")
    if existing:
        for path in targets:
            path.write_bytes(b"old")
    real_replace = output.os.replace

    def fail_second(source, target):
        if target == str(targets[1]):
            raise PermissionError("second target locked")
        real_replace(source, target)

    monkeypatch.setattr(output.os, "replace", fail_second)
    monkeypatch.setattr(output.time, "sleep", lambda _: None)
    with pytest.raises(PermissionError, match="second target locked"):
        output._commit_files(tuple((str(src), str(dst)) for src, dst in zip(staged, targets, strict=True)))
    for target in targets:
        if existing:
            assert target.read_bytes() == b"old"
        else:
            assert not target.exists()
    assert staged[1].read_bytes() == b"new"
    assert not list(tmp_path.glob(".motec_*"))
