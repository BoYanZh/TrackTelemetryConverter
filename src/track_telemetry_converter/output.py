"""Verified, recoverable output helpers for MoTeC files."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET

import numpy as np

from ._vendor.ldparser import ldData
from .exporters.ldx_exporter import _timing_for_export


def _file_identity(path):
    """A filesystem identity key for existing files, including hardlink aliases."""
    try:
        info = os.stat(path)
    except FileNotFoundError:
        return None
    return (info.st_dev, info.st_ino) if info.st_ino else None


def ensure_output_targets(targets, force=False, source_path=None, protected_sources=(), protected_file_ids=()):
    """Reject input replacement and existing outputs.

    ``protected_sources`` and ``protected_file_ids`` are the batch's immutable
    path-key and file-identity indexes. Reuse them instead of scanning all inputs
    per file; identity checks also prevent writes through hardlink aliases.
    """
    source = os.path.normcase(os.path.realpath(source_path)) if source_path else None
    source_id = _file_identity(source_path) if source_path else None
    normalized = [os.path.abspath(path) for path in targets]
    if len(normalized) != len(set(os.path.normcase(path) for path in normalized)):
        raise ValueError("multiple requested outputs resolve to the same file")
    for path in normalized:
        key = os.path.normcase(os.path.realpath(path))
        identity = _file_identity(path)
        if (key == source or key in protected_sources
                or identity is not None and (identity == source_id or identity in protected_file_ids)):
            raise ValueError(
                f"refusing to replace input file: {path}; choose a different --output",
            )
        if os.path.exists(path) and not force:
            raise FileExistsError(f"output already exists: {path}; pass --force to replace it")


def verify_motec_pair(ld_path, ldx_path, expected_channels):
    """Read generated files back and verify binary/XML structure and data."""
    parsed = ldData.fromfile(ld_path)
    if len(parsed.channs) != len(expected_channels):
        raise RuntimeError(
            f"MoTeC verification failed: expected {len(expected_channels)} channels, "
            f"found {len(parsed.channs)}",
        )

    for expected, actual in zip(expected_channels, parsed.channs, strict=False):
        if actual.name.strip() != expected.name.strip():
            raise RuntimeError(
                f"MoTeC verification failed: channel {expected.name!r} read back as "
                f"{actual.name!r}",
            )
        actual_values = np.asarray(actual.data)
        expected_values = np.asarray(expected._data)
        if len(actual_values) != len(expected_values):
            raise RuntimeError(
                f"MoTeC verification failed: channel {actual.name!r} has "
                f"{len(actual_values)} samples, expected {len(expected_values)}",
            )
        if actual.freq != expected.freq:
            raise RuntimeError(
                f"MoTeC verification failed: channel {actual.name!r} frequency "
                f"{actual.freq} != {expected.freq}",
            )
        if not np.array_equal(actual_values, expected_values, equal_nan=True):
            raise RuntimeError(
                f"MoTeC verification failed: channel {actual.name!r} data changed on write",
            )

    root = ET.parse(ldx_path).getroot()  # noqa: S314 - verifies our own just-written file
    if root.tag != "LDXFile":
        raise RuntimeError(f"LDX verification failed: unexpected root element {root.tag!r}")
    for marker_group in root.findall(".//MarkerGroup"):
        times = [float(marker.get("Time", "0")) for marker in marker_group.findall("Marker")]
        if any(not math.isfinite(value) for value in times):
            raise RuntimeError("LDX verification failed: marker time is not finite")
        if times != sorted(times):
            raise RuntimeError("LDX verification failed: marker times are not sorted")
    for lap in root.findall(".//Lap"):
        duration = float(lap.get("Time", "0"))
        if not math.isfinite(duration) or duration <= 0:
            raise RuntimeError("LDX verification failed: lap duration must be positive")


def _temporary_path(target, suffix):
    directory = os.path.dirname(os.path.abspath(target)) or os.getcwd()
    handle, path = tempfile.mkstemp(prefix=".motec_", suffix=suffix, dir=directory)
    os.close(handle)
    return path


def _replace_with_retry(staged, target, attempts=5, delay=0.2):
    """os.replace with short retries on transient lock failures.

    Parallel batch workers can commit the same outputs (e.g. a .xrk/.xrz
    twin pair shares one basename), and antivirus/indexers briefly lock
    fresh files on Windows -- both surface as PermissionError in a window
    far shorter than a human-held i2 lock. Retries ride out the transient
    case; a genuinely held file still fails after the last attempt.
    """
    for attempt in range(attempts):
        try:
            os.replace(staged, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)


def _commit_files(pairs):
    """Replace verified files and restore previous targets if a replace fails."""
    backups = {}
    committed = []
    try:
        for _, target in pairs:
            if os.path.exists(target):
                backup = _temporary_path(target, ".backup")
                shutil.copy2(target, backup)
                backups[target] = backup

        for staged, target in pairs:
            _replace_with_retry(staged, target)
            committed.append(target)
    except Exception:
        for target in reversed(committed):
            backup = backups.get(target)
            if backup and os.path.exists(backup):
                os.replace(backup, target)
                backups.pop(target, None)
            elif os.path.exists(target):
                os.remove(target)
        raise
    finally:
        for backup in backups.values():
            if os.path.exists(backup):
                os.remove(backup)


def atomic_write_auxiliary(writer, target, *args, **kwargs):
    """Publish one completed auxiliary export without writing through aliases.

    Replacing the directory entry, rather than truncating its current inode,
    keeps distinct hardlinked destinations independent and preserves old bytes
    when an exporter fails or reports that it has no usable data.
    """
    staged = _temporary_path(target, ".export.tmp")
    try:
        if not writer(staged, *args, **kwargs):
            return False
        _replace_with_retry(staged, target)
        return True
    finally:
        if os.path.exists(staged):
            os.remove(staged)


def atomic_write_motec_pair(motec_log, data_log, ld_path, ldx_path):
    """Write, read back, then atomically replace each final MoTeC output."""
    temp_ld = _temporary_path(ld_path, ".ld.tmp")
    temp_ldx = _temporary_path(ldx_path, ".ldx.tmp")
    try:
        motec_log.write(temp_ld)
        timing = _timing_for_export(
            getattr(data_log, "laps_info", None),
            data_log.detect_beacons(),
            data_log.start(),
            data_log.end(),
        )
        motec_log.write_ldx(temp_ldx, timing)
        verify_motec_pair(temp_ld, temp_ldx, motec_log.ld_channels)
        _commit_files(((temp_ld, ld_path), (temp_ldx, ldx_path)))
    finally:
        for path in (temp_ld, temp_ldx):
            if os.path.exists(path):
                os.remove(path)
