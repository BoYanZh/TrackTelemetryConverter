"""Tests for CAN log format with DBC."""

import os

import numpy as np
import pytest
from conftest import EXAMPLES, _dedup_channels, _import_or_skip, _read_lines

from track_telemetry_converter.log import DataLog


def test_can_smoke():
    cantools = _import_or_skip("cantools")

    log = DataLog()
    dbc_path = os.path.join(EXAMPLES, "sample_can_spec.dbc")
    can_db = cantools.database.load_file(dbc_path)
    log.from_can_log(_read_lines("can_sample.log"), can_db)
    assert len(log.channels) >= 1, f"Too few channels: {len(log.channels)}"
    assert log.duration() > 0
    _dedup_channels(log)


def test_can_sparse_signals_preserve_frame_order_and_metadata():
    cantools = _import_or_skip("cantools")
    db = cantools.database.load_file(os.path.join(EXAMPLES, "sample_can_spec.dbc"))
    log = DataLog()
    log.from_can_log([
        "(2.5) can0 0D0#0A000A0000000504",
        "(2.5) can0 141#0000000000000300",
        "bad line",
        "(2.5) can0 0D0#zz",
        "(2.5) can0 7FF#AB",
        "(2.5) can0 0D0#F6FF00000000FBFC",
        "(1.0) can0 0D0#0000000000000000",
    ], db)

    expected = {
        "STEER_ANGLE": ("deg", 3, [2.5, 2.5, 1.0], [1, -1, 0]),
        "GYRO_YAW": ("rad/s", 3, [2.5, 2.5, 1.0], [0.05, 0, 0]),
        "ACCEL_LAT": ("m/s/s", 7, [2.5, 2.5, 1.0], [1, -1, 0]),
        "ACCEL_LONG": ("m/s/s", 7, [2.5, 2.5, 1.0], [0.6, -0.6, 0]),
        "GEAR": ("None", 3, [2.5], [3]),
    }
    assert list(log.channels) == list(expected)
    for name, (unit, decimals, timestamps, values) in expected.items():
        ch = log.channels[name]
        assert (ch.name, ch.units, ch.decimals, ch.data_type) == (name, unit, decimals, float)
        np.testing.assert_array_equal(ch.timestamps, timestamps)
        np.testing.assert_array_equal(ch.values, values)


def test_can_short_payload_preserves_preceding_samples():
    cantools = _import_or_skip("cantools")
    db = cantools.database.load_file(os.path.join(EXAMPLES, "sample_can_spec.dbc"))
    log = DataLog()
    with pytest.raises(cantools.database.DecodeError):
        log.from_can_log(["(1) can0 141#0000000000000300", "(2) can0 141#00"], db)
    np.testing.assert_array_equal(log.channels["GEAR"].timestamps, [1])
    np.testing.assert_array_equal(log.channels["GEAR"].values, [3])


def test_can_resample():
    cantools = _import_or_skip("cantools")

    log = DataLog()
    dbc_path = os.path.join(EXAMPLES, "sample_can_spec.dbc")
    can_db = cantools.database.load_file(dbc_path)
    log.from_can_log(_read_lines("can_sample.log"), can_db)
    log.resample(20)
    assert log.duration() > 0
