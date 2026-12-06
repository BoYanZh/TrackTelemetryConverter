"""PB Buddy sample and metadata parity for sparse and malformed CSV rows."""

import numpy as np

from track_telemetry_converter.log import DataLog


def test_pbbuddy_preserves_column_order_and_valid_row_prefixes():
    log = DataLog()
    log.from_pbbuddy_log([
        "Track name,Test Circuit",
        "Time,GPS Speed,Lap Count,Lap,Brake Temp,Unused",
        "sec,m/s,count,count,C,psi",
        "2,10,3,4,410,bad",
        "2,5,4,bad,999,20",  # keep the valid columns before the bad cell
        "1,15,5,6,420,bad",  # timestamps need not be monotonic
        "0,99,9,9,999",  # too few columns: skip the whole row
        "bad,99,9,9,999,20",
    ])

    assert log.metadata["venue_name"] == "Test Circuit"
    expected = {
        "Time": ("s", 3, [2, 2, 1], [2, 2, 1]),
        "Ground Speed": ("km/h", 5, [2, 2, 1], [36, 18, 54]),
        # Two source columns mapped to the same channel interleave in input order.
        "Lap Number": ("", 0, [2, 2, 2, 1, 1], [3, 4, 4, 5, 6]),
        "Brake Temp": ("C", 3, [2, 1], [410, 420]),
        "Unused": ("psi", 3, [], []),
    }
    assert list(log.channels) == list(expected)
    for name, (unit, decimals, timestamps, values) in expected.items():
        ch = log.channels[name]
        assert (ch.name, ch.units, ch.decimals, ch.data_type) == (name, unit, decimals, float)
        np.testing.assert_array_equal(ch.timestamps, timestamps)
        np.testing.assert_array_equal(ch.values, values)
