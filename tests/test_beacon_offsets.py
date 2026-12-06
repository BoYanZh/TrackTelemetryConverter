"""Beacon start/end gates must be independent of the native clock origin."""

import numpy as np
import pytest

from track_telemetry_converter.log import DataLog


def _crossing_log(offset, crossing=20.0, *, resample=True):
    log = DataLog()
    log.from_trackaddict_log([
        "# End Point: 37, -122 @ 0\n",
        '"Time","Latitude","Longitude","Speed (Km/h)","Heading"\n',
        f"{offset},36.999,-122,60,0\n",
        f"{offset + crossing},37,-122,60,0\n",
        f"{offset + 40},37.001,-122,60,0\n",
    ])
    if resample:
        log.resample(10)
    return log


@pytest.mark.parametrize("offset", [0.0, 100.0, -100.0, -2_000.0, 1_700_000_000.0])
def test_beacon_crossing_is_invariant_under_session_clock_shift(offset):
    beacons = _crossing_log(offset).detect_beacons()
    assert len(beacons) == 1
    np.testing.assert_allclose(beacons[0][0] - offset, 20, atol=1e-6)


@pytest.mark.parametrize("offset", [0.0, 100.0, -2_000.0, 1_700_000_000.0])
@pytest.mark.parametrize(
    "crossing, accepted", [(14, False), (15, True), (16, True), (34, True), (35, True), (36, False)],
)
def test_beacon_start_end_gate_boundaries_are_relative_and_inclusive(offset, crossing, accepted):
    # Retain exact endpoints here so both 15s start and 5s end boundaries
    # can be checked without the resampler's exclusive final endpoint.
    log = _crossing_log(offset, crossing, resample=False)
    beacons = log.detect_beacons()
    assert len(beacons) == int(accepted)
    if accepted:
        assert beacons[0][0] == offset + crossing


@pytest.mark.parametrize("offset", [0.0, 100.0, -2_000.0, 1_700_000_000.0])
def test_beacon_minimum_lap_spacing_is_offset_invariant(offset):
    log = DataLog()
    lines = [
        "# End Point: 37, -122 @ 0\n",
        '"Time","Latitude","Longitude","Speed (Km/h)","Heading"\n',
    ]
    # Both 59 and 60 are local minima, but only 60 meets the 40s spacing.
    for time, lat in [(0, 36.999), (20, 37), (21, 37.001), (59, 37), (60, 37),
                      (61, 36.999), (100, 37), (120, 37.001)]:
        lines.append(f"{offset + time},{lat},-122,60,0\n")
    log.from_trackaddict_log(lines)
    assert [time - offset for time, _ in log.detect_beacons()] == [20, 60, 100]
