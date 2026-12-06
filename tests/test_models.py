"""Channel array storage and the public message-list compatibility interface."""

import math

import numpy as np
import pytest

from track_telemetry_converter.models import Channel, Message


def test_message_proxy_tracks_append_extend_and_slices():
    channel = Channel(" Speed ", "km/h", float, 2)
    messages = channel.messages
    assert channel.name == "Speed"
    assert not messages
    messages.extend([])
    messages.extend([Message(0, 10), Message(1, 20)])
    messages.append(Message(2, 30))
    messages.extend([Message(3, 40), Message(4, 50)])

    assert len(messages) == 5
    assert messages[-1].timestamp == 4
    assert messages[-1].value == 50
    assert [(m.timestamp, m.value) for m in messages[1::2]] == [(1, 20), (3, 40)]
    assert [m.value for m in messages[::-1]] == [50, 40, 30, 20, 10]
    np.testing.assert_array_equal(channel.timestamps, [0, 1, 2, 3, 4])
    np.testing.assert_array_equal(channel.values, [10, 20, 30, 40, 50])
    with pytest.raises(IndexError):
        _ = messages[5]

    # Mutating a returned Message must not change the stored sample.
    messages[0].value = 999
    assert channel.values[0] == 10
    assert str(messages[0]) == "t=0.000000, value=10.000000"


def test_channel_array_setters_normalize_strided_inputs():
    channel = Channel("Speed", "km/h", float, 2)
    channel.timestamps = np.arange(6, dtype=np.int32)[::2]
    channel.values = np.arange(10, 16, dtype=np.int32)[::2]
    for array in (channel.timestamps, channel.values):
        assert array.dtype == np.float64
        assert array.flags.c_contiguous
    np.testing.assert_array_equal(channel.timestamps, [0, 2, 4])
    np.testing.assert_array_equal(channel.values, [10, 12, 14])


def test_message_assignment_and_empty_batches_preserve_or_clear_storage():
    channel = Channel("Speed", "km/h", float, 2, [Message(1, 10), Message(2, 20)])
    channel.add_samples([], [])
    channel.messages = channel.messages
    np.testing.assert_array_equal(channel.values, [10, 20])
    channel.messages = []
    assert not channel.messages
    assert channel.values.size == 0
    assert channel.start() == math.inf
    assert channel.end() == -math.inf
    assert channel.avg_frequency() == 0
    channel.resample(0, 1, 10)
    assert channel.timestamps.size == 0


@pytest.mark.parametrize("frequency", [1, 5, 10, 20, 25, 50, 100])
@pytest.mark.parametrize("count", [2, 3, 19, 101])
def test_average_frequency_counts_intervals_not_samples(frequency, count):
    channel = Channel("Speed", "km/h", float, 2)
    channel.set_samples(7.0 + np.arange(count) / frequency, np.ones(count))
    assert channel.avg_frequency() == pytest.approx(frequency)


@pytest.mark.parametrize(
    "timestamps",
    [[], [0], [1, 1], [2, 1], [0, np.nan], [np.nan, 1], [0, np.inf], [-np.inf, 0]],
)
def test_average_frequency_is_zero_without_a_finite_positive_span(timestamps):
    channel = Channel("Speed", "km/h", float, 2)
    channel.set_samples(timestamps, np.ones(len(timestamps)))
    assert channel.avg_frequency() == 0


def test_average_frequency_uses_elapsed_span_for_irregular_samples():
    channel = Channel("Speed", "km/h", float, 2)
    channel.set_samples([0, 0.1, 0.4, 1], [10, 20, 30, 40])
    assert channel.avg_frequency() == 3


@pytest.mark.parametrize("name, expected", [("Speed", [10, 15, 20, 25]), ("Gear", [10, 10, 20, 20])])
def test_resample_uses_linear_or_discrete_interpolation(name, expected):
    channel = Channel(name, "", float, 0)
    channel.set_samples([0, 1, 2], [10, 20, 30])
    channel.resample(0, 2, 2)
    np.testing.assert_array_equal(channel.timestamps, [0, 0.5, 1, 1.5])
    np.testing.assert_array_equal(channel.values, expected)


def test_resample_subperiod_clip_uses_one_sample_on_requested_grid():
    channel = Channel("Speed", "km/h", float, 2, [Message(0, 10), Message(0.01, 20)])
    channel.resample(0, 0.01, 10)
    np.testing.assert_array_equal(channel.timestamps, [0])
    np.testing.assert_array_equal(channel.values, [10])
