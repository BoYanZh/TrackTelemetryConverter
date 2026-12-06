"""Bulk sample collection for parsers that decode one row at a time."""

from __future__ import annotations

from array import array
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager

from ..models import Channel


@contextmanager
def buffer_channel_samples() -> Iterator[Callable[[Channel, float, float], None]]:
    """Fill initially empty channels, keeping the parsed prefix on a decode error."""
    # Packed doubles grow amortized-linearly and set_samples can use them without copying.
    buffers = defaultdict(lambda: (array("d"), array("d")))

    def append(channel: Channel, timestamp: float, value: float) -> None:
        times, values = buffers[channel]
        times.append(timestamp)
        values.append(value)

    try:
        yield append
    finally:
        for channel, (times, values) in buffers.items():
            channel.set_samples(times, values)
