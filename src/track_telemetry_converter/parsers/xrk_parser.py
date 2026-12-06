"""Parser for AIM XRK / XRZ telemetry log files.

Uses the `libxrk` library (https://github.com/m3rlin45/libxrk) to decode the
binary AIM data logger format and populates a DataLog with standard MoTeC
channel names.  XRZ files (zlib-compressed XRK) are handled automatically by
libxrk.

Requires: pip install libxrk
"""

from __future__ import annotations

import datetime
from dataclasses import asdict, is_dataclass
from types import MappingProxyType

import numpy as np

from ..channels import (
    CH_ACCELERATOR_POS,
    CH_BRAKE_PRESS,
    CH_CG_ACCEL_LAT,
    CH_CG_ACCEL_LON,
    CH_COOLANT_TEMP,
    CH_ENGINE_OIL_PRESS,
    CH_ENGINE_OIL_TEMP,
    CH_THROTTLE_POS,
    CH_YAW_RATE,
    CHANNEL_ALIASES,
)
from ..lap_view import ChannelView, readonly

# XRK-specific aliases and priorities: CAN IMU wins over internal IMU when both
# are recorded. Every candidate remains in metadata; samples are never blended.
XRK_ALIASES = {
    "inlineacc": (CH_CG_ACCEL_LON, "G", 4),
    "imu_longg": (CH_CG_ACCEL_LON, "G", 4),
    "imu_lateral_g": (CH_CG_ACCEL_LAT, "G", 4),
    "yawrate": (CH_YAW_RATE, "deg/s", 3),
    "imu_yaw": (CH_YAW_RATE, "deg/s", 3),
    "brakepress": (CH_BRAKE_PRESS, "kPa", 2),
    "brake press": (CH_BRAKE_PRESS, "kPa", 2),
    "brake pressure": (CH_BRAKE_PRESS, "kPa", 2),
    "oiltemp": (CH_ENGINE_OIL_TEMP, "C", 2),
    "ect": (CH_COOLANT_TEMP, "C", 2),
    "oilpressure0": (CH_ENGINE_OIL_PRESS, "kPa", 2),
    # AiM truncates long names (e.g. Throttle_Position -> Throttle_Positio);
    # underscore variants never match the spaced CHANNEL_ALIASES keys.
    "throttle_positio": (CH_THROTTLE_POS, "%", 2),
    "throttle_position": (CH_THROTTLE_POS, "%", 2),
}
XRK_PRIORITY = {"imu_longg": 20, "imu_lateral_g": 20, "imu_yaw": 20}



def _unit_to_canonical(unit):
    """Normalize a libxrk unit string to a canonical MoTeC unit."""
    unit_l = (unit or "").strip().lower()
    return {
        "km/h": "km/h", "kph": "km/h", "kmh": "km/h", "m/s": "m/s",
        "mph": "mph",
        "deg": "deg", "°": "deg", "rpm": "rpm", "g": "G", "m": "m",
        "c": "C", "°c": "C", "f": "F", "°f": "F",
        "bar": "bar", "kpa": "kPa", "pa": "Pa", "v": "V", "%": "%",
    }.get(unit_l, unit or "")


def _convert_values(values, source_unit, target_unit):
    """Convert a numeric XRK array from its declared unit to the alias unit."""
    source = _unit_to_canonical(source_unit)
    target = _unit_to_canonical(target_unit)
    result = np.asarray(values, dtype=np.float64)
    if not source or source == target:
        return result
    if source == "m/s" and target == "km/h":
        return result * 3.6
    if source == "mph" and target == "km/h":
        return result * 1.609344
    if source == "km/h" and target == "m/s":
        return result / 3.6
    if source in {"bar", "kPa", "Pa"} and target in {"bar", "kPa", "Pa"}:
        scales = {"bar": 100000.0, "kPa": 1000.0, "Pa": 1.0}
        return result * (scales[source] / scales[target])
    if source == "F" and target == "C":
        return (result - 32.0) * (5.0 / 9.0)
    return result


def _dedupe_samples(timestamps, values):
    """Sort samples and keep the last value for each duplicate timestamp."""
    order = np.argsort(timestamps, kind="stable")
    timestamps = np.asarray(timestamps, dtype=np.float64)[order]
    values = np.asarray(values, dtype=np.float64)[order]
    if len(timestamps) < 2:
        return timestamps, values
    keep = np.concatenate([timestamps[1:] != timestamps[:-1], [True]])
    return timestamps[keep], values[keep]


def _parse_log_datetime(meta):
    for key in ("log_datetime", "datetime", "Log Date/Time", "date_time"):
        raw = meta.get(key)
        if raw:
            try:
                if isinstance(raw, (int, float)) and raw > 1e8:
                    timestamp = float(raw)
                    if timestamp > 1e11:
                        timestamp /= 1000.0
                    return datetime.datetime.fromtimestamp(timestamp)
                for fmt in ("%Y-%m-%d %H:%M:%S", "%m/%d/%Y %H:%M:%S"):
                    try:
                        return datetime.datetime.strptime(str(raw)[:19], fmt)
                    except ValueError:
                        continue
            except (ValueError, TypeError, OSError):
                pass

    raw_date = meta.get("Log Date") or meta.get("log_date")
    raw_time = meta.get("Log Time") or meta.get("log_time") or "00:00:00"
    if raw_date:
        combined = f"{raw_date} {raw_time}"
        for fmt in ("%m/%d/%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S",
                    "%d/%m/%Y %H:%M:%S"):
            try:
                return datetime.datetime.strptime(combined, fmt)
            except ValueError:
                continue
    return None


def _apply_xrk_metadata(data_log, meta):
    """Copy venue/driver/vehicle/comment metadata and session datetime."""
    venue = str(meta.get("venue", meta.get("Venue", meta.get("track", "")))).strip()
    if venue:
        data_log.metadata["venue_name"] = venue
    driver = str(meta.get("driver", meta.get("Driver", meta.get("racer", "")))).strip()
    if driver:
        data_log.metadata["driver"] = driver
    vehicle = str(meta.get("vehicle", meta.get("Vehicle", meta.get("car", "")))).strip()
    if vehicle:
        data_log.metadata["vehicle_id"] = vehicle
    comment = str(meta.get("comment", meta.get("Comment", ""))).strip()
    if comment:
        data_log.metadata["short_comment"] = comment

    data_log.datetime = _parse_log_datetime(meta)


def _compute_origin_ms(raw_channels, laps):
    """Select one global millisecond origin for channels and laps.

    AIM channel and lap timecodes share one log-relative millisecond clock.
    Preserve their offsets by selecting one global origin for the session.
    See docs/research/libxrk-0.13-timestamp-semantics.md for details on libxrk>=0.13 clock unwrapping.
    """
    origins_ms = []
    for table in raw_channels.values():
        try:
            if table is None or table.num_rows == 0:
                continue
            timecodes = np.asarray(table.column("timecodes").to_numpy(), dtype=np.float64)
            if timecodes.ndim != 1:
                continue
            finite_timecodes = timecodes[np.isfinite(timecodes)]
            if len(finite_timecodes):
                origins_ms.append(float(finite_timecodes.min()))
        except (AttributeError, KeyError, ValueError, TypeError):
            continue
    try:
        has_laps = laps is not None and laps.num_rows > 0
    except (AttributeError, TypeError, ValueError):
        has_laps = False
    if has_laps and laps is not None:
        try:
            lap_starts = [
                float(v) for v in laps.column("start_time").to_pylist() if v is not None
            ]
            lap_starts = [v for v in lap_starts if np.isfinite(v)]
            if lap_starts:
                origins_ms.append(min(lap_starts))
        except Exception:
            print("WARNING: Could not read XRK lap origins; using channel clocks only")
    return min(origins_ms) if origins_ms else 0.0


def _resolve_alias(ch_name, aliases_casefold):
    """Map an XRK channel name to its (name, unit, decimals) alias."""
    alias = XRK_ALIASES.get(ch_name.strip().casefold()) or CHANNEL_ALIASES.get(ch_name)
    if alias is None:
        alias = aliases_casefold.get(ch_name.strip().casefold())
    return alias


def _read_channel_samples(table, ch_name):
    """Return (timecodes_ms, values) arrays, or None when unreadable/empty."""
    try:
        timecodes_ms = np.asarray(table.column("timecodes").to_numpy(), dtype=np.float64)
        values = np.asarray(table.column(ch_name).to_numpy(zero_copy_only=False), dtype=np.float64)
    except Exception:
        return None
    if timecodes_ms.ndim != 1 or values.ndim != 1 or len(timecodes_ms) != len(values):
        return None
    valid = np.isfinite(timecodes_ms) & np.isfinite(values)
    if not np.any(valid):
        return None
    return timecodes_ms[valid], values[valid]


def _channel_metadata(table, channel_metadata_cls):
    try:
        meta_obj = channel_metadata_cls.from_channel_table(table)
    except Exception:
        meta_obj = None
    raw_meta = (
        asdict(meta_obj)
        if (meta_obj is not None and is_dataclass(meta_obj)
            and not isinstance(meta_obj, type))
        else {}
    )
    return meta_obj, raw_meta


def _table_num_rows(table):
    try:
        return int(table.num_rows)
    except (AttributeError, TypeError, ValueError):
        return None


def _parse_xrk_channels(data_log, decoded_channels, aliases_casefold, global_t0_ms,
                        channel_metadata_cls):
    """Populate channels from XRK channel tables."""
    inventory = data_log.metadata.setdefault("xrk_channel_inventory", {})
    provenance = data_log.metadata.setdefault("channel_provenance", {})
    selected_priority = {}
    for ch_name, table in decoded_channels.items():
        row_count = _table_num_rows(table)
        if ch_name is None or row_count is None or row_count == 0:
            continue
        if ch_name.lower() == "timecodes":
            continue

        meta_obj, raw_meta = _channel_metadata(table, channel_metadata_cls)
        inventory[ch_name] = {"metadata": raw_meta, "samples": row_count,
                              "mapped_channel": None}
        alias = _resolve_alias(ch_name, aliases_casefold)
        if alias is None:
            continue
        out_name, unit, dec = alias
        # AiM GR86 ZN8 protocol: PPS is pedal; TPS is throttle body.
        # Restrict this profile to declared GR86 recordings with a CAN source.
        gr86_pps = (ch_name.strip().casefold() == "pps" and
                    "GR86" in str(data_log.metadata.get("vehicle_id", "")).upper() and
                    getattr(meta_obj, "source_type", None) == 9)
        if gr86_pps:
            out_name = CH_ACCELERATOR_POS
        samples = _read_channel_samples(table, ch_name)
        if samples is None:
            continue
        timecodes_ms, values = samples
        unique = np.unique(timecodes_ms)
        intervals = np.diff(unique)
        series_hz = float(1000.0 / np.median(intervals)) if len(intervals) else None
        record = {"raw_name": ch_name, **raw_meta, "source_units": getattr(meta_obj, "units", ""),
                  "output_units": unit, "series_sample_rate_hz": series_hz,
                  "native_acquisition_rate_hz": None,
                  "source_start_ms": float(timecodes_ms.min()),
                  "source_end_ms": float(timecodes_ms.max()),
                  "power_semantics": "unverified" if ch_name.casefold() == "pps" else None}
        if gr86_pps:
            record["power_semantics"] = "accelerator_pedal"
            record["semantics_basis"] = "AiM GR86 ZN8 documented PPS + declared GR86 vehicle + CAN source"
            record["semantics_reference"] = "https://www.aim-sportline.com/download/ecu/stock/toyota/Toyota_GR86_ZN8_101_eng.pdf"
        inventory[ch_name].update(mapped_channel=out_name, series_sample_rate_hz=series_hz)
        priority = XRK_PRIORITY.get(ch_name.strip().casefold(), 10)
        if out_name in selected_priority and priority <= selected_priority[out_name]:
            continue
        selected_priority[out_name] = priority
        provenance[out_name] = record
        data_log.channel_metadata[out_name] = {**record, "sample_rate": series_hz}

        source_unit = getattr(meta_obj, "units", "") if meta_obj is not None else ""
        values = _convert_values(values, source_unit, unit)
        timestamps = (timecodes_ms - global_t0_ms) / 1000.0
        timestamps, values = _dedupe_samples(timestamps, values)

        if out_name not in data_log.channels:
            dec_pts = getattr(meta_obj, "dec_pts", None) if meta_obj is not None else None
            dec_use = dec if dec_pts is None else int(dec_pts)
            data_log.add_channel(out_name, unit, float, dec_use)

        data_log.channels[out_name].set_samples(timestamps, values)


def _select_xrk_raw_names(decoded_channels, selection):
    """Return requested decoded channel names in source order."""
    if selection is None:
        return ()
    if isinstance(selection, str):
        if selection.casefold() == "all":
            requested = None
        else:
            requested = {selection}
    else:
        try:
            requested = set(selection)
        except TypeError as exc:
            raise TypeError("raw_channels must be None, 'all', a channel name, or an iterable") from exc
        if any(not isinstance(name, str) for name in requested):
            raise TypeError("raw_channels channel names must be strings")

    return tuple(
        name for name in decoded_channels
        if name != "timecodes" and (requested is None or name in requested)
    )


def _read_raw_channel_samples(table, ch_name):
    """Return raw numeric source clocks and values, preserving order and dtype."""
    try:
        source_timestamps = np.asarray(
            table.column("timecodes").to_numpy(zero_copy_only=False),
        )
        values = np.asarray(table.column(ch_name).to_numpy(zero_copy_only=False))
    except Exception:
        return None, "missing or unreadable timecodes/value column"

    if source_timestamps.ndim != 1 or values.ndim != 1:
        return None, "unsupported non-scalar channel shape"
    if len(source_timestamps) != len(values):
        return None, "timecodes/value length mismatch"
    if source_timestamps.dtype.kind not in "biuf" or values.dtype.kind not in "biuf":
        return None, "unsupported non-numeric timecodes or values"
    try:
        elapsed_ms = np.asarray(source_timestamps, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None, "unsupported timecode values"
    return (source_timestamps, elapsed_ms, values), None


def _parse_xrk_raw_channels(data_log, decoded_channels, selection, global_t0_ms,
                            channel_metadata_cls):
    """Expose selected libxrk-decoded channels without canonical transformations."""
    for ch_name in _select_xrk_raw_names(decoded_channels, selection):
        table = decoded_channels[ch_name]
        row_count = _table_num_rows(table)
        if row_count is None or row_count == 0:
            continue
        samples, reason = _read_raw_channel_samples(table, ch_name)
        if samples is None:
            print(f"WARNING: Skipping XRK raw channel '{ch_name}': {reason}")
            continue
        source_timestamps, elapsed_ms, values = samples
        meta_obj, raw_meta = _channel_metadata(table, channel_metadata_cls)
        finite_timecodes = elapsed_ms[np.isfinite(elapsed_ms)]
        unique_timecodes = np.unique(finite_timecodes)
        intervals = np.diff(unique_timecodes)
        series_hz = (
            float(1000.0 / np.median(intervals))
            if len(intervals) and np.all(intervals > 0)
            else None
        )
        timestamps = (elapsed_ms - global_t0_ms) / 1000.0
        timestamps_monotonic = bool(
            np.all(np.isfinite(timestamps)) and np.all(np.diff(timestamps) >= 0),
        )
        units = getattr(meta_obj, "units", "") if meta_obj is not None else ""
        provenance = {
            **raw_meta,
            "raw_name": ch_name,
            "source": "XRK",
            "value_origin": "libxrk_decoded",
            "source_metadata": dict(raw_meta),
            "dtype": values.dtype.name,
            "source_units": units,
            "series_sample_rate_hz": series_hz,
            "native_acquisition_rate_hz": None,
            "time_origin_ms": global_t0_ms,
        }
        data_log.raw_channels[ch_name] = ChannelView(
            name=ch_name,
            units=units,
            timestamps=readonly(timestamps),
            values=readonly(values),
            sample_rate=series_hz,
            provenance=MappingProxyType(provenance),
            source_timestamps=readonly(source_timestamps),
            timestamps_monotonic=timestamps_monotonic,
        )


def _parse_xrk_laps(laps, global_t0_ms):
    """Build laps_info from the XRK laps table (empty when unavailable)."""
    laps_info = {"laps": [], "total_laps": 0, "fastest_time": 0.0}
    try:
        if laps is not None and laps.num_rows > 0:
            lap_nums = laps.column("num").to_pylist()
            starts_ms = laps.column("start_time").to_pylist()
            ends_ms = laps.column("end_time").to_pylist()
            beacons = []
            for n, s, e in zip(lap_nums, starts_ms, ends_ms, strict=False):
                if s is None or e is None:
                    continue
                start_s = (float(s) - global_t0_ms) / 1000.0
                end_s = (float(e) - global_t0_ms) / 1000.0
                dur = end_s - start_s
                if dur > 0:
                    laps_info["laps"].append({
                        "lap_num": int(n), "start_time": start_s,
                        "end_time": end_s, "duration": dur, "type": "Timed",
                    })
                    for boundary in (start_s, end_s):
                        if not any(abs(boundary - existing[0]) <= 1e-6 for existing in beacons):
                            beacons.append((boundary, "Start/Finish"))
                    if laps_info["fastest_time"] == 0.0 or dur < laps_info["fastest_time"]:
                        laps_info["fastest_time"] = dur
            laps_info["total_laps"] = len(laps_info["laps"])
            laps_info["beacons"] = sorted(beacons, key=lambda item: item[0])
    except Exception as e:
        print(f"WARNING: Failed to parse XRK laps: {e}")
    return laps_info


def _filter_xrk_lap(data_log, laps_info, target_lap):
    """Select samples and lap metadata without changing the native session clock."""
    if target_lap is None or str(target_lap).lower() == "all":
        return laps_info
    try:
        lap_no = int(target_lap)
        lap_recs = [lap for lap in laps_info["laps"] if lap["lap_num"] == lap_no]
    except (ValueError, IndexError):
        lap_recs = []
    if not lap_recs:
        print(f"WARNING: Lap '{target_lap}' not found in XRK file; keeping all laps")
        return laps_info

    selected = dict(lap_recs[0])
    t_lo, t_hi = selected["start_time"], selected["end_time"]
    duration = t_hi - t_lo
    for ch in data_log.channels.values():
        keep = (ch.timestamps >= t_lo) & (ch.timestamps <= t_hi)
        ch.set_samples(ch.timestamps[keep], ch.values[keep])
    for name, channel in list(data_log.raw_channels.items()):
        data_log.raw_channels[name] = channel.between(t_lo, t_hi, include_end=True)
    return {
        "laps": [selected],
        "total_laps": 1,
        "fastest_lap": selected["lap_num"],
        "fastest_time": duration,
        "session_duration": duration,
        "beacons": [
            (time, name) for time, name in laps_info.get("beacons", []) if t_lo <= time <= t_hi
        ],
    }


def parse_xrk_log(data_log, xrk_file_path, target_lap=None, *, raw_channels=None):
    """ Creates channels populated with messages from an AIM .xrk/.xrz log file. """
    try:
        from libxrk import aim_xrk
        from libxrk.base import ChannelMetadata
    except ImportError:
        print("ERROR: 'libxrk' package is required for XRK/XRZ log processing.")
        print("  Install with: pip install libxrk")
        return

    data_log.clear()
    data_log.laps_info = {}

    log = aim_xrk(xrk_file_path)

    # ---- metadata ----
    meta = getattr(log, "metadata", {}) or {}
    _apply_xrk_metadata(data_log, meta)

    decoded_channels = log.channels or {}
    laps = getattr(log, "laps", None)
    global_t0_ms = _compute_origin_ms(decoded_channels, laps)
    aliases_casefold = {str(key).strip().casefold(): value for key, value in CHANNEL_ALIASES.items()}

    # ---- channels ----
    _parse_xrk_channels(
        data_log, decoded_channels, aliases_casefold, global_t0_ms, ChannelMetadata,
    )
    _parse_xrk_raw_channels(
        data_log, decoded_channels, raw_channels, global_t0_ms, ChannelMetadata,
    )

    # ---- laps ----
    laps_info = _parse_xrk_laps(laps, global_t0_ms)

    # Keep metadata and samples on the same selected native-clock window.
    data_log.laps_info = _filter_xrk_lap(data_log, laps_info, target_lap)
    yaw = data_log.metadata.get("channel_provenance", {}).get(CH_YAW_RATE)
    if yaw:
        data_log.metadata["yaw_rate_source"] = "xrk_recorded_" + yaw["raw_name"]
        data_log.metadata["yaw_axis_sign_verified"] = False
