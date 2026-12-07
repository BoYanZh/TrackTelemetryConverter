"""Parser for RACECHRONO telemetry log files.

Extracted from the original DataLog.racechrono_log methods with identical behavior."""
from __future__ import annotations

import math
import re
from itertools import islice

import numpy as np

from ..channels import (
    CH_ACCELERATOR_POS,
    CH_AMBIENT_TEMP,
    CH_BRAKE_POS,
    CH_BRAKE_PRESS,
    CH_CG_ACCEL_LAT,
    CH_CG_ACCEL_LON,
    CH_COOLANT_TEMP,
    CH_CORR_DIST,
    CH_DEVICE_BATTERY,
    CH_ENGINE_OIL_PRESS,
    CH_ENGINE_OIL_TEMP,
    CH_ENGINE_RPM,
    CH_G_COMBINED,
    CH_GEAR,
    CH_GPS_ACCURACY,
    CH_GPS_ALTITUDE,
    CH_GPS_FIX,
    CH_GPS_HEADING,
    CH_GPS_LATITUDE,
    CH_GPS_LONGITUDE,
    CH_GPS_SATS,
    CH_GROUND_SPEED,
    CH_INTAKE_TEMP,
    CH_LAP_NUMBER,
    CH_LEAN_ANGLE,
    CH_RUNNING_TIME,
    CH_STEERING_ANGLE,
    CH_THROTTLE_POS,
    CH_VEHICLE_SPEED,
    CH_WHEEL_SPEED_FL,
    CH_WHEEL_SPEED_FR,
    CH_WHEEL_SPEED_RL,
    CH_WHEEL_SPEED_RR,
    CH_YAW_RATE,
)
from ..derived import derive_yaw_rate_from_gps_heading
from ..provenance import (
    record_channel_provenance,
    record_dropped_duplicate,
    record_yaw_source,
)

# Canonical channels with a preferred raw source: the CAN/IMU sensor wins
# over GPS/derived twins regardless of header order (cf. XRK_PRIORITY).
_YAW_PRIORITY = {"imu yaw": 20}


def _norm_header(name):
    """Normalize a header for map lookup (case/underscores/dashes)."""
    return name.lower().strip().replace("_", " ").replace("-", " ")


# Format 2 uses display labels instead of the identifiers in older exports.
_DISPLAY_ALIASES = {
    "lap #": "lap number",
    "distance": "distance traveled",
    "lateral acceleration": "lateral acc",
    "longitudinal acceleration": "longitudinal acc",
    "combined acceleration": "combined acc",
    "accelerator position": "accelerator pos",
    "throttle position": "throttle pos",
    "brake position": "brake pos",
    "coolant temperature": "coolant temp",
    "engine oil temperature": "engine oil temp",
    "air temperature": "air temp",
    "intake temperature": "intake temp",
    "wheel speed front left": "wheelspeedfl",
    "wheel speed front right": "wheelspeedfr",
    "wheel speed rear left": "wheelspeedrl",
    "wheel speed rear right": "wheelspeedrr",
}


def _header_details(raw_name):
    """Return lookup key, inline units and source without losing provenance.

    Only documented CAN/calculated source suffixes are canonicalized; raw IMU
    axes and unknown source-qualified channels must not acquire vehicle semantics.
    """
    normalized = _norm_header(raw_name)
    match = re.fullmatch(r"(.*?)\s+\(([^()]*)\)(?:\s+\*(canbus|calc))?", normalized)
    if match:
        base, units, source = match.groups()
    else:
        base, units, source = normalized, "", None
    key = _DISPLAY_ALIASES.get(base, base)
    if key == "speed" and source == "canbus":
        key = "speedv"  # Keep vehicle/wheel speed separate from GPS ground speed.
    return key, units, source


def _find_racechrono_header(log_lines):
    """Return the table header row index, or -1 (with an error) if absent."""
    import csv

    # Find the table header row (typically starts with "Time (s)", "timestamp", or "Time" and has > 2 columns)
    for i, line in enumerate(log_lines):
        line_clean = line.strip().strip('"').strip("'")
        if not line_clean:
            continue
        try:
            parts = [p.strip().strip('"').strip("'") for p in next(csv.reader([line_clean]))]
        except Exception:  # pragma: no cover - csv.reader rarely raises; split fallback
            parts = [p.strip().strip('"').strip("'") for p in line_clean.split(",")]
        if parts and len(parts) > 2:
            first_col = parts[0].lower()
            if first_col in ["time (s)", "timestamp", "time"]:
                return i

    print("ERROR: Could not find 'Time (s)', 'timestamp', or 'Time' column in CSV log.")
    return -1


def _read_racechrono_units(log_lines, header_idx):
    """Read the unit row right after the header (empty when absent)."""
    # Check for unit row (row right after header row if it contains units like "s", "mph", "km/h")
    if header_idx + 1 < len(log_lines):
        next_line = log_lines[header_idx + 1].strip("\n")
        splits = [s.strip().strip('"').strip("'") for s in next_line.split(",")]
        if splits and splits[0].lower() in ["s", "sec", "seconds", "", "unix time"]:
            return splits
    return []






def _build_racechrono_columns(data_log, channel_names, unit_row, is_aim_csv=False):
    """Create channels and per-column (index, channel, factor, offset) specs.

    Returns (col_specs, lap_number_idx). Unit factors convert file units to
    canonical MoTeC units; see _parse_racechrono_rows for the row loop.
    """
    # Check if yaw_rate exists, otherwise check for y_rate_of_rotation / z_rate_of_rotation / GPS Gyro
    has_yaw = any(_header_details(h)[0] in ["yaw rate", "gps gyro", "chassis yaw rate"] for h in channel_names)

    # Base mapping from typical RaceChrono / AiM / MoTeC columns to MoTeC terminology and units.
    rc_to_motec_map = {
        "lap_number": {"name": CH_LAP_NUMBER, "units": ""},
        "elapsed_time": {"name": CH_RUNNING_TIME, "units": "s"},
        "distance_traveled": {"name": CH_CORR_DIST, "units": "m"},
        "accuracy": {"name": CH_GPS_ACCURACY, "units": "m"},
        "altitude": {"name": CH_GPS_ALTITUDE, "units": "m"},
        "bearing": {"name": CH_GPS_HEADING, "units": "deg"},
        "device_battery_level": {"name": CH_DEVICE_BATTERY, "units": "%"},
        "fix_type": {"name": CH_GPS_FIX, "units": ""},
        "latitude": {"name": CH_GPS_LATITUDE, "units": "deg"},
        "longitude": {"name": CH_GPS_LONGITUDE, "units": "deg"},
        "satellites": {"name": CH_GPS_SATS, "units": ""},
        "speed": {"name": CH_GROUND_SPEED, "units": "km/h"},
        "combined_acc": {"name": CH_G_COMBINED, "units": "G"},
        "lateral_acc": {"name": CH_CG_ACCEL_LAT, "units": "G"},
        "lean_angle": {"name": CH_LEAN_ANGLE, "units": "deg"},
        "longitudinal_acc": {"name": CH_CG_ACCEL_LON, "units": "G"},
        "accelerator_pos": {"name": CH_ACCELERATOR_POS, "units": "%"},
        "throttle_pos": {"name": CH_THROTTLE_POS, "units": "%"},
        "brake_pos": {"name": CH_BRAKE_POS, "units": "%"},
        "brake_pressure": {"name": CH_BRAKE_PRESS, "units": "kPa"},
        "coolant_temp": {"name": CH_COOLANT_TEMP, "units": "C"},
        "engine_oil_temp": {"name": CH_ENGINE_OIL_TEMP, "units": "C"},
        "rpm": {"name": CH_ENGINE_RPM, "units": "rpm"},
        "steering_angle": {"name": CH_STEERING_ANGLE, "units": "deg"},
        "yaw_rate": {"name": CH_YAW_RATE, "units": "deg/s"},
        "gear": {"name": CH_GEAR, "units": ""},
        "gear_position": {"name": CH_GEAR, "units": ""},
        # AiM Solo / RaceStudio CSV Mappings
        "gps speed": {"name": CH_GROUND_SPEED, "units": "km/h"},
        "gps latacc": {"name": CH_CG_ACCEL_LAT, "units": "G"},
        "gps lonacc": {"name": CH_CG_ACCEL_LON, "units": "G"},
        "gps gyro": {"name": CH_YAW_RATE, "units": "deg/s"},
        "gps lat": {"name": CH_GPS_LATITUDE, "units": "deg"},
        "gps lon": {"name": CH_GPS_LONGITUDE, "units": "deg"},
        "gps altitude": {"name": CH_GPS_ALTITUDE, "units": "m"},
        "gps heading": {"name": CH_GPS_HEADING, "units": "deg"},
        "gps posaccuracy": {"name": CH_GPS_ACCURACY, "units": "m"},
        "pps": {"name": CH_THROTTLE_POS, "units": "%"},
        "steerangle": {"name": CH_STEERING_ANGLE, "units": "deg"},
        "brakepress": {"name": CH_BRAKE_PRESS, "units": "kPa"},
        "oiltemp": {"name": CH_ENGINE_OIL_TEMP, "units": "C"},
        "ect": {"name": CH_COOLANT_TEMP, "units": "C"},
        "intake air temp": {"name": CH_INTAKE_TEMP, "units": "C"},
        "intake temp": {"name": CH_INTAKE_TEMP, "units": "C"},
        "air temp": {"name": CH_AMBIENT_TEMP, "units": "C"},
        "oilpressure0": {"name": CH_ENGINE_OIL_PRESS, "units": "kPa"},
        "yawrate": {"name": CH_YAW_RATE, "units": "deg/s"},
        "imu yaw": {"name": CH_YAW_RATE, "units": "deg/s"},
        "wheelspeedfl": {"name": CH_WHEEL_SPEED_FL, "units": "km/h"},
        "wheelspeedfr": {"name": CH_WHEEL_SPEED_FR, "units": "km/h"},
        "wheelspeedrl": {"name": CH_WHEEL_SPEED_RL, "units": "km/h"},
        "wheelspeedrr": {"name": CH_WHEEL_SPEED_RR, "units": "km/h"},
        "speedv": {"name": CH_VEHICLE_SPEED, "units": "km/h"},
        # MoTeC CSV Mappings
        "corr speed": {"name": CH_GROUND_SPEED, "units": "km/h"},
        "gps latitude": {"name": CH_GPS_LATITUDE, "units": "deg"},
        "gps longitude": {"name": CH_GPS_LONGITUDE, "units": "deg"},
        "corr dist": {"name": CH_CORR_DIST, "units": "m"},
    }

    # Map keys are matched against underscore/dash-normalized headers.
    rc_to_motec_map = {_norm_header(k): v for k, v in rc_to_motec_map.items()}

    # Fallback for yaw rate if not named "yaw_rate" or "gps gyro"
    if not has_yaw:
        if "z rate of rotation" in [_header_details(h)[0] for h in channel_names]:
            rc_to_motec_map["z rate of rotation"] = {"name": CH_YAW_RATE, "units": "deg/s"}
        elif "y rate of rotation" in [_header_details(h)[0] for h in channel_names]:
            rc_to_motec_map["y rate of rotation"] = {"name": CH_YAW_RATE, "units": "deg/s"}

    # Explicitly ignore uncalibrated raw IMU channels
    ignored_columns = {
        "x acc",
        "y acc",
        "z acc",
    }

    active_columns = []
    lap_number_idx = -1
    col_unit_map = {}
    # First raw column wins each canonical channel (historical behavior);
    # every loser is recorded instead of silently dropped. The IMU yaw
    # sensor wins over GPS/derived yaw regardless of header order (cf. the
    # XRK CAN-IMU priority).
    winners = {}
    priorities = {}
    # AiM GR86 ZN8 protocol: PPS is the accelerator pedal. Mirror the XRK
    # gate (GR86 vehicle + AiM source); otherwise PPS stays an unverified
    # throttle fallback.
    vehicle = str(data_log.metadata.get("vehicle_id", ""))
    aim_gr86_pps = (is_aim_csv and "GR86" in vehicle.upper())

    for i, raw_name in enumerate(channel_names):
        raw_lower, inline_unit, source = _header_details(raw_name)
        if not raw_name or raw_lower in ignored_columns:
            continue

        if raw_lower == "lap number" or raw_lower == "lap":
            lap_number_idx = i + 1

        unit_str = inline_unit
        if unit_row and i + 1 < len(unit_row) and unit_row[i + 1]:
            unit_str = unit_row[i + 1]

        if raw_lower in rc_to_motec_map:
            motec_name = rc_to_motec_map[raw_lower]["name"]
            motec_units = rc_to_motec_map[raw_lower]["units"]
        else:
            # Fallback to general parsing if no exact map is found
            if " (" in raw_name and raw_name.endswith(")"):
                motec_name, motec_units = raw_name.rsplit(" (", 1)
                motec_units = motec_units[:-1]
            else:
                motec_name = raw_name
                motec_units = unit_str

        if raw_lower == "pps" and aim_gr86_pps:
            motec_name = CH_ACCELERATOR_POS
            motec_units = "%"

        col_unit_map[raw_name] = unit_str.lower()
        priority = _YAW_PRIORITY.get(raw_lower, 10)
        if source == "canbus":
            priority = 20
        elif source == "calc":
            priority = 5

        if motec_name not in data_log.channels:
            data_log.add_channel(motec_name, motec_units, float, 0)
            active_columns.append((i, motec_name, raw_name))
            winners[motec_name] = raw_name
            priorities[motec_name] = priority
        elif priority > priorities.get(motec_name, 10):
            # A higher-priority source supersedes the earlier column.
            record_dropped_duplicate(data_log, motec_name, raw_name, winners[motec_name])
            active_columns = [
                (ii, mm, rr) for (ii, mm, rr) in active_columns if mm != motec_name
            ]
            active_columns.append((i, motec_name, raw_name))
            winners[motec_name] = raw_name
            priorities[motec_name] = priority
        else:
            record_dropped_duplicate(data_log, motec_name, winners[motec_name], raw_name)

    _record_racechrono_provenance(data_log, winners, aim_gr86_pps)

    # Precompute per-column transforms so the hot row loop does no string
    # normalization, dict lookups, or channel-attribute writes per cell.
    # Each spec: (values index, Channel object, factor, offset) with
    # value = (raw + offset) * factor. Precedence matches the historical
    # elif chain: speed x3.6 > mph > psi-brake > F->C > bar-press > yaw-negate.
    # The fused multiply-add form is bit-identical to the original
    # per-branch expressions (adding +0.0 / multiplying by 1.0 are exact).
    col_specs = []
    speed_channels = {CH_GROUND_SPEED, CH_VEHICLE_SPEED, CH_WHEEL_SPEED_FL,
                      CH_WHEEL_SPEED_FR, CH_WHEEL_SPEED_RL, CH_WHEEL_SPEED_RR}
    for col_idx, name, raw_name in active_columns:
        cell_lower = _header_details(raw_name)[0]
        unit_lower = col_unit_map.get(raw_name, "")
        target_unit = data_log.channels[name].units.lower()
        factor, offset = 1.0, 0.0
        if (target_unit == "km/h" and (
                (cell_lower == "speed" and unit_lower == "")
                or (name in speed_channels and unit_lower == "m/s"))):
            factor = 3.6
        elif unit_lower == "mph" and target_unit == "km/h":
            factor = 1.60934
        elif unit_lower == "psi" and target_unit == "kpa":
            factor = 6.89476
        elif unit_lower in ("f", ".f", "°f") and target_unit == "c":
            factor, offset = 5.0 / 9.0, -32.0
        elif unit_lower == "bar" and target_unit == "kpa":
            factor = 100.0
        elif target_unit == "m" and unit_lower in ("km", "mi", "ft"):
            factor = {"km": 1000.0, "mi": 1609.344, "ft": 0.3048}[unit_lower]
        elif cell_lower in ("yaw rate", "z rate of rotation", "y rate of rotation",
                              "gps gyro", "imu yaw") and name == CH_YAW_RATE:
            # The whole recorded-yaw family shares one sign convention here:
            # raw GPS Gyro / YawRate / IMU YAW columns of one AiM session are
            # the same signal (corr > 0.89), so they must convert identically
            # instead of depending on which column wins. Absolute sign stays
            # unverified (yaw_axis_sign_verified) until tied to a vehicle CAN
            # reference on the same car.
            factor = -1.0
        col_specs.append((col_idx + 1, data_log.channels[name], factor, offset))
    return col_specs, lap_number_idx

def _record_racechrono_provenance(data_log, winners, aim_gr86_pps=False):
    """Record pedal semantics and yaw source for the winning columns."""
    pedal_raw = winners.get(CH_ACCELERATOR_POS)
    if pedal_raw is not None and _header_details(pedal_raw)[0] == "accelerator pos":
        record_channel_provenance(
            data_log, CH_ACCELERATOR_POS, pedal_raw,
            power_semantics="accelerator_pedal",
            semantics_basis=(
                "RaceChrono PID 10071 documents accelerator_pos as Accelerator "
                "Pedal Pos; throttle body is the separate PID 10025 "
                "(docs/research/racechrono-pid-tables.md)"
            ),
        )
    if pedal_raw is not None and _norm_header(pedal_raw) == "pps" and aim_gr86_pps:
        # Same documented basis as the XRK GR86 gate: AiM GR86 ZN8 PPS is
        # the accelerator pedal.
        record_channel_provenance(
            data_log, CH_ACCELERATOR_POS, pedal_raw,
            power_semantics="accelerator_pedal",
            semantics_basis=(
                "AiM GR86 ZN8 documented PPS + declared GR86 vehicle + AiM "
                "source "
                "(https://www.aim-sportline.com/download/ecu/stock/toyota/"
                "Toyota_GR86_ZN8_101_eng.pdf)"
            ),
        )
    throttle_raw = winners.get(CH_THROTTLE_POS)
    if throttle_raw is not None and _norm_header(throttle_raw) == "pps":
        # PPS without a vehicle/protocol gate cannot tell pedal from throttle
        # body apart (cf. the XRK GR86-gated PPS handling).
        record_channel_provenance(
            data_log, CH_THROTTLE_POS, throttle_raw,
            power_semantics="unverified",
        )
    yaw_raw = winners.get(CH_YAW_RATE)
    if yaw_raw is not None:
        record_yaw_source(data_log, f"racechrono_recorded_{yaw_raw}")


_RACECHRONO_CHUNK_ROWS = 2048
_DECIMAL_SUFFIX = re.compile(r"\.(\S*)")


def _racechrono_numeric_column(cells, *, track_decimals=True):
    """Bulk-convert an object-string column, retaining a cell-local fallback.

    Object conversion uses Python's float grammar (including Unicode digits and
    underscores), unlike fromstring's permissive/truncating numeric grammar.
    Empty/short cells are masked before conversion. A bad or quoted cell only
    sends its column in this bounded chunk through the historical scalar path.
    """
    valid = cells != ""
    present = cells[valid]
    decimals = 0
    try:
        numbers = present.astype(np.float64)
    except ValueError:
        numbers = np.empty(len(cells), dtype=np.float64)
        for i in np.flatnonzero(valid):
            s = cells[i].strip()
            if s[:1] in ('"', "'") or s[-1:] in ('"', "'"):
                s = s.strip('"').strip("'")
            try:
                numbers[i] = float(s)
            except ValueError:
                valid[i] = False
                continue
            if track_decimals:
                dot = s.find(".")
                if dot >= 0:
                    decimals = max(decimals, len(s) - dot - 1)
        return numbers[valid], valid, decimals

    if track_decimals and len(present):
        # All cells here are valid, unquoted float tokens. Their only whitespace
        # is at the edges, so this C-level scan counts the suffix after the dot
        # just like strip/find/len, including exponent text, without those
        # Python calls per cell. Quoted cells use the exact scalar rule above:
        # whitespace exposed by quote stripping must still count in decimals.
        suffixes = _DECIMAL_SUFFIX.findall("\n".join(present))
        decimals = max(map(len, suffixes), default=0)
    return numbers, valid, decimals


def _parse_racechrono_rows(log_lines, header_idx, col_specs, lap_number_idx, target_lap_str):
    """Parse bounded row chunks; return the unchanged per-lap timing metadata."""
    col_decimals = [0] * len(col_specs)
    chan_buffers = [([], []) for _ in col_specs]
    width = max((spec[0] for spec in col_specs), default=0) + 1
    lines = islice(log_lines, header_idx + 1, None)
    laps_timing = {}

    while True:
        rows = []
        lap_labels = []
        consumed = 0
        for line in islice(lines, _RACECHRONO_CHUNK_ROWS):
            consumed += 1
            values = line.strip("\n").split(",")
            if not values[0]:
                continue
            if lap_number_idx != -1 and lap_number_idx < len(values):
                lap_val = values[lap_number_idx].strip()
                if lap_val[:1] in ('"', "'") or lap_val[-1:] in ('"', "'"):
                    lap_val = lap_val.strip('"').strip("'")
                if target_lap_str and lap_val != target_lap_str:
                    continue
            else:
                # Historical behavior: missing lap cells bypass the filter.
                lap_val = "1"
            rows.append(values)
            lap_labels.append(lap_val)
        if not consumed:
            break
        if not rows:
            continue

        cells = np.full((len(rows), width), "", dtype=object)
        for i, row in enumerate(rows):
            n = min(len(row), width)
            cells[i, :n] = row[:n]
        del rows
        timestamps, time_valid, _ = _racechrono_numeric_column(
            cells[:, 0], track_decimals=False,
        )
        cells = cells[time_valid]
        for i, t in zip(np.flatnonzero(time_valid), timestamps, strict=True):
            lap_val = lap_labels[i]
            t = float(t)
            lap_info = laps_timing.get(lap_val)
            if lap_info is None:
                laps_timing[lap_val] = {"start_time": t, "end_time": t, "messages_count": 1}
            else:
                lap_info["end_time"] = t
                lap_info["messages_count"] += 1

        for k, (val_idx, _, factor, offset) in enumerate(col_specs):
            numbers, valid, decimals = _racechrono_numeric_column(cells[:, val_idx])
            col_decimals[k] = max(col_decimals[k], decimals)
            if not len(numbers):
                continue
            if factor != 1.0 or offset:
                # Separate operations preserve (raw + offset) * factor, including
                # signed zero, overflow and rounding; never fuse or reorder.
                with np.errstate(invalid="ignore", over="ignore", under="ignore"):
                    numbers = (numbers + offset) * factor
            ts_buf, val_buf = chan_buffers[k]
            ts_buf.append(timestamps[valid])
            val_buf.append(numbers)

    for k, (_, channel, _, _) in enumerate(col_specs):
        if col_decimals[k] > channel.decimals:
            channel.decimals = col_decimals[k]
        ts_buf, val_buf = chan_buffers[k]
        if ts_buf:
            channel.set_samples(np.concatenate(ts_buf), np.concatenate(val_buf))
    return laps_timing




def _parse_racechrono_beacons(log_lines, header_idx):
    """Collect beacon-marker times from pre-header lines."""
    header_beacons = []
    import csv
    for line in log_lines[:header_idx]:
        line_clean = line.strip().strip('"').strip("'")
        try:
            parts = [p.strip().strip('"').strip("'") for p in next(csv.reader([line_clean]))]
        except Exception:  # pragma: no cover - csv.reader rarely raises; split fallback
            parts = [p.strip().strip('"').strip("'") for p in line_clean.split(",")]
        if parts and parts[0].lower() == "beacon markers":
            for val in parts[1:]:
                try:
                    header_beacons.append(float(val))
                except ValueError:
                    pass

    return header_beacons

def _build_beacon_laps(header_beacons):
    """Build Out/Timed/In lap items from beacon times."""
    lap_items = []
    fastest_lap = None
    fastest_dur = math.inf
    start_t = 0.0
    total_beacons = len(header_beacons)
    for idx, btime in enumerate(header_beacons):
        dur = btime - start_t
        if dur < 1.0:
            start_t = btime
            continue

        if idx == 0:
            if dur > 15.0:
                lap_items.append({
                    "type": "Out Lap",
                    "lap_label": "Out Lap",
                    "lap_num": len(lap_items) + 1,
                    "start_time": start_t,
                    "end_time": btime,
                    "duration": dur,
                    "stint": 0,
                })
        elif idx == total_beacons - 1:
            if dur > 15.0:
                lap_items.append({
                    "type": "In Lap",
                    "lap_label": "In Lap",
                    "lap_num": len(lap_items) + 1,
                    "start_time": start_t,
                    "end_time": btime,
                    "duration": dur,
                    "stint": 0,
                })
        else:
            if dur >= 15.0:
                lap_num = len(lap_items) + 1
                lap_items.append({
                    "type": "Timed",
                    "lap_label": str(lap_num),
                    "lap_num": lap_num,
                    "start_time": start_t,
                    "end_time": btime,
                    "duration": dur,
                    "stint": 0,
                })
                if dur < fastest_dur:
                    fastest_dur = dur
                    fastest_lap = lap_num
        start_t = btime
    return lap_items, fastest_lap, fastest_dur

def _build_timing_laps(data_log, laps_timing):
    """Build Out/Timed/In lap items from per-lap timing metadata."""
    # Rows without a lap number (empty label) are real samples but not a lap.
    # Keep the bucket only when it is the sole source (lap-less file fallback);
    # otherwise it spans the whole session, sorts last, and unsorts markers.
    if "" in laps_timing and len(laps_timing) > 1:
        laps_timing = {k: v for k, v in laps_timing.items() if k != ""}
    lap_items = []
    fastest_lap = None
    fastest_dur = math.inf

    def lap_key(k):
        try:
            return (0, int(k), "")
        except ValueError:
            return (1, 0, str(k))

    sorted_lap_keys = sorted(laps_timing.keys(), key=lap_key)

    # Determine base start time and total duration using relative timestamps
    first_key = sorted_lap_keys[0]
    base_time = laps_timing[first_key]["start_time"]

    total_duration = 0.0
    if data_log.channels:
        any_ch = next(iter(data_log.channels.values()))
        if any_ch.messages:
            total_duration = any_ch.messages[-1].timestamp - any_ch.messages[0].timestamp

    # Convert all lap start/end times to relative time from session start (0.0s)
    rel_laps = []
    for k in sorted_lap_keys:
        info = laps_timing[k]
        s_rel = info["start_time"] - base_time
        e_rel = info["end_time"] - base_time
        dur = e_rel - s_rel
        rel_laps.append((k, s_rel, e_rel, dur))

    # Filter valid timed laps (duration >= 20.0s)
    valid_timed = [item for item in rel_laps if item[3] >= 20.0]

    if not valid_timed:
        # Fallback: treat entire session as 1 timed lap
        lap_items.append({
            "type": "Timed",
            "lap_label": "1",
            "lap_num": 1,
            "start_time": 0.0,
            "end_time": total_duration,
            "duration": total_duration,
            "stint": 0,
        })
    else:
        # 1. Out Lap (if leading non-timed padding > 15.0s)
        first_start = valid_timed[0][1]
        if first_start > 15.0:
            lap_items.append({
                "type": "Out Lap",
                "lap_label": "Out Lap",
                "lap_num": 1,
                "start_time": 0.0,
                "end_time": first_start,
                "duration": first_start,
                "stint": 0,
            })

        # 2. Timed Laps
        for k, s, e, dur in valid_timed:
            lap_num = len(lap_items) + 1
            lap_items.append({
                "type": "Timed",
                "lap_label": str(k),
                "lap_num": lap_num,
                "start_time": s,
                "end_time": e,
                "duration": dur,
                "stint": 0,
            })
            if dur < fastest_dur:
                fastest_dur = dur
                fastest_lap = lap_num

        # 3. In Lap (if trailing non-timed padding > 15.0s)
        last_end = valid_timed[-1][2]
        if total_duration - last_end > 15.0:
            in_dur = total_duration - last_end
            lap_items.append({
                "type": "In Lap",
                "lap_label": "In Lap",
                "lap_num": len(lap_items) + 1,
                "start_time": last_end,
                "end_time": total_duration,
                "duration": in_dur,
                "stint": 0,
            })
    return lap_items, fastest_lap, fastest_dur


def _normalize_fragment_clock(data_log):
    """Keep fragment-local elapsed counters out of the continuous LD clock."""
    clock = data_log.channels.get(CH_RUNNING_TIME)
    if clock is None or len(clock.values) < 2 or not np.isfinite(clock.values[0]):
        return
    continuous = clock.timestamps - clock.timestamps[0] + clock.values[0]
    if np.allclose(clock.values, continuous, rtol=0, atol=0.01):
        return
    # Preserve the exported recorder counters for inspection; they can reset
    # after pauses even though the CSV's Unix timestamp axis remains monotonic.
    source_name = "RaceChrono Elapsed Time"
    suffix = 1
    while source_name in data_log.channels:
        source_name = f"RaceChrono Elapsed Time {suffix}"
        suffix += 1
    data_log.add_channel(source_name, clock.units, float, clock.decimals)
    data_log.channels[source_name].set_samples(clock.timestamps, clock.values)
    clock.set_samples(clock.timestamps, continuous)


def parse_racechrono_log(data_log, log_lines, target_lap=None):
    """ Creates channels populated with messages from a RaceChrono CSV log file.

    This maps standard RaceChrono columns to MoTeC-compatible names and units.

    log_lines: List, containing CSV log lines
    target_lap: String, int, or None. If None or 'all', processes all laps in the session.
    """
    data_log.clear()
    data_log.laps_info = {}
    file_p = getattr(data_log, "log_file_path", "")
    data_log.datetime = data_log._extract_datetime_from_text(log_lines, file_p)
    data_log._extract_metadata(log_lines, file_p)

    if not log_lines:
        return

    header_idx = _find_racechrono_header(log_lines)
    if header_idx == -1:
        return

    header = log_lines[header_idx].strip("\n")
    # Split and strip any quotes from header names
    raw_headers = [h.strip().strip('"').strip("'") for h in header.split(",")]

    unit_row = _read_racechrono_units(log_lines, header_idx)

    channel_names = raw_headers[1:]

    is_aim_csv = any(
        "AiM CSV File" in line for line in log_lines[:header_idx + 1]
    )
    col_specs, lap_number_idx = _build_racechrono_columns(
        data_log, channel_names, unit_row, is_aim_csv=is_aim_csv,
    )

    # Parse target_lap filter if specified
    target_lap_str = None
    if target_lap is not None and str(target_lap).lower() != "all":
        target_lap_str = str(target_lap).strip()

    # Track lap timing metadata
    laps_timing = _parse_racechrono_rows(log_lines, header_idx, col_specs, lap_number_idx, target_lap_str)
    if any(_norm_header(name) == "session fragment #" for name in channel_names):
        _normalize_fragment_clock(data_log)
    # Fallback: derive Chassis Yaw Rate from GPS Heading derivative if missing
    derive_yaw_rate_from_gps_heading(data_log)

    # Construct laps_info summary (with Out Lap and In Lap)
    header_beacons = _parse_racechrono_beacons(log_lines, header_idx)
    if header_beacons:
        lap_items, fastest_lap, fastest_dur = _build_beacon_laps(header_beacons)
        data_log.laps_info = {
            "laps": lap_items,
            "total_laps": len(lap_items),
            "fastest_lap": fastest_lap if fastest_lap is not None else 1,
            "fastest_time": fastest_dur if fastest_dur != math.inf else 0.0,
        }
    elif laps_timing:
        lap_items, fastest_lap, fastest_dur = _build_timing_laps(data_log, laps_timing)
        data_log.laps_info = {
            "laps": lap_items,
            "total_laps": len(lap_items),
            "fastest_lap": fastest_lap if fastest_lap is not None else 1,
            "fastest_time": fastest_dur if fastest_dur != math.inf else 0.0,
        }
    # Cleanup channels without any data
    empty_channels = [name for name, ch in data_log.channels.items() if not ch.messages]
    for name in empty_channels:
        del data_log.channels[name]
