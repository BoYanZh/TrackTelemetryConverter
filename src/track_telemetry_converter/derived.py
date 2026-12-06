"""Vehicle dynamics & math channel derivation (extracted from DataLog methods)."""

from __future__ import annotations

import numpy as np

from .channels import (
    CH_ACCELERATOR_POS,
    CH_BRAKE_POS,
    CH_BRAKE_PRESS,
    CH_CG_ACCEL_LAT,
    CH_CG_ACCEL_LAT_SMOOTH,
    CH_CG_ACCEL_LON,
    CH_CG_ACCEL_LON_SMOOTH,
    CH_G_COMBINED,
    CH_GPS_HEADING,
    CH_GPS_LATITUDE,
    CH_GPS_LONGITUDE,
    CH_GROUND_SPEED,
    CH_STEERING_ANGLE,
    CH_THROTTLE_POS,
    CH_YAW_RATE,
)

DEFAULT_GEAR_RATIO_THRESHOLDS_MT = (100.0, 64.0, 47.0, 38.0, 30.0, 20.0)
DEFAULT_GEAR_RATIO_THRESHOLDS_AT = (90.0, 57.0, 40.0, 28.0, 21.0, 15.0)
# Gear derivation is opt-in: no default thresholds. Pass explicit
# gear_ratio_thresholds or gearbox="mt"/"at" to enable it.
DEFAULT_GEAR_RATIO_THRESHOLDS = None
GEARBOX_PRESETS = {
    "mt": DEFAULT_GEAR_RATIO_THRESHOLDS_MT,
    "at": DEFAULT_GEAR_RATIO_THRESHOLDS_AT,
}
def calculate_math_channels(data_log, g_source="auto", gear_ratio_thresholds=None, gearbox=None):
    """
    g_source: "auto" (default), "sensor", or "calc"
      - "auto": Use raw IMU sensor G channels if present; otherwise derive from GPS.
      - "sensor": Only use raw IMU sensor G channels. Do not derive G from GPS.
      - "calc": Force deriving G channels from GPS Speed + Yaw Rate, overriding sensor channels.
    """
    derive_yaw_rate_from_gps_heading(data_log)

    if g_source == "calc":
        if CH_CG_ACCEL_LAT in data_log.channels:
            del data_log.channels[CH_CG_ACCEL_LAT]
        if CH_CG_ACCEL_LON in data_log.channels:
            del data_log.channels[CH_CG_ACCEL_LON]
        derive_cg_accel_lateral(data_log, force=True)
        derive_cg_accel_longitudinal(data_log, force=True)
    elif g_source == "sensor":
        pass
    else:  # "auto"
        derive_cg_accel_lateral(data_log, force=False)
        derive_cg_accel_longitudinal(data_log, force=False)

    derive_smoothed_accel(data_log)
    calculate_g_sum(data_log)
    derive_brake_pos(data_log)
    # Mirror before rates so pedal-sourced files keep the same Throttle Pos
    # Rate they had when the pedal was (mis)labeled Throttle Pos at parse.
    mirror_throttle_accel(data_log)
    calculate_input_rates(data_log)
    if gear_ratio_thresholds is None and gearbox is not None:
        gear_ratio_thresholds = GEARBOX_PRESETS.get(str(gearbox).lower())
    if gear_ratio_thresholds is not None:
        derive_gear_from_rpm_speed(data_log, ratio_thresholds=gear_ratio_thresholds)


def derive_gear_from_rpm_speed(data_log, ratio_thresholds=None):
    """Derive integer Gear (1-6) from timestamp-aligned RPM/speed ratios."""
    from .channels import CH_ENGINE_RPM, CH_GEAR, CH_GROUND_SPEED
    if CH_GEAR in data_log.channels:
        return
    if CH_ENGINE_RPM not in data_log.channels or CH_GROUND_SPEED not in data_log.channels:
        return
    rpm_chan = data_log.channels[CH_ENGINE_RPM]
    spd_chan = data_log.channels[CH_GROUND_SPEED]
    if len(rpm_chan.messages) < 2 or len(spd_chan.messages) < 2:
        return

    rpm_times = np.asarray(rpm_chan.timestamps, dtype=np.float64)
    rpm_values = np.asarray(rpm_chan.values, dtype=np.float64)
    order = np.argsort(rpm_times, kind="stable")
    rpm_times = rpm_times[order]
    rpm_values = rpm_values[order]
    keep = np.concatenate([rpm_times[1:] != rpm_times[:-1], [True]])
    rpm_times = rpm_times[keep]
    rpm_values = rpm_values[keep]
    if len(rpm_times) < 2:
        return

    speed_times = np.asarray(spd_chan.timestamps, dtype=np.float64)
    speed_values = np.asarray(spd_chan.values, dtype=np.float64)
    order = np.argsort(speed_times, kind="stable")
    speed_times = speed_times[order]
    speed_values = speed_values[order]
    keep = np.concatenate([speed_times[1:] != speed_times[:-1], [True]])
    speed_times = speed_times[keep]
    speed_values = speed_values[keep]
    overlap = (speed_times >= rpm_times[0]) & (speed_times <= rpm_times[-1])
    if np.count_nonzero(overlap) < 2:
        return

    t_arr = speed_times[overlap]
    spd_vals = speed_values[overlap].copy()
    rpm_vals = np.interp(t_arr, rpm_times, rpm_values)
    if spd_chan.units == "mph":
        spd_vals *= 1.60934
    elif spd_chan.units == "m/s":
        spd_vals *= 3.6

    thresholds = ratio_thresholds
    if thresholds is None:
        thresholds = data_log.metadata.get("gear_ratio_thresholds")
    if thresholds is None:
        return
    thresholds = np.asarray(thresholds, dtype=np.float64)
    if thresholds.shape != (6,) or not np.all(np.diff(thresholds) < 0):
        raise ValueError("gear ratio thresholds must contain six strictly descending values")

    ratios = np.zeros(len(t_arr), dtype=np.float64)
    mask = (spd_vals > 5.0) & (rpm_vals > 500.0)
    ratios[mask] = rpm_vals[mask] / spd_vals[mask]

    gear_vals = np.zeros(len(t_arr), dtype=np.float64)
    unassigned = mask.copy()
    for gear, threshold in enumerate(thresholds, start=1):
        selected = unassigned & (ratios > threshold)
        gear_vals[selected] = float(gear)
        unassigned[selected] = False

    data_log.add_channel(CH_GEAR, "", float, 0)
    data_log.channels[CH_GEAR].set_samples(t_arr, gear_vals)


def derive_smoothed_accel(data_log, window_sec=0.5):
    """ Derive 0.5s moving average smoothed G channels for clean G-G diagrams in MoTeC. """
    for raw_name, smooth_name in [(CH_CG_ACCEL_LAT, CH_CG_ACCEL_LAT_SMOOTH),
                                  (CH_CG_ACCEL_LON, CH_CG_ACCEL_LON_SMOOTH)]:
        if raw_name in data_log.channels and smooth_name not in data_log.channels:
            ch = data_log.channels[raw_name]
            if len(ch.timestamps) < 5:
                continue
            freq = ch.avg_frequency()
            w = max(1, int(window_sec * freq))
            vals = np.ascontiguousarray(ch.values, dtype=np.float64)

            padded = np.pad(vals, (w // 2, w - 1 - w // 2), mode="edge")
            windows = np.lib.stride_tricks.sliding_window_view(padded, w)
            smoothed = np.mean(windows, axis=1)[:len(vals)]

            data_log.add_channel(smooth_name, ch.units, float, ch.decimals)
            data_log.channels[smooth_name].set_samples(
                np.ascontiguousarray(ch.timestamps, dtype=np.float64), smoothed,
            )


def derive_cg_accel_lateral(data_log, force=False):
    if not force and CH_CG_ACCEL_LAT in data_log.channels:
        return
    if CH_GROUND_SPEED not in data_log.channels or CH_YAW_RATE not in data_log.channels:
        return
    spd_chan = data_log.channels[CH_GROUND_SPEED]
    yaw_chan = data_log.channels[CH_YAW_RATE]
    n = len(spd_chan.timestamps)
    if n < 1:
        return
    t_arr = np.ascontiguousarray(spd_chan.timestamps, dtype=np.float64)
    spd_vals = np.ascontiguousarray(spd_chan.values, dtype=np.float64)
    vx_ms = spd_vals / 3.6 if spd_chan.units == "km/h" else spd_vals
    yr_rad = np.radians(np.ascontiguousarray(yaw_chan.values, dtype=np.float64))
    ay = (vx_ms * yr_rad) / 9.80665
    data_log.add_channel(CH_CG_ACCEL_LAT, "G", float, 2)
    data_log.channels[CH_CG_ACCEL_LAT].set_samples(t_arr, ay)


def derive_cg_accel_longitudinal(data_log, force=False):
    if not force and CH_CG_ACCEL_LON in data_log.channels:
        return
    if CH_GROUND_SPEED not in data_log.channels:
        return
    spd_chan = data_log.channels[CH_GROUND_SPEED]
    n = len(spd_chan.timestamps)
    if n < 2:
        return
    t_arr = np.ascontiguousarray(spd_chan.timestamps, dtype=np.float64)
    spd_vals = np.ascontiguousarray(spd_chan.values, dtype=np.float64)
    vx_ms = spd_vals / 3.6 if spd_chan.units == "km/h" else spd_vals
    ax = np.gradient(vx_ms, t_arr) / 9.80665
    data_log.add_channel(CH_CG_ACCEL_LON, "G", float, 2)
    data_log.channels[CH_CG_ACCEL_LON].set_samples(t_arr, ax)


def calculate_g_sum(data_log):
    if CH_CG_ACCEL_LON not in data_log.channels or CH_CG_ACCEL_LAT not in data_log.channels:
        return
    lon_chan = data_log.channels[CH_CG_ACCEL_LON]
    lat_chan = data_log.channels[CH_CG_ACCEL_LAT]
    n = min(len(lon_chan.timestamps), len(lat_chan.timestamps))
    if n < 2:
        return
    time_g = np.ascontiguousarray(lon_chan.timestamps[:n], dtype=np.float64)
    ax = np.ascontiguousarray(lon_chan.values[:n], dtype=np.float64)
    ay_g = np.ascontiguousarray(lat_chan.values[:n], dtype=np.float64)
    g_sum = np.sqrt(ax ** 2 + ay_g ** 2)
    data_log.add_channel(CH_G_COMBINED, "G", float, 2)
    data_log.channels[CH_G_COMBINED].set_samples(time_g, g_sum)


def derive_brake_pos(data_log):
    if CH_BRAKE_PRESS not in data_log.channels or CH_BRAKE_POS in data_log.channels:
        return
    press_chan = data_log.channels[CH_BRAKE_PRESS]
    n = len(press_chan.timestamps)
    if n < 1:
        return
    time_p = np.ascontiguousarray(press_chan.timestamps, dtype=np.float64)
    press_vals = np.ascontiguousarray(press_chan.values, dtype=np.float64)
    if press_chan.units == "bar":
        press_vals = press_vals * 100.0
    bpos = np.clip(press_vals / 96.0, 0.0, 100.0)
    data_log.add_channel(CH_BRAKE_POS, "%", float, 2)
    data_log.channels[CH_BRAKE_POS].set_samples(time_p, bpos)


def calculate_input_rates(data_log):
    calculate_rate(data_log, CH_STEERING_ANGLE, "deg/s")
    calculate_rate(data_log, CH_THROTTLE_POS, "%/s")
    calculate_rate(data_log, CH_BRAKE_POS, "%/s")


def mirror_throttle_accel(data_log):
    if CH_THROTTLE_POS not in data_log.channels and CH_ACCELERATOR_POS in data_log.channels:
        src = data_log.channels[CH_ACCELERATOR_POS]
        data_log.add_channel(CH_THROTTLE_POS, "%", float, src.decimals)
        data_log.channels[CH_THROTTLE_POS].set_samples(
            np.ascontiguousarray(src.timestamps, dtype=np.float64).copy(),
            np.ascontiguousarray(src.values, dtype=np.float64).copy(),
        )


def calculate_rate(data_log, channel_name, unit):
    """ Helper to calculate the rate of change for a channel. """
    if channel_name in data_log.channels:
        chan = data_log.channels[channel_name]
        vals = np.ascontiguousarray(chan.values, dtype=np.float64)
        times = np.ascontiguousarray(chan.timestamps, dtype=np.float64)
        if len(times) < 2:
            return
        rate = np.zeros(len(times))
        dt = np.diff(times)
        dt[dt == 0] = 0.001  # Prevent div by zero
        rate[1:] = np.diff(vals) / dt

        new_name = channel_name + " Rate"
        data_log.add_channel(new_name, unit, float, 2)
        data_log.channels[new_name].set_samples(times.copy(), rate)


def hold_last_valid(values, valid):
    """Forward-fill invalid samples with the last valid value; head back-fills.

    Vectorized form of the per-sample "hold last" loops: positions holding
    ``False`` in ``valid`` take the most recent valid value, and a leading
    invalid run takes the first valid value. With no valid sample the input
    is returned unchanged.
    """
    values = np.asarray(values, dtype=float)
    valid = np.asarray(valid, dtype=bool)
    if values.size == 0 or not np.any(valid):
        return np.array(values, dtype=float, copy=True)
    idx = np.where(valid, np.arange(values.size), -1)
    np.maximum.accumulate(idx, out=idx)
    idx[idx < 0] = int(np.argmax(valid))
    return values[idx]


def course_heading_from_gps(lat, lon):
    """Course heading (deg, 0=N) within independent finite position runs.

    Hold the last moving heading across standstill (back-fill an initial
    standstill), but never across missing positions. Wholly stationary runs
    retain the zero-heading fallback; isolated positions have no course.
    """
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    finite = np.isfinite(lat) & np.isfinite(lon)
    heading = np.full_like(lat, np.nan)
    edges = np.flatnonzero(np.diff(np.concatenate(([False], finite, [False]))))
    for start, end in edges.reshape(-1, 2):
        if end - start < 2:
            continue
        lat_run, lon_run = lat[start:end], lon[start:end]
        lat0 = float(np.median(lat_run))
        lon0 = float(np.median(lon_run))
        x = np.radians(lon_run - lon0) * 6371000.0 * np.cos(np.radians(lat0))
        y = np.radians(lat_run - lat0) * 6371000.0
        dx, dy = np.gradient(x), np.gradient(y)
        moving = np.hypot(dx, dy) > 0.01
        raw = np.degrees(np.arctan2(dx, dy)) % 360.0
        heading[start:end] = (
            np.round(hold_last_valid(raw, moving), 3) if np.any(moving) else 0.0
        )
    return heading


def ensure_gps_heading(data_log):
    """Derive course heading from GPS positions when the log records none.

    Runs on the resampled common clock (call after DataLog.resample): fills
    the GPS Heading channel so beacon detection, --direction-suffix, yaw
    rate derivation and exports behave the same for heading-less logs.
    Returns True when a channel was added.
    """
    if CH_GPS_HEADING in data_log.channels:
        return False
    lat_ch = data_log.channels.get(CH_GPS_LATITUDE)
    lon_ch = data_log.channels.get(CH_GPS_LONGITUDE)
    if lat_ch is None or lon_ch is None:
        return False
    lat_t = np.ascontiguousarray(lat_ch.timestamps, dtype=np.float64)
    lat_v = np.ascontiguousarray(lat_ch.values, dtype=np.float64)
    lon_t = np.ascontiguousarray(lon_ch.timestamps, dtype=np.float64)
    lon_v = np.ascontiguousarray(lon_ch.values, dtype=np.float64)
    if lat_t.size < 2 or lon_t.size < 2:
        return False
    if lon_t.shape != lat_t.shape or not np.array_equal(lon_t, lat_t):
        finite = np.isfinite(lon_t) & np.isfinite(lon_v)
        if int(np.sum(finite)) < 2:
            return False
        lon_v = np.interp(lat_t, lon_t[finite], lon_v[finite], left=np.nan, right=np.nan)
    heading = course_heading_from_gps(lat_v, lon_v)
    data_log.add_channel(CH_GPS_HEADING, "deg", float, 3)
    data_log.channels[CH_GPS_HEADING].set_samples(np.asarray(lat_t), heading)
    data_log.metadata["gps_heading_synthetic"] = True
    return True


def derive_yaw_rate_from_gps_heading(data_log):
    """Derive positive-left yaw independently within finite heading runs.

    Missing headings/times and runs with fewer than two distinct times have
    no measurable derivative. Keep them NaN; neither differentiation nor
    smoothing may bridge those gaps or backward clock jumps. For adjacent
    duplicate times, the last heading wins for derivation only, and the rate
    is mapped back to every original row without changing recorded samples.
    """
    if CH_YAW_RATE in data_log.channels:
        return
    gps_h_chan = data_log.channels.get(CH_GPS_HEADING)
    if not gps_h_chan or len(gps_h_chan.timestamps) == 0:
        return
    times = np.ascontiguousarray(gps_h_chan.timestamps, dtype=np.float64)
    headings = np.ascontiguousarray(gps_h_chan.values, dtype=np.float64)
    yaw_rate_val = np.full_like(headings, np.nan)
    # Keep the channel's smoothing cadence on supported clocks. An invalid
    # clock has no global cadence, so use unsmoothed local derivatives instead.
    freq = gps_h_chan.avg_frequency() if np.all(np.isfinite(times)) else 0.0
    w = max(1, int(0.2 * freq))
    valid = np.isfinite(headings) & np.isfinite(times)
    reset = times[1:] < times[:-1]
    starts = np.flatnonzero(valid & np.concatenate(([True], ~valid[:-1] | reset)))
    ends = np.flatnonzero(valid & np.concatenate((~valid[1:] | reset, [True]))) + 1
    for start, end in zip(starts, ends, strict=True):
        run_times = times[start:end]
        # Last observation at a time wins. Do not unwrap discarded headings:
        # a conflicting duplicate can otherwise introduce a spurious full turn.
        last = np.flatnonzero(np.concatenate((run_times[1:] != run_times[:-1], [True])))
        if len(last) < 2:
            continue
        h_unwrapped = np.unwrap(np.radians(headings[start:end][last]))
        h_deg = np.degrees(h_unwrapped)
        # GPS bearings increase clockwise, opposite to the chassis yaw sign.
        rate = -np.gradient(h_deg, run_times[last])
        if len(rate) >= w and w > 1:
            padded = np.pad(rate, (w // 2, w - 1 - w // 2), mode="edge")
            rate = np.mean(np.lib.stride_tricks.sliding_window_view(padded, w), axis=1)[:len(rate)]
        yaw_rate_val[start:end] = np.repeat(rate, np.diff(np.concatenate(([-1], last))))
    spd_chan = data_log.channels.get(CH_GROUND_SPEED)
    if spd_chan and len(spd_chan.timestamps) == len(times):
        v_vals = np.ascontiguousarray(spd_chan.values, dtype=np.float64)
        if spd_chan.units == "mph":
            v_vals = v_vals * 1.60934
        yaw_rate_val[(v_vals < 5.0) & np.isfinite(yaw_rate_val)] = 0.0
    yaw_rate_val = np.clip(yaw_rate_val, -150.0, 150.0)
    data_log.add_channel(CH_YAW_RATE, "deg/s", float, 2)
    data_log.channels[CH_YAW_RATE].set_samples(times.copy(), yaw_rate_val)
    data_log.metadata["yaw_rate_source"] = "gps_heading_derivative"
    data_log.metadata["yaw_axis_sign_verified"] = False


# Backward compatibility aliases
_derive_smoothed_accel = derive_smoothed_accel
_derive_cg_accel_lateral = derive_cg_accel_lateral
_derive_cg_accel_longitudinal = derive_cg_accel_longitudinal
_calculate_g_sum = calculate_g_sum
_derive_brake_pos = derive_brake_pos
_calculate_input_rates = calculate_input_rates
_mirror_throttle_accel = mirror_throttle_accel
_calculate_rate = calculate_rate
_derive_yaw_rate_from_gps_heading = derive_yaw_rate_from_gps_heading
