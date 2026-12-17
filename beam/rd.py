"""一帧 32 脉冲：慢时间 FFT 得到距离–多普勒图。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from beam.echo import BANDWIDTH_HZ, SPEED_M_S
from beam.speed import CARRIER_HZ, PRI_S

N_CHIRPS = 32
RANGE_MIN_M = 40.0
RANGE_MAX_M = 520.0
N_RANGE = 96
_MIN_SPEED = -80.0
_MAX_SPEED = 80.0
CFAR_GUARD = 1
CFAR_REF = 4


@dataclass(frozen=True)
class Rd:
    range_m: float
    speed_m_s: float
    amplitude: float
    range2_m: float | None
    speed2_m_s: float
    amplitude2: float
    noise_level: float
    k: float
    doppler_hz: float
    resolution_m: float
    velocity_resolution_m_s: float
    unambiguous_velocity_m_s: float
    coherence_gain_db: float
    peak_range_m: float
    peak_velocity_m_s: float
    apparent_velocity_m_s: float
    apparent_velocity2_m_s: float
    velocity_folded: bool
    velocity2_folded: bool
    cut_range_index: int
    cut_doppler_index: int
    cut_power: float
    noise_est: float
    threshold: float
    detected: bool
    n_range: int
    n_doppler: int
    range_m_axis: tuple[float, ...]
    velocity_m_s: tuple[float, ...]
    db: tuple[tuple[float, ...], ...]


def _ca_cfar_1d(power: np.ndarray, cut: int, guard: int, ref: int, k: float) -> tuple[float, float, bool]:
    samples = []
    for side in (-1, 1):
        for offset in range(guard + 1, guard + ref + 1):
            index = cut + side * offset
            if 0 <= index < len(power):
                samples.append(float(power[index]))
    if not samples:
        est = float(np.mean(power))
    else:
        est = sum(samples) / len(samples)
    threshold = k * est
    cut_power = float(power[cut])
    return est, threshold, cut_power > threshold


def _target_power(
    range_axis: np.ndarray,
    distance: float,
    speed: float,
    level: float,
    sigma_r: float,
    wavelength: float,
) -> np.ndarray:
    range_profile = level * np.exp(-0.5 * ((range_axis - distance) / sigma_r) ** 2)
    doppler = 2.0 * speed / wavelength
    pulses = np.arange(N_CHIRPS)
    slow_time = np.exp(1j * 2.0 * np.pi * doppler * PRI_S * pulses)
    cube = np.outer(slow_time, range_profile)
    spectrum = np.fft.fftshift(np.fft.fft(cube, axis=0), axes=0)
    return np.abs(spectrum) ** 2


def _index_nearest(axis: np.ndarray, value: float) -> int:
    return int(np.argmin(np.abs(axis - value)))


def alias_velocity_m_s(speed_m_s: float, v_unambig: float) -> float:
    """慢时间 FFT 可分辨窗内的折叠速度（±v_unambig）。"""
    span = 2.0 * v_unambig
    if span <= 0:
        return float(speed_m_s)
    wrapped = math.fmod(float(speed_m_s) + v_unambig, span)
    if wrapped < 0:
        wrapped += span
    return wrapped - v_unambig


def from_rd(
    range_m: float,
    speed_m_s: float,
    amplitude: float = 1.0,
    noise: float = 0.08,
    k: float = 3.0,
    range2_m: float | None = None,
    speed2_m_s: float = 0.0,
    amplitude2: float = 0.0,
) -> Rd:
    distance = float(range_m)
    speed = float(speed_m_s)
    level = float(amplitude)
    floor = float(noise)
    factor = float(k)
    if distance < RANGE_MIN_M or distance > RANGE_MAX_M:
        raise ValueError(f"距离必须在 {RANGE_MIN_M:.0f} 到 {RANGE_MAX_M:.0f} m")
    if speed < _MIN_SPEED or speed > _MAX_SPEED:
        raise ValueError("速度必须在 -80 到 80 m/s")
    if level < 0.1 or level > 1.0:
        raise ValueError("幅度必须在 0.1 到 1")
    if floor < 0.0 or floor > 0.5:
        raise ValueError("底噪必须在 0 到 0.5 之间")
    if factor < 1.0 or factor > 10.0:
        raise ValueError("倍数 k 必须在 1 到 10 之间")

    second_level = float(amplitude2)
    second_range = None if range2_m is None else float(range2_m)
    second_speed = float(speed2_m_s)
    if second_level > 0.05:
        if second_range is None:
            raise ValueError("开启目标 2 需要 range2_m")
        if second_range < RANGE_MIN_M or second_range > RANGE_MAX_M:
            raise ValueError(f"目标 2 距离必须在 {RANGE_MIN_M:.0f} 到 {RANGE_MAX_M:.0f} m")
        if second_speed < _MIN_SPEED or second_speed > _MAX_SPEED:
            raise ValueError("目标 2 速度必须在 -80 到 80 m/s")
        if second_level > 1.0:
            raise ValueError("目标 2 幅度必须在 0 到 1")
    else:
        second_level = 0.0
        second_range = None

    wavelength = SPEED_M_S / CARRIER_HZ
    doppler = 2.0 * speed / wavelength
    resolution = SPEED_M_S / (2.0 * BANDWIDTH_HZ)
    v_res = wavelength / (2.0 * N_CHIRPS * PRI_S)
    v_unambig = wavelength / (4.0 * PRI_S)
    gain = 10.0 * math.log10(N_CHIRPS)

    range_axis = np.linspace(RANGE_MIN_M, RANGE_MAX_M, N_RANGE)
    sigma_r = max(resolution / 1.18, 1.0)

    power = _target_power(range_axis, distance, speed, level, sigma_r, wavelength)
    if second_range is not None and second_level > 0.05:
        power = power + _target_power(
            range_axis, second_range, second_speed, second_level, sigma_r, wavelength
        )

    freqs = np.fft.fftshift(np.fft.fftfreq(N_CHIRPS, PRI_S))
    velocity_axis = freqs * wavelength / 2.0

    peak_flat = int(np.argmax(power))
    peak_pulse, peak_range = np.unravel_index(peak_flat, power.shape)

    peak = float(np.max(power))
    power_norm = power / peak if peak > 0 else power
    power_map = power_norm.T + floor

    apparent_v = alias_velocity_m_s(speed, v_unambig)
    folded = abs(speed) > v_unambig + 0.05
    apparent_v2 = alias_velocity_m_s(second_speed, v_unambig) if second_range is not None else 0.0
    folded2 = second_range is not None and abs(second_speed) > v_unambig + 0.05

    cut_ri = _index_nearest(range_axis, distance)
    cut_vi = _index_nearest(velocity_axis, apparent_v)
    range_line = power_map[:, cut_vi]
    noise_est, threshold, detected = _ca_cfar_1d(
        range_line, cut_ri, CFAR_GUARD, CFAR_REF, factor
    )
    cut_power = float(range_line[cut_ri])

    eps = float(np.max(power_map)) * 1e-8
    power_db = 10.0 * np.log10(np.maximum(power_map, eps) / np.max(power_map))
    db_rows = tuple(
        tuple(round(float(value), 2) for value in row) for row in power_db
    )

    return Rd(
        range_m=distance,
        speed_m_s=speed,
        amplitude=level,
        range2_m=second_range,
        speed2_m_s=second_speed if second_range is not None else 0.0,
        amplitude2=second_level,
        noise_level=floor,
        k=factor,
        doppler_hz=doppler,
        resolution_m=resolution,
        velocity_resolution_m_s=v_res,
        unambiguous_velocity_m_s=v_unambig,
        coherence_gain_db=gain,
        peak_range_m=float(range_axis[peak_range]),
        peak_velocity_m_s=float(velocity_axis[peak_pulse]),
        apparent_velocity_m_s=apparent_v,
        apparent_velocity2_m_s=apparent_v2,
        velocity_folded=folded,
        velocity2_folded=folded2,
        cut_range_index=cut_ri,
        cut_doppler_index=cut_vi,
        cut_power=cut_power,
        noise_est=noise_est,
        threshold=threshold,
        detected=detected,
        n_range=N_RANGE,
        n_doppler=N_CHIRPS,
        range_m_axis=tuple(round(float(value), 1) for value in range_axis),
        velocity_m_s=tuple(round(float(value), 2) for value in velocity_axis),
        db=db_rows,
    )