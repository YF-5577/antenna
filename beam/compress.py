"""LFM 匹配滤波 → 距离像。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from beam.echo import BANDWIDTH_HZ, CHIRP_S, SPEED_M_S

FS_HZ = 20e6
MAX_RANGE_M = 2000.0
MAX_PROFILE_POINTS = 480
LISTEN_S = 2.0 * MAX_RANGE_M / SPEED_M_S + CHIRP_S + 5e-6


@dataclass(frozen=True)
class Compress:
    range_m: float
    amplitude: float
    delay_s: float
    window: bool
    resolution_m: float
    compression_gain_db: float
    peak_range_m: float
    peak_sidelobe_db: float
    range_m_axis: tuple[float, ...]
    db: tuple[float, ...]


@lru_cache(maxsize=2)
def _templates(window: bool) -> tuple[np.ndarray, np.ndarray, int]:
    chirp_count = max(int(round(CHIRP_S * FS_HZ)), 8)
    if window:
        taper = np.hanning(chirp_count)
    else:
        taper = np.ones(chirp_count)
    times = np.arange(chirp_count, dtype=np.float64) / FS_HZ
    slope = BANDWIDTH_HZ / CHIRP_S
    phase = np.pi * slope * times * times
    transmit = taper * np.exp(1j * phase)
    matched = np.conj(transmit[::-1])
    return transmit, matched, chirp_count


def _correlate_fft(received: np.ndarray, matched: np.ndarray) -> np.ndarray:
    total = len(received) + len(matched) - 1
    n_fft = 1 << (total - 1).bit_length()
    spectrum = np.fft.fft(received, n_fft) * np.fft.fft(matched, n_fft)
    return np.abs(np.fft.ifft(spectrum))[:total]


def _peak_sidelobe_db(magnitude: np.ndarray, peak_index: int, guard: int) -> float:
    peak = float(magnitude[peak_index])
    if peak <= 0.0:
        return 0.0
    mask = np.ones(len(magnitude), dtype=bool)
    lo = max(0, peak_index - guard)
    hi = min(len(magnitude), peak_index + guard + 1)
    mask[lo:hi] = False
    rest = magnitude[mask]
    if rest.size == 0:
        return -60.0
    best = float(np.max(rest))
    if best <= 1e-12:
        return -60.0
    return 20.0 * math.log10(best / peak)


def _decimate(axis: list[float], profile: list[float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    if len(axis) <= MAX_PROFILE_POINTS:
        return tuple(axis), tuple(profile)
    step = max(1, len(axis) // MAX_PROFILE_POINTS)
    pick = range(0, len(axis), step)
    return tuple(axis[index] for index in pick), tuple(profile[index] for index in pick)


def from_compress(
    range_m: float,
    amplitude: float = 1.0,
    window: bool = False,
) -> Compress:
    distance = float(range_m)
    level = float(amplitude)
    if distance < 0.0 or distance > 3000.0:
        raise ValueError("距离必须在 0 到 3000 m")
    if level < 0.0 or level > 1.0:
        raise ValueError("幅度必须在 0 到 1")

    transmit, matched, chirp_count = _templates(window)
    listen_count = max(int(round(LISTEN_S * FS_HZ)), chirp_count + 8)
    delay = 2.0 * distance / SPEED_M_S
    delay_samples = int(round(delay * FS_HZ))

    received = np.zeros(listen_count, dtype=np.complex128)
    end = min(delay_samples + chirp_count, listen_count)
    if delay_samples < end:
        length = end - delay_samples
        received[delay_samples:end] = level * transmit[:length]

    magnitude = _correlate_fft(received, matched)
    peak_index = int(np.argmax(magnitude))
    peak_delay = (peak_index - (len(matched) - 1)) / FS_HZ
    peak_range = peak_delay * SPEED_M_S / 2.0

    matched_len = len(matched)
    axis: list[float] = []
    profile: list[float] = []
    max_db = -1e9
    for index in range(chirp_count, len(magnitude) - chirp_count):
        delay_s = (index - (matched_len - 1)) / FS_HZ
        if delay_s < 0.0:
            continue
        range_bin = delay_s * SPEED_M_S / 2.0
        if range_bin > MAX_RANGE_M:
            break
        level_lin = float(magnitude[index])
        level_db = 20.0 * math.log10(max(level_lin, 1e-12))
        axis.append(range_bin)
        profile.append(level_db)
        if level_db > max_db:
            max_db = level_db

    if profile:
        profile = [value - max_db for value in profile]
    else:
        profile = [0.0]
        axis = [0.0]

    axis_out, profile_out = _decimate(axis, profile)
    guard = max(int(FS_HZ * CHIRP_S / 4), 3)
    resolution = SPEED_M_S / (2.0 * BANDWIDTH_HZ)
    gain = 10.0 * math.log10(CHIRP_S * BANDWIDTH_HZ)
    sidelobe = _peak_sidelobe_db(magnitude, peak_index, guard)

    return Compress(
        range_m=distance,
        amplitude=level,
        delay_s=delay,
        window=window,
        resolution_m=resolution,
        compression_gain_db=gain,
        peak_range_m=peak_range,
        peak_sidelobe_db=sidelobe,
        range_m_axis=axis_out,
        db=profile_out,
    )