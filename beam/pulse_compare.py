"""短脉冲、长未调制脉冲、LFM 脉压 三种距离像对比。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from beam.compress import FS_HZ, LISTEN_S, _correlate_fft, _decimate, _peak_sidelobe_db, _templates
from beam.echo import BANDWIDTH_HZ, CHIRP_S, SPEED_M_S

SHORT_PULSE_S = 0.5e-6


@dataclass(frozen=True)
class PulseMode:
    label: str
    peak_range_m: float
    resolution_m: float
    relative_peak_db: float
    peak_sidelobe_db: float
    range_m_axis: tuple[float, ...]
    db: tuple[float, ...]


@dataclass(frozen=True)
class PulseCompare:
    range_m: float
    amplitude: float
    short: PulseMode
    long_plain: PulseMode
    lfm: PulseMode


def _profile_from_transmit(
    distance: float,
    level: float,
    transmit: np.ndarray,
    resolution_m: float,
) -> tuple[PulseMode, float]:
    wave = np.asarray(transmit, dtype=np.complex128)
    matched = np.conj(wave[::-1])
    listen_count = max(int(round(LISTEN_S * FS_HZ)), len(transmit) + 8)
    delay = 2.0 * distance / SPEED_M_S
    delay_samples = int(round(delay * FS_HZ))

    received = np.zeros(listen_count, dtype=np.complex128)
    end = min(delay_samples + len(transmit), listen_count)
    if delay_samples < end:
        length = end - delay_samples
        received[delay_samples:end] = level * wave[:length]

    magnitude = _correlate_fft(received, matched)
    peak_index = int(np.argmax(magnitude))
    peak_delay = (peak_index - (len(matched) - 1)) / FS_HZ
    peak_range = peak_delay * SPEED_M_S / 2.0
    peak_lin = float(magnitude[peak_index])

    chirp_count = len(wave)
    axis: list[float] = []
    profile: list[float] = []
    max_lin = 1e-12
    for index in range(chirp_count, len(magnitude) - chirp_count):
        delay_s = (index - (len(matched) - 1)) / FS_HZ
        if delay_s < 0.0:
            continue
        range_bin = delay_s * SPEED_M_S / 2.0
        if range_bin > 2000.0:
            break
        level_lin = float(magnitude[index])
        max_lin = max(max_lin, level_lin)
        axis.append(range_bin)
        profile.append(level_lin)

    if not profile:
        axis = [0.0]
        profile = [0.0]
        max_lin = 1.0

    rel_peak_db = 20.0 * math.log10(max(peak_lin, 1e-12) / max_lin) if max_lin > 0 else 0.0
    profile_db = [20.0 * math.log10(max(v / max_lin, 1e-12)) for v in profile]
    axis_out, profile_out = _decimate(axis, profile_db)
    guard = max(chirp_count // 4, 3)
    sidelobe = _peak_sidelobe_db(magnitude, peak_index, guard)

    mode = PulseMode(
        label="",
        peak_range_m=peak_range,
        resolution_m=resolution_m,
        relative_peak_db=rel_peak_db,
        peak_sidelobe_db=sidelobe,
        range_m_axis=axis_out,
        db=tuple(round(v, 2) for v in profile_out),
    )
    return mode, peak_lin


def from_pulse_compare(range_m: float, amplitude: float = 1.0, *, window: bool = False) -> PulseCompare:
    distance = float(range_m)
    level = float(amplitude)
    if distance < 20.0 or distance > 2000.0:
        raise ValueError("距离必须在 20 到 2000 m")
    if level < 0.2 or level > 1.0:
        raise ValueError("幅度必须在 0.2 到 1")

    short_count = max(int(round(SHORT_PULSE_S * FS_HZ)), 4)
    short_tx = np.ones(short_count, dtype=np.float64)
    short_res = SPEED_M_S * SHORT_PULSE_S / 2.0

    long_count = max(int(round(CHIRP_S * FS_HZ)), 8)
    long_tx = np.ones(long_count, dtype=np.float64)
    long_res = SPEED_M_S * CHIRP_S / 2.0

    lfm_tx, _, _ = _templates(window)
    lfm_res = SPEED_M_S / (2.0 * BANDWIDTH_HZ)

    short_raw, short_peak = _profile_from_transmit(distance, level, short_tx, short_res)
    long_raw, long_peak = _profile_from_transmit(distance, level, long_tx, long_res)
    lfm_raw, lfm_peak = _profile_from_transmit(distance, level, lfm_tx, lfm_res)

    def rel_to_lfm(peak: float) -> float:
        return 20.0 * math.log10(max(peak, 1e-12) / max(lfm_peak, 1e-12))

    short = PulseMode(
        "short",
        short_raw.peak_range_m,
        short_raw.resolution_m,
        rel_to_lfm(short_peak),
        short_raw.peak_sidelobe_db,
        short_raw.range_m_axis,
        short_raw.db,
    )
    long_plain = PulseMode(
        "long_plain",
        long_raw.peak_range_m,
        long_raw.resolution_m,
        rel_to_lfm(long_peak),
        long_raw.peak_sidelobe_db,
        long_raw.range_m_axis,
        long_raw.db,
    )
    lfm = PulseMode(
        "lfm",
        lfm_raw.peak_range_m,
        lfm_raw.resolution_m,
        0.0,
        lfm_raw.peak_sidelobe_db,
        lfm_raw.range_m_axis,
        lfm_raw.db,
    )
    return PulseCompare(
        range_m=distance,
        amplitude=level,
        short=short,
        long_plain=long_plain,
        lfm=lfm,
    )


def mode_payload(mode: PulseMode) -> dict:
    return {
        "peak_range_m": round(mode.peak_range_m, 2),
        "resolution_m": round(mode.resolution_m, 2),
        "relative_peak_db": round(mode.relative_peak_db, 2),
        "peak_sidelobe_db": round(mode.peak_sidelobe_db, 2),
        "range_m_axis": list(mode.range_m_axis),
        "db": list(mode.db),
    }