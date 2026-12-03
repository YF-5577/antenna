"""同一目标的下一次发射。

距离不变，拍频就不变，波形疏密不变。
目标速度 v 让往返路程在两次发射之间变了 2 v × 间隔。
多普勒 f = 2 v / 波长。
下一次的 I、Q 比这一次多转的角度 = 多普勒 × 间隔 × 360°。
正速度是靠近。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from beam.echo import SPEED_M_S, from_range

CARRIER_HZ = 10.5e9
PRI_S = 167e-6
N_CHIRPS = 32
RANGE_M = 150.0
_MIN_SPEED = -40.0
_MAX_SPEED = 40.0


@dataclass(frozen=True)
class Speed:
    speed_m_s: float
    doppler_hz: float
    phase_deg: float
    beat_hz: float
    pri_s: float
    wavelength_m: float
    time_s: tuple[float, ...]
    i0: tuple[float, ...]
    q0: tuple[float, ...]
    i1: tuple[float, ...]
    q1: tuple[float, ...]
    frame_phase_deg: tuple[float, ...]


def from_speed(speed_m_s: float) -> Speed:
    """150 m 处的目标，下一次发射的 (I, Q) 多转一个角度。"""
    speed = float(speed_m_s)
    if speed < _MIN_SPEED or speed > _MAX_SPEED:
        raise ValueError("速度必须在 -40 到 40 m/s")
    echo = from_range(RANGE_M, 1.0)
    wavelength = SPEED_M_S / CARRIER_HZ
    doppler = 2.0 * speed / wavelength
    phase = doppler * PRI_S * 360.0
    cosine = math.cos(math.radians(phase))
    sine = math.sin(math.radians(phase))
    i1 = tuple(eye * cosine - queue * sine for eye, queue in zip(echo.i, echo.q))
    q1 = tuple(eye * sine + queue * cosine for eye, queue in zip(echo.i, echo.q))
    frame = tuple(index * phase for index in range(N_CHIRPS))
    return Speed(
        speed_m_s=speed,
        doppler_hz=doppler,
        phase_deg=phase,
        beat_hz=echo.beat_hz,
        pri_s=PRI_S,
        wavelength_m=wavelength,
        time_s=echo.time_s,
        i0=echo.i,
        q0=echo.q,
        i1=i1,
        q1=q1,
        frame_phase_deg=frame,
    )
