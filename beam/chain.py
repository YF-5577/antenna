"""一个目标：指向 → 距离 → 速度 → 检测。"""

from __future__ import annotations

from dataclasses import dataclass

from beam.cfar import from_cfar
from beam.echo import from_range
from beam.pattern import cut, element_weights
from beam.phase import from_angle
from beam.speed import from_speed


@dataclass(frozen=True)
class Chain:
    theta_deg: float
    peak_deg: float
    error_deg: float
    range_m: float
    delay_us: float
    beat_hz: float
    speed_m_s: float
    phase_deg: float
    doppler_hz: float
    detected: bool
    threshold: float
    cut_power: float


def from_chain(
    theta_deg: float,
    range_m: float,
    speed_m_s: float,
    noise: float,
    k: float,
    target: float,
) -> Chain:
    row = from_angle(theta_deg)
    pattern = cut(row.code, row.commanded_deg, element_weights(1.0))
    echo = from_range(range_m, 1.0)
    motion = from_speed(speed_m_s)
    detect = from_cfar(noise, k, target)
    return Chain(
        theta_deg=row.commanded_deg,
        peak_deg=pattern.peak_deg,
        error_deg=pattern.error_deg,
        range_m=echo.range_m,
        delay_us=echo.delay_s * 1e6,
        beat_hz=echo.beat_hz,
        speed_m_s=motion.speed_m_s,
        phase_deg=motion.phase_deg,
        doppler_hz=motion.doppler_hz,
        detected=detect.detected,
        threshold=detect.threshold,
        cut_power=detect.power[detect.cut_index],
    )