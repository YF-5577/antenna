"""一个目标：指向 → 距离 → 速度 → RD 检测 → 测角。"""

from __future__ import annotations

from dataclasses import dataclass

from beam.angle import from_monopulse
from beam.compress import from_compress
from beam.echo import from_range
from beam.pattern import cut, element_weights
from beam.phase import from_angle
from beam.rd import from_rd
from beam.speed import from_speed


@dataclass(frozen=True)
class Chain:
    theta_deg: float
    target_deg: float
    peak_deg: float
    error_deg: float
    range_m: float
    delay_us: float
    beat_hz: float
    peak_range_compress_m: float
    resolution_m: float
    speed_m_s: float
    phase_deg: float
    doppler_hz: float
    rd_peak_range_m: float
    rd_peak_velocity_m_s: float
    noise_level: float
    k: float
    rd_threshold: float
    cut_power: float
    rd_detected: bool
    angle_scan_deg: float
    angle_estimate_deg: float
    angle_error_est_deg: float


def from_chain(
    theta_deg: float,
    range_m: float,
    speed_m_s: float,
    noise: float,
    k: float,
    target_deg: float | None = None,
) -> Chain:
    angle_true = float(theta_deg if target_deg is None else target_deg)
    row = from_angle(theta_deg)
    pattern = cut(row.code, row.commanded_deg, element_weights(1.0))
    echo = from_range(range_m, 1.0)
    pulse = from_compress(range_m, 1.0, window=False)
    motion = from_speed(speed_m_s)
    rd = from_rd(range_m, speed_m_s, 1.0, noise=noise, k=k)
    mono = from_monopulse(row.commanded_deg, angle_true)
    return Chain(
        theta_deg=row.commanded_deg,
        target_deg=angle_true,
        peak_deg=pattern.peak_deg,
        error_deg=pattern.error_deg,
        range_m=echo.range_m,
        delay_us=echo.delay_s * 1e6,
        beat_hz=echo.beat_hz,
        peak_range_compress_m=pulse.peak_range_m,
        resolution_m=pulse.resolution_m,
        speed_m_s=motion.speed_m_s,
        phase_deg=motion.phase_deg,
        doppler_hz=motion.doppler_hz,
        rd_peak_range_m=rd.peak_range_m,
        rd_peak_velocity_m_s=rd.peak_velocity_m_s,
        noise_level=rd.noise_level,
        k=rd.k,
        rd_threshold=rd.threshold,
        cut_power=rd.cut_power,
        rd_detected=rd.detected,
        angle_scan_deg=mono.scan_deg,
        angle_estimate_deg=mono.estimate_deg,
        angle_error_est_deg=mono.error_est_deg,
    )