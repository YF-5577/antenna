"""两路略偏波束的和差比幅测角。"""

from __future__ import annotations

import math
from dataclasses import dataclass

from beam.pattern import cut, element_weights
from beam.phase import from_angle

SQUINT_DEG = 3.0


@dataclass(frozen=True)
class Monopulse:
    beam_deg: float
    target_deg: float
    squint_deg: float
    left_gain: float
    right_gain: float
    sum: float
    diff: float
    scan_deg: float
    estimate_deg: float
    beamwidth_deg: float
    error_scan_deg: float
    error_est_deg: float


def _gain(codes: tuple[int, ...], theta_deg: float) -> float:
    weights = element_weights(1.0)
    sine = math.sin(math.radians(theta_deg))
    total = 0j
    for index, code in enumerate(codes):
        phase = code * (2.0 * math.pi / 128.0) - math.pi * index * sine
        total += weights[index] * complex(math.cos(phase), math.sin(phase))
    return abs(total)


def from_monopulse(beam_deg: float, target_deg: float) -> Monopulse:
    beam = float(beam_deg)
    target = float(target_deg)
    if beam < -45.0 or beam > 45.0:
        raise ValueError("波束指向必须在 -45° 到 45°")
    if target < -45.0 or target > 45.0:
        raise ValueError("目标角必须在 -45° 到 45°")

    row = from_angle(beam)
    left = from_angle(beam - SQUINT_DEG)
    right = from_angle(beam + SQUINT_DEG)
    pattern = cut(row.code, row.commanded_deg, element_weights(1.0))

    left_g = _gain(tuple(left.code), target)
    right_g = _gain(tuple(right.code), target)
    total = left_g + right_g
    delta = right_g - left_g
    if total < 1e-12:
        total = 1e-12
    ratio = delta / total
    slope = pattern.beamwidth_deg / 2.0
    estimate = beam + slope * ratio
    scan_read = row.commanded_deg

    return Monopulse(
        beam_deg=row.commanded_deg,
        target_deg=target,
        squint_deg=SQUINT_DEG,
        left_gain=left_g,
        right_gain=right_g,
        sum=total,
        diff=delta,
        scan_deg=scan_read,
        estimate_deg=estimate,
        beamwidth_deg=pattern.beamwidth_deg,
        error_scan_deg=scan_read - target,
        error_est_deg=estimate - target,
    )