"""由指向角计算 16 个阵元的相位。

间距是半个波长，相邻相位差 = 180° × sin(指向角)。
第 n 号阵元的理想相位 = n × 相位差。
量化与固件 degreesTo7BitPhase 相同：卷进 [0, 360)，乘 128/360，向零截断。
运算用 32 位浮点，和固件里的 float 一致。
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass

N_ELEMENTS = 16


def f32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", float(value)))[0]


def wrap_degrees(degrees: float) -> float:
    degrees = f32(degrees)
    while degrees < 0:
        degrees = f32(degrees + f32(360.0))
    while degrees >= 360.0:
        degrees = f32(degrees - f32(360.0))
    return degrees


def degrees_to_7bit(degrees: float) -> int:
    return degrees_to_nbit(degrees, 7)


def degrees_to_nbit(degrees: float, bits: int) -> int:
    if bits < 1 or bits > 16:
        raise ValueError("相位位数须在 1 到 16 之间")
    states = 1 << bits
    wrapped = wrap_degrees(degrees)
    scaled = f32(f32(wrapped / f32(360.0)) * f32(float(states)))
    return int(scaled) % states


@dataclass(frozen=True)
class PhaseRow:
    code: tuple[int, ...]
    ideal_deg: tuple[float, ...]
    quant_deg: tuple[float, ...]
    commanded_deg: float
    delta_deg: float


def from_angle(theta_deg: float, *, bits: int = 7) -> PhaseRow:
    """指向角 θ 对应相位差 180° × sin(θ)，再铺到 16 个阵元上。"""
    theta = float(theta_deg)
    if theta < -90.0 or theta > 90.0:
        raise ValueError("指向角必须在 ±90° 以内")
    states = 1 << bits
    delta = f32(180.0 * math.sin(math.radians(theta)))
    code = []
    ideal = []
    quant = []
    for n in range(N_ELEMENTS):
        raw = f32(f32(n) * delta)
        cell = degrees_to_nbit(raw, bits)
        code.append(cell)
        ideal.append(wrap_degrees(raw))
        quant.append(cell * (360.0 / states))
    return PhaseRow(
        code=tuple(code),
        ideal_deg=tuple(ideal),
        quant_deg=tuple(quant),
        commanded_deg=theta,
        delta_deg=float(delta),
    )
