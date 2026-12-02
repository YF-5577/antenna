"""4×4 面阵的相位。

左右、上下间距都按半个波长。
左右相位差 = 180° × sin(左右角)，上下相位差 = 180° × sin(上下角)。
第 (列, 排) 块的理想相位 = 列号 × 左右相位差 + 排号 × 上下相位差。
量化与一条线相同：7 bit，向零截断。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from beam.phase import degrees_to_7bit, f32, wrap_degrees

N_COL = 4
N_ROW = 4


@dataclass(frozen=True)
class PlanePhases:
    az_deg: float
    el_deg: float
    delta_az_deg: float
    delta_el_deg: float
    ideal_deg: tuple[tuple[float, ...], ...]
    code: tuple[tuple[int, ...], ...]
    quant_deg: tuple[tuple[float, ...], ...]


def from_plane(az_deg: float, el_deg: float) -> PlanePhases:
    """两个指向角铺到 4 列 × 4 排。"""
    az = float(az_deg)
    el = float(el_deg)
    if az < -90.0 or az > 90.0 or el < -90.0 or el > 90.0:
        raise ValueError("指向角必须在 ±90° 以内")
    delta_az = f32(180.0 * math.sin(math.radians(az)))
    delta_el = f32(180.0 * math.sin(math.radians(el)))
    ideal: list[tuple[float, ...]] = []
    code: list[tuple[int, ...]] = []
    quant: list[tuple[float, ...]] = []
    for row in range(N_ROW):
        ideal_row = []
        code_row = []
        quant_row = []
        for col in range(N_COL):
            raw = f32(f32(f32(col) * delta_az) + f32(f32(row) * delta_el))
            bits = degrees_to_7bit(raw)
            ideal_row.append(wrap_degrees(raw))
            code_row.append(bits)
            quant_row.append(bits * (360.0 / 128.0))
        ideal.append(tuple(ideal_row))
        code.append(tuple(code_row))
        quant.append(tuple(quant_row))
    return PlanePhases(
        az_deg=az,
        el_deg=el,
        delta_az_deg=float(delta_az),
        delta_el_deg=float(delta_el),
        ideal_deg=tuple(ideal),
        code=tuple(code),
        quant_deg=tuple(quant),
    )
