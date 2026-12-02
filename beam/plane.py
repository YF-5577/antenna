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


_STEP_DEG = 2.0


def plane_weights(end: float) -> tuple[tuple[float, ...], ...]:
    """列、排各自按一条线的两端权重计算，格子上的权重是两者相乘。"""
    end = float(end)
    if end < 0.0 or end > 1.0:
        raise ValueError("两端权重必须在 0 到 1 之间")
    axis = tuple(
        end + (1.0 - end) * (1.0 - abs(2.0 * index / (N_COL - 1) - 1.0))
        for index in range(N_COL)
    )
    return tuple(tuple(axis[row] * axis[col] for col in range(N_COL)) for row in range(N_ROW))


@dataclass(frozen=True)
class PlanePattern:
    az_deg: tuple[float, ...]
    el_deg: tuple[float, ...]
    db: tuple[tuple[float, ...], ...]
    peak_az_deg: float
    peak_el_deg: float
    beamwidth_az_deg: float
    beamwidth_el_deg: float
    sidelobe_db: float
    sidelobe_az_deg: float
    sidelobe_el_deg: float


def cut_plane(
    codes: tuple[tuple[int, ...], ...] | list[list[int]],
    weights: tuple[tuple[float, ...], ...] | list[list[float]],
) -> PlanePattern:
    """在左右角、上下角上扫描 4×4 面阵的方向图。步进 2°。"""
    count = int(round(180.0 / _STEP_DEG)) + 1
    az_axis = tuple(-90.0 + index * _STEP_DEG for index in range(count))
    el_axis = az_axis
    excitations = []
    for row in range(N_ROW):
        for col in range(N_COL):
            turned = codes[row][col] * (2.0 * math.pi / 128.0)
            excitations.append((
                row,
                col,
                weights[row][col] * complex(math.cos(turned), math.sin(turned)),
            ))
    column_steps = [
        [_cis(-math.pi * col * math.sin(math.radians(az))) for col in range(N_COL)]
        for az in az_axis
    ]
    row_steps = [
        [_cis(-math.pi * row * math.sin(math.radians(el))) for row in range(N_ROW)]
        for el in el_axis
    ]
    grouped = []
    for az_index in range(count):
        summed = [0j] * N_ROW
        for row, col, amplitude in excitations:
            summed[row] += amplitude * column_steps[az_index][col]
        grouped.append(summed)

    db_rows: list[list[float]] = []
    peak_mag = 0.0
    peak_at = (0, 0)
    mags: list[list[float]] = []
    for el_index, rows in enumerate(row_steps):
        mag_row: list[float] = []
        for summed in grouped:
            total = summed[0] * rows[0] + summed[1] * rows[1] + summed[2] * rows[2] + summed[3] * rows[3]
            mag = abs(total)
            mag_row.append(mag)
            if mag > peak_mag:
                peak_mag = mag
                peak_at = (el_index, len(mag_row) - 1)
        mags.append(mag_row)
    for row in mags:
        db_rows.append([20.0 * math.log10(max(mag, 1e-12) / peak_mag) for mag in row])

    peak_el_index, peak_az_index = peak_at
    az_line = db_rows[peak_el_index]
    el_line = [row[peak_az_index] for row in db_rows]
    az_lo = _half_power_edge(az_line, peak_az_index, -1)
    az_hi = _half_power_edge(az_line, peak_az_index, 1)
    el_lo = _half_power_edge(el_line, peak_el_index, -1)
    el_hi = _half_power_edge(el_line, peak_el_index, 1)
    null_az_lo = _first_null(az_line, peak_az_index, -1)
    null_az_hi = _first_null(az_line, peak_az_index, 1)
    null_el_lo = _first_null(el_line, peak_el_index, -1)
    null_el_hi = _first_null(el_line, peak_el_index, 1)
    side = None
    for el_index in range(1, len(db_rows) - 1):
        for az_index in range(1, len(db_rows) - 1):
            if null_az_lo <= az_index <= null_az_hi and null_el_lo <= el_index <= null_el_hi:
                continue
            value = db_rows[el_index][az_index]
            neighbors = (
                db_rows[el_index - 1][az_index],
                db_rows[el_index + 1][az_index],
                db_rows[el_index][az_index - 1],
                db_rows[el_index][az_index + 1],
            )
            if value >= max(neighbors) and (side is None or value > side[0]):
                side = (value, az_index, el_index)
    return PlanePattern(
        az_deg=az_axis,
        el_deg=el_axis,
        db=tuple(tuple(row) for row in db_rows),
        peak_az_deg=az_axis[peak_az_index],
        peak_el_deg=el_axis[peak_el_index],
        beamwidth_az_deg=az_axis[az_hi] - az_axis[az_lo],
        beamwidth_el_deg=el_axis[el_hi] - el_axis[el_lo],
        sidelobe_db=side[0] if side else float("-inf"),
        sidelobe_az_deg=az_axis[side[1]] if side else float("nan"),
        sidelobe_el_deg=el_axis[side[2]] if side else float("nan"),
    )


def _cis(angle: float) -> complex:
    return complex(math.cos(angle), math.sin(angle))


def _first_null(db: list[float], peak_index: int, step: int) -> int:
    index = peak_index
    while True:
        nxt = index + step
        if nxt <= 0 or nxt >= len(db) - 1:
            return min(max(nxt, 0), len(db) - 1)
        index = nxt
        if db[index] < db[index - step] and db[index] < db[index + step] and db[index] < -10.0:
            return index


def _half_power_edge(db: list[float], peak_index: int, step: int) -> int:
    index = peak_index
    while 0 < index < len(db) - 1 and db[index] >= -3.0:
        index += step
    return index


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
