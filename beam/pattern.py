"""半波长间距的 16 元线阵方向图。

AF(θ) = Σ 权重 × exp(j × 字节 × 2π / 128) × exp(−j × π × n × sin θ)

权重默认全是 1。两端权重从 0 到 1，中间保持 1，两端到中间按直线过渡。

传播项取负号，这样正的相位差指向正角度。
采样从 −90° 到 +90°，步进 0.1°。曲线按峰值归一化，峰值是 0 dB。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from beam.phase import N_ELEMENTS


@dataclass(frozen=True)
class PatternCut:
    angle_deg: tuple[float, ...]
    db: tuple[float, ...]
    peak_deg: float
    commanded_deg: float
    error_deg: float
    beamwidth_deg: float
    beamwidth_left_deg: float
    beamwidth_right_deg: float
    sidelobe_db: float
    sidelobe_deg: float


def element_weights(end: float) -> tuple[float, ...]:
    """两端权重 end，中间是 1，中间按直线过渡。end 为 1 时 16 块一样响。"""
    end = float(end)
    if end < 0.0 or end > 1.0:
        raise ValueError("两端权重必须在 0 到 1 之间")
    span = 1.0 - end
    return tuple(
        end + span * (1.0 - abs(2.0 * n / (N_ELEMENTS - 1) - 1.0))
        for n in range(N_ELEMENTS)
    )


def cut(
    codes: tuple[int, ...] | list[int],
    commanded_deg: float,
    weights: tuple[float, ...] | list[float] | None = None,
    *,
    phase_states: int = 128,
) -> PatternCut:
    if len(codes) != N_ELEMENTS:
        raise ValueError(f"需要 {N_ELEMENTS} 个相位字节")
    if weights is None:
        weights = element_weights(1.0)
    if len(weights) != N_ELEMENTS:
        raise ValueError(f"需要 {N_ELEMENTS} 个权重")

    def element_phase(n: int, code: int, sine: float) -> float:
        return code * (2.0 * math.pi / phase_states) - math.pi * n * sine

    return _cut_from_mags(commanded_deg, weights, element_phase, codes)


def cut_continuous(
    phase_deg: tuple[float, ...] | list[float],
    commanded_deg: float,
    weights: tuple[float, ...] | list[float] | None = None,
) -> PatternCut:
    if len(phase_deg) != N_ELEMENTS:
        raise ValueError(f"需要 {N_ELEMENTS} 个相位角")
    if weights is None:
        weights = element_weights(1.0)
    if len(weights) != N_ELEMENTS:
        raise ValueError(f"需要 {N_ELEMENTS} 个权重")

    def element_phase(n: int, pd: float, sine: float) -> float:
        return math.radians(pd) - math.pi * n * sine

    return _cut_from_mags(commanded_deg, weights, element_phase, phase_deg)


def _cut_from_mags(
    commanded_deg: float,
    weights: tuple[float, ...] | list[float],
    phase_fn,
    per_element,
) -> PatternCut:
    angles: list[float] = []
    mags: list[float] = []
    for step in range(1801):
        theta = -90.0 + step * 0.1
        sine = math.sin(math.radians(theta))
        total = 0j
        for n, item in enumerate(per_element):
            phase = phase_fn(n, item, sine)
            total += weights[n] * complex(math.cos(phase), math.sin(phase))
        angles.append(theta)
        mags.append(abs(total))

    peak = max(mags)
    db = [20.0 * math.log10(max(mag, 1e-12) / peak) for mag in mags]
    peak_index = max(range(len(db)), key=lambda index: db[index])

    null_lo = _first_null(db, peak_index, -1)
    null_hi = _first_null(db, peak_index, 1)
    width_lo = _half_power_edge(db, peak_index, -1)
    width_hi = _half_power_edge(db, peak_index, 1)

    sidelobe_index = None
    for index in range(1, len(db) - 1):
        outside = index < null_lo or index > null_hi
        is_peak = db[index] >= db[index - 1] and db[index] >= db[index + 1]
        if outside and is_peak and (sidelobe_index is None or db[index] > db[sidelobe_index]):
            sidelobe_index = index

    peak_deg = angles[peak_index]
    commanded = float(commanded_deg)
    return PatternCut(
        angle_deg=tuple(angles),
        db=tuple(db),
        peak_deg=peak_deg,
        commanded_deg=commanded,
        error_deg=peak_deg - commanded,
        beamwidth_deg=angles[width_hi] - angles[width_lo],
        beamwidth_left_deg=angles[width_lo],
        beamwidth_right_deg=angles[width_hi],
        sidelobe_db=db[sidelobe_index] if sidelobe_index is not None else float("-inf"),
        sidelobe_deg=angles[sidelobe_index] if sidelobe_index is not None else float("nan"),
    )


def _first_null(db: list[float], peak_index: int, step: int) -> int:
    """从主峰往一侧走到第一个低于 −10 dB 的谷底。"""
    index = peak_index
    while True:
        nxt = index + step
        if nxt <= 0 or nxt >= len(db) - 1:
            return min(max(nxt, 0), len(db) - 1)
        index = nxt
        if db[index] < db[index - step] and db[index] < db[index + step] and db[index] < -10.0:
            return index


def _half_power_edge(db: list[float], peak_index: int, step: int) -> int:
    """从主峰走到第一次低于 −3 dB 的采样点。"""
    index = peak_index
    while 0 < index < len(db) - 1 and db[index] >= -3.0:
        index += step
    return index
