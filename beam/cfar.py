"""恒虚警率（CFAR）教学模型。

一排距离格子，中间一格待检。
旁边去掉保护格后取平均，当作本地噪声。
门限 = k × 旁边平均；待检格超过门限则报目标。
"""

from __future__ import annotations

from dataclasses import dataclass

N_CELLS = 15
CUT_INDEX = 7
GUARD = 1


@dataclass(frozen=True)
class Cfar:
    noise_level: float
    k: float
    target: float
    clutter: float
    power: tuple[float, ...]
    noise_est: float
    threshold: float
    detected: bool
    fixed_threshold: float
    fixed_detected: bool
    cut_index: int


def from_cfar(
    noise_level: float,
    k: float,
    target: float,
    clutter: float = 0.0,
) -> Cfar:
    noise = float(noise_level)
    factor = float(k)
    peak = float(target)
    hot = float(clutter)
    if noise < 0.0 or noise > 5.0:
        raise ValueError("噪声必须在 0 到 5 之间")
    if factor < 1.0 or factor > 10.0:
        raise ValueError("倍数 k 必须在 1 到 10 之间")
    if peak < 0.0 or peak > 10.0:
        raise ValueError("目标强度必须在 0 到 10 之间")
    if hot < 0.0 or hot > 5.0:
        raise ValueError("左侧杂波必须在 0 到 5 之间")
    power = [noise] * N_CELLS
    for index in range(5):
        power[index] = noise + hot
    if peak > noise:
        power[CUT_INDEX] = peak
    ref = []
    for index in range(N_CELLS):
        if abs(index - CUT_INDEX) <= GUARD:
            continue
        ref.append(power[index])
    noise_est = sum(ref) / len(ref)
    threshold = factor * noise_est
    detected = power[CUT_INDEX] > threshold
    fixed_threshold = factor * noise
    fixed_detected = power[CUT_INDEX] > fixed_threshold
    return Cfar(
        noise_level=noise,
        k=factor,
        target=peak,
        clutter=hot,
        power=tuple(power),
        noise_est=noise_est,
        threshold=threshold,
        detected=detected,
        fixed_threshold=fixed_threshold,
        fixed_detected=fixed_detected,
        cut_index=CUT_INDEX,
    )