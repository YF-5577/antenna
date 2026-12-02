"""波束合成之后的一路回波。

发射一条带宽 20 MHz、时长 30 µs 的扫频。
目标距离 R 对应晚到 τ = 2R / c。
混频后的拍频 f = (带宽 / 时长) × τ。
每个时刻：I = 幅度 × cos(2π f t)，Q = 幅度 × sin(2π f t)。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

BANDWIDTH_HZ = 20e6
CHIRP_S = 30e-6
SPEED_M_S = 3e8
_SAMPLES = 240


@dataclass(frozen=True)
class Echo:
    range_m: float
    amplitude: float
    delay_s: float
    beat_hz: float
    time_s: tuple[float, ...]
    i: tuple[float, ...]
    q: tuple[float, ...]


def from_range(range_m: float, amplitude: float = 1.0) -> Echo:
    """由目标距离和回波幅度生成一段 (I, Q)。"""
    distance = float(range_m)
    level = float(amplitude)
    if distance < 0.0 or distance > 3000.0:
        raise ValueError("距离必须在 0 到 3000 m")
    if level < 0.0 or level > 1.0:
        raise ValueError("幅度必须在 0 到 1")
    delay = 2.0 * distance / SPEED_M_S
    beat = (BANDWIDTH_HZ / CHIRP_S) * delay
    if beat <= 0.0:
        duration = 10e-6
    else:
        duration = min(CHIRP_S, max(4.0 / beat, 1e-6))
    times = []
    eye = []
    queue = []
    for index in range(_SAMPLES):
        time = duration * index / (_SAMPLES - 1)
        angle = 2.0 * math.pi * beat * time
        times.append(time)
        eye.append(level * math.cos(angle))
        queue.append(level * math.sin(angle))
    return Echo(
        range_m=distance,
        amplitude=level,
        delay_s=delay,
        beat_hz=beat,
        time_s=tuple(times),
        i=tuple(eye),
        q=tuple(queue),
    )
