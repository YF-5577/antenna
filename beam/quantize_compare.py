"""同一指向角下：连续相位、7 bit、4 bit 三条方向图对比。"""

from __future__ import annotations

from dataclasses import dataclass

from beam.pattern import PatternCut, cut, cut_continuous, element_weights
from beam.phase import from_angle


@dataclass(frozen=True)
class QuantizeCompare:
    continuous: PatternCut
    bit7: PatternCut
    bit4: PatternCut


def from_quantize_compare(theta_deg: float, end: float = 1.0) -> QuantizeCompare:
    row7 = from_angle(theta_deg, bits=7)
    row4 = from_angle(theta_deg, bits=4)
    weights = element_weights(end)
    return QuantizeCompare(
        continuous=cut_continuous(row7.ideal_deg, row7.commanded_deg, weights),
        bit7=cut(row7.code, row7.commanded_deg, weights, phase_states=128),
        bit4=cut(row4.code, row4.commanded_deg, weights, phase_states=16),
    )


def pattern_payload(cut: PatternCut) -> dict:
    return {
        "peak_deg": cut.peak_deg,
        "error_deg": cut.error_deg,
        "sidelobe_db": cut.sidelobe_db,
        "sidelobe_deg": cut.sidelobe_deg,
        "beamwidth_deg": cut.beamwidth_deg,
        "db": [round(value, 2) for value in cut.db],
    }