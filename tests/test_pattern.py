"""量化后的 16 个相位字节对应的方向图。"""

from beam.pattern import cut, element_weights
from beam.phase import from_angle


def test_broadside_beam():
    pattern = cut(from_angle(0).code, commanded_deg=0)
    assert pattern.peak_deg == approx_abs(0, 0.1)
    assert pattern.beamwidth_deg == approx_abs(6.4, 0.2)
    assert pattern.sidelobe_db == approx_abs(-13.2, 0.3)


def test_taper_lowers_sidelobes_and_widens_the_beam():
    pattern = cut(from_angle(0).code, commanded_deg=0, weights=element_weights(0.3))
    assert element_weights(1.0) == (1.0,) * 16
    assert pattern.peak_deg == approx_abs(0, 0.1)
    assert pattern.beamwidth_deg == approx_abs(7.8, 0.2)
    assert pattern.sidelobe_db == approx_abs(-22.8, 0.4)


def test_thirty_degree_beam_broadens():
    pattern = cut(from_angle(30).code, commanded_deg=30)
    assert pattern.peak_deg == approx_abs(30, 0.1)
    assert 7.3 <= pattern.beamwidth_deg <= 7.5


def approx_abs(expected: float, tolerance: float) -> float:
    return _Approx(expected, tolerance)


class _Approx:
    def __init__(self, expected: float, tolerance: float) -> None:
        self.expected = expected
        self.tolerance = tolerance

    def __eq__(self, other: object) -> bool:
        return isinstance(other, (int, float)) and abs(float(other) - self.expected) <= self.tolerance

    def __repr__(self) -> str:
        return f"{self.expected} ± {self.tolerance}"
