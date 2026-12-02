"""相位字节按 7 bit 截断，不四舍五入。"""

from beam.phase import from_angle


def test_broadside_is_sixteen_zeros():
    row = from_angle(0)
    assert list(row.code) == [0] * 16
    assert row.delta_deg == 0
    assert row.commanded_deg == 0


def test_thirty_degrees_is_exact_90_degree_step():
    row = from_angle(30)
    assert list(row.code) == [0, 32, 64, 96] * 4
    assert row.commanded_deg == 30
    assert row.delta_deg == 90
