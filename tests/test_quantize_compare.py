"""连续相位 vs 7 bit vs 4 bit 方向图副瓣对比。"""

from beam.quantize_compare import from_quantize_compare
from tests.test_pattern import approx_abs


def test_coarser_quantization_raises_sidelobes_at_forty_degrees():
    triple = from_quantize_compare(40.0, end=1.0)
    cont = triple.continuous.sidelobe_db
    b7 = triple.bit7.sidelobe_db
    b4 = triple.bit4.sidelobe_db
    assert b4 > b7 > cont
    assert b4 - cont >= 1.0
    assert b4 == approx_abs(-11.9, 0.3)
    assert cont == approx_abs(-13.1, 0.2)