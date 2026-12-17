"""短脉冲、长未调制、LFM 距离像对比。"""

from fastapi.testclient import TestClient

from app import app
from beam.echo import BANDWIDTH_HZ, CHIRP_S, SPEED_M_S
from beam.pulse_compare import SHORT_PULSE_S, from_pulse_compare

client = TestClient(app)


def test_lfm_sharper_than_long_plain():
    row = from_pulse_compare(150.0, 1.0)
    assert row.lfm.resolution_m < row.long_plain.resolution_m
    assert row.short.resolution_m > row.lfm.resolution_m
    assert row.long_plain.resolution_m == SPEED_M_S * CHIRP_S / 2.0
    assert row.short.resolution_m == SPEED_M_S * SHORT_PULSE_S / 2.0
    assert abs(row.lfm.resolution_m - SPEED_M_S / (2.0 * BANDWIDTH_HZ)) < 0.1


def test_short_weaker_than_lfm_peak():
    row = from_pulse_compare(200.0, 1.0)
    assert row.short.relative_peak_db < -20.0
    assert row.lfm.relative_peak_db == 0.0
    assert abs(row.lfm.peak_range_m - 200.0) < 15.0


def test_pulse_page_and_api():
    page = client.get("/pulse")
    assert page.status_code == 200
    assert "短脉冲" in page.text
    response = client.get("/api/pulse", params={"range_m": 150, "amplitude": 1})
    assert response.status_code == 200
    body = response.json()
    assert len(body["lfm"]["db"]) > 10
    assert body["lfm"]["relative_peak_db"] == 0.0