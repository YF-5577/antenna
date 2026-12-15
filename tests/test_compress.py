"""脉压：匹配滤波后的距离像。"""

import math

from fastapi.testclient import TestClient

from app import app
from beam.compress import from_compress
from beam.echo import BANDWIDTH_HZ, CHIRP_S, SPEED_M_S

client = TestClient(app)

_RESOLUTION_M = SPEED_M_S / (2.0 * BANDWIDTH_HZ)


def test_home_links_compress():
    response = client.get("/")
    assert response.status_code == 200
    assert 'href="/compress"' in response.text


def test_peak_near_set_range():
    row = from_compress(150.0, 1.0, window=False)
    assert abs(row.peak_range_m - 150.0) <= _RESOLUTION_M
    row2 = from_compress(400.0, 1.0, window=False)
    assert abs(row2.peak_range_m - 400.0) <= _RESOLUTION_M


def test_resolution_and_gain_match_chirp_params():
    row = from_compress(200.0, 1.0, window=False)
    assert abs(row.resolution_m - _RESOLUTION_M) < 0.1
    expected_gain = 10.0 * math.log10(CHIRP_S * BANDWIDTH_HZ)
    assert abs(row.compression_gain_db - expected_gain) < 0.5


def test_window_lowers_first_sidelobe():
    plain = from_compress(150.0, 1.0, window=False)
    tapered = from_compress(150.0, 1.0, window=True)
    assert tapered.peak_sidelobe_db < plain.peak_sidelobe_db


def test_compress_page_and_api():
    page = client.get("/compress")
    assert page.status_code == 200
    assert "脉压" in page.text
    assert "距离像" in page.text
    response = client.get(
        "/api/compress",
        params={"range_m": 150, "amplitude": 1, "window": 0},
    )
    assert response.status_code == 200
    body = response.json()
    assert abs(body["peak_range_m"] - 150) <= _RESOLUTION_M
    assert len(body["range_m_axis"]) == len(body["db"])
    assert body["resolution_m"] > 7.0 and body["resolution_m"] < 8.0