"""距离–多普勒图。"""

from fastapi.testclient import TestClient

from app import app
from beam.echo import BANDWIDTH_HZ, SPEED_M_S
from beam.rd import N_CHIRPS, alias_velocity_m_s, from_rd
from beam.speed import CARRIER_HZ, PRI_S

client = TestClient(app)

_RESOLUTION_M = SPEED_M_S / (2.0 * BANDWIDTH_HZ)
_WAVELENGTH = SPEED_M_S / CARRIER_HZ
_V_RES = _WAVELENGTH / (2.0 * N_CHIRPS * PRI_S)


def test_home_links_rd():
    response = client.get("/")
    assert response.status_code == 200
    assert 'href="/rd"' in response.text


def test_peak_near_range_and_velocity():
    row = from_rd(150.0, 20.0, 1.0)
    assert abs(row.peak_range_m - 150.0) <= _RESOLUTION_M * 1.5
    assert abs(row.peak_velocity_m_s - 20.0) <= _V_RES * 2.5
    row2 = from_rd(280.0, -15.0, 1.0)
    assert abs(row2.peak_range_m - 280.0) <= _RESOLUTION_M * 1.5
    assert abs(row2.peak_velocity_m_s + 15.0) <= _V_RES * 2.5


def test_grid_shape_and_db_normalized():
    row = from_rd(200.0, 0.0, 1.0)
    assert len(row.range_m_axis) == row.n_range
    assert len(row.velocity_m_s) == row.n_doppler
    assert len(row.db) == row.n_range
    assert len(row.db[0]) == row.n_doppler
    assert max(max(line) for line in row.db) <= 0.01


def test_two_targets_on_rd():
    one = from_rd(150.0, 5.0, 0.4, noise=0.05, k=3.0)
    two = from_rd(
        150.0,
        5.0,
        0.4,
        noise=0.05,
        k=3.0,
        range2_m=320.0,
        speed2_m_s=-10.0,
        amplitude2=1.0,
    )
    assert two.range2_m == 320.0
    assert two.amplitude2 == 1.0
    assert abs(two.peak_range_m - 320.0) < _RESOLUTION_M * 2 or abs(two.peak_range_m - 150.0) < _RESOLUTION_M * 2


def test_rd_page_and_api():
    page = client.get("/rd")
    assert page.status_code == 200
    assert "距离" in page.text and "多普勒" in page.text
    assert "CFAR" in page.text or "门限" in page.text
    assert "折叠" in page.text
    response = client.get("/api/rd", params={"range_m": 150, "speed_m_s": 10})
    assert response.status_code == 200
    body = response.json()
    assert body["n_range"] == len(body["range_m_axis"])
    assert body["n_doppler"] == len(body["velocity_m_s"])
    assert abs(body["peak_range_m"] - 150) <= _RESOLUTION_M * 1.5
    assert abs(body["peak_velocity_m_s"] - 10) <= _V_RES * 2.5
    assert body["detected"] is True


def test_velocity_folds_beyond_unambiguous_range():
    row = from_rd(150.0, 60.0, 1.0)
    vu = row.unambiguous_velocity_m_s
    assert row.velocity_folded is True
    assert abs(row.apparent_velocity_m_s - alias_velocity_m_s(60.0, vu)) < 0.1
    assert abs(row.peak_velocity_m_s - row.apparent_velocity_m_s) <= _V_RES * 2.5
    assert abs(row.peak_velocity_m_s + 26.7) < 1.5


def test_rd_cfar_k_can_suppress_detection():
    ok = from_rd(150.0, 10.0, 1.0, noise=0.08, k=3.0)
    assert ok.detected is True
    strict = from_rd(150.0, 10.0, 1.0, noise=0.4, k=10.0)
    assert strict.detected is False