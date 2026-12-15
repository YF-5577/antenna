"""和差测角：两路略偏波束比幅。"""

from fastapi.testclient import TestClient

from app import app
from beam.angle import from_monopulse

client = TestClient(app)


def test_home_links_angle():
    response = client.get("/")
    assert response.status_code == 200
    assert 'href="/angle"' in response.text


def test_monopulse_beats_scan_inside_beamwidth():
    row = from_monopulse(0.0, 4.0)
    assert abs(row.scan_deg - 4.0) > 1.0
    assert abs(row.estimate_deg - 4.0) < row.beamwidth_deg / 6.0


def test_on_boresight_diff_near_zero():
    row = from_monopulse(10.0, 10.0)
    assert abs(row.estimate_deg - 10.0) < 0.5
    assert abs(row.diff) < row.sum * 0.05


def test_angle_page_and_api():
    page = client.get("/angle")
    assert page.status_code == 200
    assert "和差" in page.text or "测角" in page.text
    response = client.get("/api/angle", params={"beam_deg": 0, "target_deg": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["sum"] > 0
    assert abs(body["estimate_deg"] - 3) < body["beamwidth_deg"] / 5.0