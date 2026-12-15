"""串联：全流程五步。"""

from fastapi.testclient import TestClient

from app import app
client = TestClient(app)


def test_home_links_chain():
    response = client.get("/")
    assert response.status_code == 200
    assert 'href="/chain"' in response.text


def test_chain_page_and_api():
    page = client.get("/chain")
    assert page.status_code == 200
    assert "串联" in page.text
    assert "脉压" in page.text
    assert "RD" in page.text or "距离–多普勒" in page.text
    response = client.get(
        "/api/chain",
        params={
            "theta": 30,
            "range_m": 150,
            "speed_m_s": 10,
            "noise": 0.08,
            "k": 3,
            "target_deg": 32,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert abs(body["peak_deg"] - 30) <= 0.1
    assert abs(body["beat_hz"] - (20e6 / 30e-6) * 1e-6) < 1
    assert abs(body["peak_range_compress_m"] - 150) < 8
    assert body["rd_detected"] is True
    assert abs(body["rd_peak_velocity_m_s"] - 10) < 3
    assert body["target_deg"] == 32