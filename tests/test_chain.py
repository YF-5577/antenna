"""串联：一路走完四步。"""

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
    assert "波束" in page.text
    response = client.get(
        "/api/chain",
        params={
            "theta": 30,
            "range_m": 150,
            "speed_m_s": 0,
            "noise": 0.5,
            "k": 3,
            "target": 3,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert abs(body["peak_deg"] - 30) <= 0.1
    assert abs(body["beat_hz"] - (20e6 / 30e-6) * 1e-6) < 1
    assert body["phase_deg"] == 0
    assert body["detected"] is True