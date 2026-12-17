"""CFAR 检测页。"""

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_home_links_cfar():
    response = client.get("/")
    assert response.status_code == 200
    assert 'href="/cfar"' in response.text


def test_cfar_page_and_detects_a_strong_target():
    page = client.get("/cfar")
    assert page.status_code == 200
    assert "检测" in page.text
    assert "门限" in page.text
    assert "固定门限" in page.text
    response = client.get("/api/cfar", params={"noise": 0.5, "k": 3, "target": 3})
    assert response.status_code == 200
    body = response.json()
    assert body["detected"] is True
    assert abs(body["noise_est"] - 0.5) < 0.01
    assert abs(body["threshold"] - 1.5) < 0.01
    assert body["power"][7] == 3
    weak = client.get("/api/cfar", params={"noise": 1.2, "k": 3, "target": 2})
    assert weak.status_code == 200
    assert weak.json()["detected"] is False
    assert "fixed_threshold" in body


def test_clutter_splits_cfar_and_fixed_verdict():
    response = client.get(
        "/api/cfar",
        params={"noise": 0.5, "k": 3, "target": 2.8, "clutter": 2.0},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["fixed_detected"] is True
    assert body["detected"] is False
    assert body["threshold"] > body["fixed_threshold"]