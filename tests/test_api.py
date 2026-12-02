"""本地页面的接口。不打开浏览器。"""

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_home_links_to_both_lessons():
    response = client.get("/")
    assert response.status_code == 200
    assert 'href="/line"' in response.text
    assert 'href="/plane"' in response.text


def test_page_is_served():
    response = client.get("/line")
    assert response.status_code == 200
    assert "指向角" in response.text
    assert "两端权重" in response.text
    assert "固件波位" not in response.text
    assert "权重 × cos(量化角)" in response.text
    assert "权重 × sin(量化角)" in response.text


def test_thirty_degrees_returns_bytes_and_peak():
    response = client.get("/api/beam", params={"theta": 30})
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == [0, 32, 64, 96] * 4
    assert abs(body["peak_deg"] - 30) <= 0.1


def test_end_weight_changes_the_pattern_and_reports_amplitudes():
    response = client.get("/api/beam", params={"theta": 0, "end": 0.3})
    assert response.status_code == 200
    body = response.json()
    assert body["end"] == 0.3
    assert body["amplitude"][0] == 0.3
    assert body["amplitude"][7] == 0.95
    assert abs(body["beamwidth_deg"] - 7.8) <= 0.2
    assert abs(body["sidelobe_db"] + 22.8) <= 0.4


def test_plane_page_and_thirty_degree_corner():
    page = client.get("/plane")
    assert page.status_code == 200
    assert "左右角" in page.text
    assert "上下角" in page.text
    response = client.get("/api/plane", params={"az": 30, "el": 30})
    assert response.status_code == 200
    body = response.json()
    assert body["quant_deg"][0] == [0.0, 90.0, 180.0, 270.0]
    assert body["quant_deg"][1][0] == 90.0
    assert body["quant_deg"][1][1] == 180.0


def test_angle_past_endfire_is_rejected():
    response = client.get("/api/beam", params={"theta": 91})
    assert response.status_code == 400
