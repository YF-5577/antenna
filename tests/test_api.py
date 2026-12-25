"""本地页面的接口。不打开浏览器。"""

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_home_links_to_both_lessons():
    response = client.get("/")
    assert response.status_code == 200
    assert 'href="/line"' in response.text
    assert 'href="/plane"' in response.text
    assert 'href="/echo"' in response.text
    assert 'href="/pulse"' in response.text
    assert 'href="/speed"' in response.text
    assert 'href="/sim"' in response.text


def test_page_is_served():
    response = client.get("/line")
    assert response.status_code == 200
    assert "指向角" in response.text
    assert "两端权重" in response.text
    assert "固件波位" not in response.text
    assert "权重 × cos(量化角)" in response.text
    assert "权重 × sin(量化角)" in response.text
    assert "量化对比" in response.text


def test_thirty_degrees_returns_bytes_and_peak():
    response = client.get("/api/beam", params={"theta": 30})
    assert response.status_code == 200
    body = response.json()
    assert body["code"] == [0, 32, 64, 96] * 4
    assert abs(body["peak_deg"] - 30) <= 0.1
    assert "quantize" in body
    assert len(body["quantize"]["bit4"]["db"]) == 1801


def test_beam_compare_can_be_turned_off():
    response = client.get("/api/beam", params={"theta": 0, "compare": 0})
    assert response.status_code == 200
    assert "quantize" not in response.json()


def test_end_weight_changes_the_pattern_and_reports_amplitudes():
    response = client.get("/api/beam", params={"theta": 0, "end": 0.3})
    assert response.status_code == 200
    body = response.json()
    assert body["end"] == 0.3
    assert body["amplitude"][0] == 0.3
    assert body["amplitude"][7] == 0.95
    assert abs(body["beamwidth_deg"] - 7.8) <= 0.2
    assert abs(body["sidelobe_db"] + 22.8) <= 0.4


def test_plane_broadside_has_a_pattern():
    response = client.get("/api/plane", params={"az": 0, "el": 0, "end": 1})
    assert response.status_code == 200
    body = response.json()
    assert body["peak_az_deg"] == 0
    assert body["peak_el_deg"] == 0
    assert abs(body["beamwidth_az_deg"] - 28) <= 1
    assert abs(body["beamwidth_el_deg"] - 28) <= 1
    assert abs(body["sidelobe_db"] + 11.3) <= 0.3
    assert body["amplitude"][0][0] == 1
    assert len(body["db"]) == 91


def test_plane_page_and_thirty_degree_corner():
    page = client.get("/plane")
    assert page.status_code == 200
    assert "左右角" in page.text
    assert "上下角" in page.text
    assert "两端权重" in page.text
    assert "左右主瓣" in page.text
    response = client.get("/api/plane", params={"az": 30, "el": 30})
    assert response.status_code == 200
    body = response.json()
    assert body["quant_deg"][0] == [0.0, 90.0, 180.0, 270.0]
    assert body["quant_deg"][1][0] == 90.0
    assert body["quant_deg"][1][1] == 180.0


def test_echo_page_reads_range_from_the_beat():
    page = client.get("/echo")
    assert page.status_code == 200
    assert "回波" in page.text
    response = client.get("/api/echo", params={"range_m": 150, "amplitude": 1})
    assert response.status_code == 200
    body = response.json()
    assert abs(body["delay_s"] - 1e-6) < 1e-12
    assert abs(body["beat_hz"] - (20e6 / 30e-6) * 1e-6) < 1
    assert abs(body["i"][0] - 1) < 1e-9
    assert abs(body["q"][0]) < 1e-9


def test_speed_page_shifts_the_next_chirp():
    import math

    page = client.get("/speed")
    assert page.status_code == 200
    assert "速度" in page.text
    assert "第 1 次发射" in page.text
    assert "第 2 次发射" in page.text
    assert 'id="phasor"' in page.text
    assert 'id="now"' not in page.text
    response = client.get("/api/speed", params={"speed_m_s": 20})
    assert response.status_code == 200
    body = response.json()
    wavelength = 3e8 / 10.5e9
    doppler = 2 * 20 / wavelength
    assert abs(body["doppler_hz"] - doppler) < 0.1
    assert abs(body["phase_deg"] - doppler * 167e-6 * 360) < 0.05
    assert abs(body["i0"][0] - 1) < 1e-6
    assert abs(body["q0"][0]) < 1e-6
    phase = math.radians(body["phase_deg"])
    assert abs(body["i1"][0] - math.cos(phase)) < 1e-4
    assert abs(body["q1"][0] - math.sin(phase)) < 1e-4
    cosine, sine = math.cos(phase), math.sin(phase)
    rotated_i = body["i0"][10] * cosine - body["q0"][10] * sine
    rotated_q = body["i0"][10] * sine + body["q0"][10] * cosine
    assert abs(rotated_i - body["i1"][10]) < 1e-3
    assert abs(rotated_q - body["q1"][10]) < 1e-3
    assert abs(body["beat_hz"] - (20e6 / 30e-6) * 1e-6) < 1
    assert len(body["frame_phase_deg"]) == 32
    assert body["frame_phase_deg"][0] == 0
    assert abs(body["frame_phase_deg"][1] - body["phase_deg"]) < 0.05
    assert abs(body["frame_phase_deg"][31] - body["phase_deg"] * 31) < 0.5
    assert "一帧 32 次" in page.text
    assert 'id="stairs"' in page.text
    assert "第 32 次" in page.text
    assert "f = 2 × 速度" in page.text
    assert "v = f × λ / 2" in page.text


def test_angle_past_endfire_is_rejected():
    response = client.get("/api/beam", params={"theta": 91})
    assert response.status_code == 400
