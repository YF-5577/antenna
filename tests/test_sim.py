"""IQ 立方闭环：波束形成 → 脉压 → RD → CFAR。"""

from fastapi.testclient import TestClient

from app import app
from beam.compress import from_compress
from beam.echo import BANDWIDTH_HZ, SPEED_M_S
import numpy as np

from beam.rd import CFAR_GUARD, CFAR_REF, N_CHIRPS, alias_velocity_m_s
from beam.sim import from_sim
from beam.speed import CARRIER_HZ, PRI_S

client = TestClient(app)

_RESOLUTION_M = SPEED_M_S / (2.0 * BANDWIDTH_HZ)
_WAVELENGTH = SPEED_M_S / CARRIER_HZ
_V_RES = _WAVELENGTH / (2.0 * N_CHIRPS * PRI_S)
_V_UNAMBIG = _WAVELENGTH / (4.0 * PRI_S)


def test_cube_shape_is_pulses_elements_samples():
    row = from_sim(range_m=150.0, speed_m_s=20.0, target_deg=0.0, beam_deg=0.0)
    assert row.n_pulses == 32
    assert row.n_elements == 16
    assert row.n_samples > 600
    assert row.cube_shape == (32, 16, row.n_samples)


def test_pointed_target_range_and_speed_match_truth():
    row = from_sim(range_m=150.0, speed_m_s=20.0, target_deg=10.0, beam_deg=10.0)
    assert abs(row.peak_range_m - 150.0) <= _RESOLUTION_M * 2.0
    assert abs(row.peak_velocity_m_s - 20.0) <= _V_RES * 3.0
    assert row.detected is True


def test_beam_pointed_away_weakens_the_echo():
    aligned = from_sim(range_m=180.0, speed_m_s=0.0, target_deg=0.0, beam_deg=0.0, noise=0.02)
    away = from_sim(range_m=180.0, speed_m_s=0.0, target_deg=0.0, beam_deg=40.0, noise=0.02)
    assert away.peak_power < aligned.peak_power * 0.25


def test_speed_folds_beyond_unambiguous_window():
    row = from_sim(range_m=150.0, speed_m_s=60.0, target_deg=0.0, beam_deg=0.0)
    apparent = alias_velocity_m_s(60.0, _V_UNAMBIG)
    assert row.velocity_folded is True
    assert abs(row.peak_velocity_m_s - apparent) <= _V_RES * 3.0


def test_sim_range_peak_agrees_with_compress_lesson():
    sim = from_sim(range_m=220.0, speed_m_s=0.0, target_deg=0.0, beam_deg=0.0, noise=0.0)
    lesson = from_compress(220.0, 1.0)
    assert abs(sim.peak_range_m - lesson.peak_range_m) <= _RESOLUTION_M * 2.0


def test_waveform_keeps_iq_and_chirp_does_not_fold():
    row = from_sim(range_m=150.0, speed_m_s=0.0, target_deg=0.0, beam_deg=0.0, noise=0.0)
    assert len(row.beam_i) == row.n_samples
    assert len(row.beam_q) == row.n_samples
    assert max(abs(value) for value in row.beam_q) > 0.2
    wave = np.array(row.beam_i) + 1j * np.array(row.beam_q)
    mag = np.abs(wave)
    active = np.flatnonzero(mag > 0.2 * mag.max())
    assert active.size > 100
    segment = wave[active[0] : active[-1] + 1]
    phase = np.unwrap(np.angle(segment))
    freq = np.diff(phase) / (2.0 * np.pi) * row.sample_hz
    assert freq[-20:].mean() > 12e6


def test_cfar_slice_is_exposed_with_threshold_in_db():
    row = from_sim(range_m=150.0, speed_m_s=20.0, target_deg=0.0, beam_deg=0.0, noise=0.04, k=3.0)
    assert len(row.slice_db) == row.n_range
    assert abs(max(row.slice_db)) < 0.05
    # 目标那一格应该就是这一行里最亮的
    assert row.slice_db[row.cut_range_index] > -1.0
    assert row.threshold_db < 0.0
    assert row.noise_db < row.threshold_db
    assert row.detected is True
    assert row.delay_us > 0.9 and row.delay_us < 1.1


def test_noise_slider_actually_changes_the_cfar_noise_estimate():
    """噪声滑块必须真的抬高噪声底。若参考格落在主瓣/旁瓣上，这条会失败。"""
    quiet = from_sim(range_m=150.0, speed_m_s=20.0, target_deg=0.0, beam_deg=0.0, noise=0.0)
    loud = from_sim(range_m=150.0, speed_m_s=20.0, target_deg=0.0, beam_deg=0.0, noise=0.30)
    # 噪声底随噪声单调抬升（幅度可以小，但方向必须对）
    assert loud.noise_est > quiet.noise_est * 1.02
    assert loud.threshold > quiet.threshold
    # 参考格不能落在主瓣裙边上
    assert quiet.noise_est / quiet.peak_power < 1e-4


def test_noise_slider_moves_the_floor_by_a_visible_amount():
    """噪声从 0 拉到 0.3，噪声底至少要抬 6 dB，否则滑块在页面上等于没用。"""
    quiet = from_sim(range_m=150.0, speed_m_s=20.0, target_deg=0.0, beam_deg=0.0, noise=0.0)
    loud = from_sim(range_m=150.0, speed_m_s=20.0, target_deg=0.0, beam_deg=0.0, noise=0.30)
    lift = 10.0 * np.log10(loud.noise_est / quiet.noise_est)
    assert lift > 6.0, f"噪声底只抬了 {lift:.1f} dB，滑块形同虚设"


def test_cfar_reference_cells_clear_the_mainlobe():
    """参考格必须落在主瓣之外，否则估的是目标自己。"""
    row = from_sim(range_m=150.0, speed_m_s=20.0, target_deg=0.0, beam_deg=0.0, noise=0.0)
    sl = np.array(row.slice_db)
    cut = row.cut_range_index
    guard = max(CFAR_GUARD, int(np.ceil(row.mainlobe_bins / 2.0)) + 1)
    refs = [sl[cut + side * off]
            for side in (-1, 1)
            for off in range(guard + 1, guard + 1 + CFAR_REF)
            if 0 <= cut + side * off < len(sl)]
    assert refs, "参考格全落在窗口外"
    assert max(refs) < -35.0, f"参考格仍在旁瓣上: {max(refs):.1f} dB"


def test_cfar_guard_covers_windowed_mainlobe_at_every_range():
    """加窗后主瓣变宽。guard 必须按实际主瓣宽度算，否则任何距离都会被裙边污染。"""
    for rng in range(40, 521, 40):
        row = from_sim(range_m=float(rng), speed_m_s=20.0, target_deg=0.0,
                       beam_deg=0.0, noise=0.0)
        ratio = row.noise_est / row.peak_power
        assert ratio < 1e-4, (
            f"{rng} m: 噪声底 {10 * np.log10(ratio):.1f} dB 相对峰值，"
            f"参考格落在主瓣裙边上（mainlobe_bins={row.mainlobe_bins:.2f}）"
        )


def test_echo_edge_marker_uses_geometry_not_envelope_threshold():
    """前沿位置必须由距离换算，不能靠包络阈值找。

    波束偏离大时信号很弱，噪声会越过阈值，前沿曾被误判到 0.68 µs。
    """
    page = client.get("/sim")
    assert "body.delay_us" in page.text
    assert "envMax * 0.35" not in page.text


def test_off_beam_keeps_the_delay_correct():
    """方位偏离只改变幅度，不改变回波到达时刻。"""
    aligned = from_sim(range_m=150.0, speed_m_s=20.0, target_deg=0.0, beam_deg=0.0, noise=0.04)
    off = from_sim(range_m=150.0, speed_m_s=20.0, target_deg=29.0, beam_deg=0.0, noise=0.04)
    assert abs(off.delay_us - aligned.delay_us) < 1e-9
    assert off.peak_power < aligned.peak_power * 0.1


def test_elevation_offset_weakens_the_echo():
    """俯仰偏出和方位偏出一样，会削弱回波。"""
    aligned = from_sim(180.0, 0.0, 0.0, 0.0, 1.0, 0.02, 3.0)
    away = from_sim(180.0, 0.0, 0.0, 0.0, 1.0, 0.02, 3.0, target_el_deg=0.0, beam_el_deg=20.0)
    assert away.peak_power < aligned.peak_power * 0.25


def test_azimuth_and_elevation_are_symmetric():
    """4×4 面阵对方位和俯仰对称：同样偏 20°，衰减应该一样。"""
    az_off = from_sim(180.0, 0.0, 0.0, 20.0, 1.0, 0.0, 3.0)
    el_off = from_sim(180.0, 0.0, 0.0, 0.0, 1.0, 0.0, 3.0, beam_el_deg=20.0)
    ratio = el_off.peak_power / az_off.peak_power
    assert 0.9 < ratio < 1.1, f"方位/俯仰不对称：比值 {ratio:.3f}"


def test_target_elevation_changes_the_echo_not_the_beam():
    """目标俯仰偏、波束在 0°：回波变弱，但距离速度不变。"""
    flat = from_sim(150.0, 20.0, 0.0, 0.0, 1.0, 0.04, 3.0)
    tilted = from_sim(150.0, 20.0, 0.0, 0.0, 1.0, 0.04, 3.0, target_el_deg=25.0)
    assert tilted.peak_power < flat.peak_power * 0.25
    assert abs(tilted.delay_us - flat.delay_us) < 1e-9
    assert abs(tilted.peak_range_m - flat.peak_range_m) <= _RESOLUTION_M * 2.0


def test_elevation_range_is_validated():
    import pytest

    with pytest.raises(ValueError):
        from_sim(150.0, 0.0, 0.0, 0.0, 1.0, 0.04, 3.0, target_el_deg=85.0)
    with pytest.raises(ValueError):
        from_sim(150.0, 0.0, 0.0, 0.0, 1.0, 0.04, 3.0, beam_el_deg=-85.0)


def test_steering_matches_the_plane_pattern_peak():
    """波束指向 (az, el) 时，4×4 面阵方向图峰值必须落在这个角度。"""
    from beam.plane import cut_plane, from_plane, plane_weights

    steer = from_plane(25.0, -15.0)
    pattern = cut_plane(steer.code, plane_weights(1.0))
    assert abs(pattern.peak_az_deg - 25.0) <= 2.0
    assert abs(pattern.peak_el_deg - (-15.0)) <= 2.0


def test_beam_scans_to_the_target_and_nowhere_else():
    """目标在 (25°, -15°)，波束扫过一圈，最大功率必须出现在 (25°, -15°)。

    这条盯的是相位符号：若回波和权重的符号同号，峰会长在 (-25°, +15°)。
    """
    target_az, target_el = 25.0, -15.0
    best = None
    for beam_az, beam_el in ((0, 0), (25, 0), (0, -15), (25, -15),
                             (-25, 15), (40, 40), (-25, -15), (25, 15)):
        row = from_sim(
            150.0, 20.0, target_az, float(beam_az), 1.0, 0.0, 3.0,
            target_el_deg=target_el, beam_el_deg=float(beam_el),
        )
        if best is None or row.peak_power > best[0]:
            best = (row.peak_power, beam_az, beam_el)
    assert (best[1], best[2]) == (25, -15), (
        f"波束峰值出现在 ({best[1]}, {best[2]})，应该是 (25, -15)"
    )


def test_mirror_direction_is_suppressed():
    """镜像方向 (-25°, +15°) 必须明显弱于对准方向。"""
    right = from_sim(150.0, 20.0, 25.0, 25.0, 1.0, 0.0, 3.0,
                     target_el_deg=-15.0, beam_el_deg=-15.0)
    mirror = from_sim(150.0, 20.0, 25.0, -25.0, 1.0, 0.0, 3.0,
                      target_el_deg=-15.0, beam_el_deg=15.0)
    assert mirror.peak_power < right.peak_power * 0.01


def test_30_degree_steering_puts_a_true_null_on_boresight():
    """4×4 面阵指向 (30°, 30°) 时，(0°, 0°) 正好是零陷。

    这不是 bug：相邻阵元相位差正好 90°，4 个阵元贡献
    sum(exp(j·k·π/2), k=0..3) = 0，数学上精确抵消。
    这条测试把这个物理现象固定住，防止以后有人把它当 bug "修" 掉。
    """
    from beam.plane import cut_plane, from_plane, plane_weights

    steer = from_plane(30.0, 30.0)
    pattern = cut_plane(steer.code, plane_weights(1.0))
    az_axis = np.array(pattern.az_deg)
    el_axis = np.array(pattern.el_deg)
    db = np.array(pattern.db)
    i0 = int(np.argmin(np.abs(az_axis - 0.0)))
    j0 = int(np.argmin(np.abs(el_axis - 0.0)))
    assert db[j0][i0] < -100.0, f"零陷深度只有 {db[j0][i0]:.1f} dB"

    # 同样的几何，回波也必须几乎收不到
    row = from_sim(150.0, 20.0, 0.0, 30.0, 1.0, 0.0, 3.0, beam_el_deg=30.0)
    aligned = from_sim(150.0, 20.0, 0.0, 0.0, 1.0, 0.0, 3.0, beam_el_deg=0.0)
    assert row.peak_power < aligned.peak_power * 1e-6


def test_sim_api_accepts_elevation():
    response = client.get(
        "/api/sim",
        params={
            "range_m": 150,
            "speed_m_s": 20,
            "target_deg": 10,
            "beam_deg": 10,
            "target_el_deg": 15,
            "beam_el_deg": 15,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["target_el_deg"] == 15.0
    assert body["beam_el_deg"] == 15.0
    assert body["detected"] is True
    assert abs(body["peak_range_m"] - 150) <= _RESOLUTION_M * 2.0


def test_sim_page_has_elevation_sliders():
    page = client.get("/sim")
    assert 'id="target-el"' in page.text
    assert 'id="beam-el"' in page.text
    assert "目标俯仰" in page.text
    assert "波束俯仰" in page.text


def test_sim_exposes_the_2d_pattern_for_the_heatmap():
    """页面要画方位-俯仰热力图，后端必须把方向图网格一起返回。"""
    row = from_sim(150.0, 20.0, 10.0, 20.0, 1.0, 0.04, 3.0,
                   target_el_deg=-5.0, beam_el_deg=10.0)
    assert len(row.pattern_az_deg) == len(row.pattern_el_deg) == len(row.pattern_db)
    assert row.pattern_az_deg[0] == -90.0
    assert row.pattern_az_deg[-1] == 90.0
    # 每一行长度一致，且是 dB（峰值 0）
    widths = {len(line) for line in row.pattern_db}
    assert widths == {len(row.pattern_az_deg)}
    assert abs(max(max(line) for line in row.pattern_db)) < 0.05
    # 峰值必须落在波束指向附近
    peak = (-1e9, 0.0, 0.0)
    for ei, line in enumerate(row.pattern_db):
        for ai, value in enumerate(line):
            if value > peak[0]:
                peak = (value, row.pattern_az_deg[ai], row.pattern_el_deg[ei])
    assert abs(peak[1] - 20.0) <= 2.0, f"热力图峰值方位 {peak[1]}，应为 20°"
    assert abs(peak[2] - 10.0) <= 2.0, f"热力图峰值俯仰 {peak[2]}，应为 10°"


def test_sim_page_draws_the_beam_direction():
    """页面上必须有热力图和波束立体图两块画布。"""
    page = client.get("/sim")
    assert 'id="pattern"' in page.text
    assert 'id="beam3d"' in page.text
    assert "波束指向" in page.text


def test_sim_api_returns_pattern_grid():
    response = client.get(
        "/api/sim",
        params={
            "range_m": 150,
            "speed_m_s": 20,
            "target_deg": 0,
            "beam_deg": 0,
            "target_el_deg": 0,
            "beam_el_deg": 0,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert "pattern_db" in body
    assert "pattern_az_deg" in body
    assert "pattern_el_deg" in body
    assert len(body["pattern_az_deg"]) == 91


def test_sim_page_walks_four_steps():
    page = client.get("/sim")
    assert page.status_code == 200
    assert "仿真" in page.text
    assert "IQ" in page.text
    # 一页四步，每步一个问题一张图
    for question in ("回波什么时候到", "长脉冲怎么变成尖峰", "速度藏在哪里", "该不该信这个点"):
        assert question in page.text
    response = client.get(
        "/api/sim",
        params={
            "range_m": 150,
            "speed_m_s": 20,
            "target_deg": 0,
            "beam_deg": 0,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["n_pulses"] == 32
    assert body["n_elements"] == 16
    assert abs(body["peak_range_m"] - 150) <= _RESOLUTION_M * 2.0
    assert body["detected"] is True
    assert len(body["rd_db"]) == body["n_range"]
    assert len(body["slice_db"]) == body["n_range"]
    assert body["threshold_db"] < 0.0
    assert body["velocity_resolution_m_s"] > 0.0
    home = client.get("/")
    assert 'href="/sim"' in home.text
