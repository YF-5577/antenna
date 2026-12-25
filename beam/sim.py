"""4×4 面阵 IQ 立方：场景 → 波束形成 → 脉压 → RD → CFAR。

阵元排成 4 列 × 4 排，左右、上下间距都是半个波长。
方位和俯仰是两个独立的指向角，相位按
    第 (列, 排) 个阵元 = 列 × 180°·sin(方位) + 排 × 180°·sin(俯仰)
铺开，与 beam/plane.py 的约定一致。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from beam.echo import BANDWIDTH_HZ, CHIRP_S, SPEED_M_S
from beam.plane import N_COL, N_ROW, cut_plane, from_plane, plane_weights
from beam.rd import CFAR_GUARD, CFAR_REF, N_CHIRPS, alias_velocity_m_s
from beam.speed import CARRIER_HZ, PRI_S

RANGE_MIN_M = 40.0
RANGE_MAX_M = 520.0
N_RANGE = 96
LISTEN_S = 2.0 * RANGE_MAX_M / SPEED_M_S + CHIRP_S + 5e-6
PROFILE_POINTS = 240
# 高于带宽，避免 chirp 扫到奈奎斯特后频率折返。
FS_HZ = 50e6
# 阵元总数不变（16），IQ 立方的内存和形状与一维线阵相同。
N_ELEMENTS = N_COL * N_ROW
# 俯仰收到 ±80°：再往上波束退化成一条线，没有物理意义。
EL_LIMIT_DEG = 80.0


@dataclass(frozen=True)
class Sim:
    range_m: float
    speed_m_s: float
    target_deg: float
    beam_deg: float
    target_el_deg: float
    beam_el_deg: float
    amplitude: float
    noise: float
    k: float
    n_pulses: int
    n_elements: int
    n_samples: int
    sample_hz: float
    cube_shape: tuple[int, int, int]
    peak_range_m: float
    peak_velocity_m_s: float
    apparent_velocity_m_s: float
    velocity_folded: bool
    peak_power: float
    detected: bool
    noise_est: float
    threshold: float
    cut_power: float
    n_range: int
    n_doppler: int
    wavelength_m: float
    resolution_m: float
    velocity_resolution_m_s: float
    unambiguous_velocity_m_s: float
    element_i: tuple[float, ...]
    element_q: tuple[float, ...]
    beam_i: tuple[float, ...]
    beam_q: tuple[float, ...]
    profile_range_m: tuple[float, ...]
    profile_db: tuple[float, ...]
    range_m_axis: tuple[float, ...]
    velocity_m_s: tuple[float, ...]
    rd_db: tuple[tuple[float, ...], ...]
    cut_range_index: int
    cut_doppler_index: int
    slice_db: tuple[float, ...]
    threshold_db: float
    noise_db: float
    delay_us: float
    mainlobe_bins: float
    pattern_az_deg: tuple[float, ...]
    pattern_el_deg: tuple[float, ...]
    pattern_db: tuple[tuple[float, ...], ...]


def _correlate_complex(received: np.ndarray, matched: np.ndarray) -> np.ndarray:
    total = len(received) + len(matched) - 1
    n_fft = 1 << (total - 1).bit_length()
    spectrum = np.fft.fft(received, n_fft) * np.fft.fft(matched, n_fft)
    return np.fft.ifft(spectrum)[:total]


def _ca_cfar_1d(power: np.ndarray, cut: int, guard: int, ref: int, k: float) -> tuple[float, float, bool]:
    samples = []
    for side in (-1, 1):
        for offset in range(guard + 1, guard + ref + 1):
            index = cut + side * offset
            if 0 <= index < len(power):
                samples.append(float(power[index]))
    est = float(np.mean(power)) if not samples else sum(samples) / len(samples)
    threshold = k * est
    cut_power = float(power[cut])
    return est, threshold, cut_power > threshold


def _blackman_harris(count: int) -> np.ndarray:
    """4 项 Blackman-Harris 窗：旁瓣 −92 dB，让热噪声不再被距离旁瓣遮住。"""
    index = np.arange(count, dtype=np.float64)
    x = 2.0 * np.pi * index / max(count - 1, 1)
    return (
        0.35875
        - 0.48829 * np.cos(x)
        + 0.14128 * np.cos(2.0 * x)
        - 0.01168 * np.cos(3.0 * x)
    )


def _chirp() -> tuple[np.ndarray, np.ndarray, int]:
    chirp_count = max(int(round(CHIRP_S * FS_HZ)), 8)
    times = np.arange(chirp_count, dtype=np.float64) / FS_HZ
    slope = BANDWIDTH_HZ / CHIRP_S
    phase = np.pi * slope * times * times
    transmit = np.exp(1j * phase)
    # 匹配滤波器加 Blackman-Harris 窗。矩形窗的距离旁瓣只有 −13 dB，
    # Hamming 到 −43 dB，都高于热噪声（约 −70 dB），会把 CFAR 的参考格
    # 污染成目标自己的旁瓣。Blackman-Harris 压到 −92 dB，热噪声才露出来。
    matched = np.conj(transmit[::-1]) * _blackman_harris(chirp_count)
    return transmit, matched, chirp_count


def _waveform_iq(wave: np.ndarray) -> tuple[tuple[float, ...], tuple[float, ...]]:
    i_vals = tuple(round(float(np.real(sample)), 4) for sample in wave)
    q_vals = tuple(round(float(np.imag(sample)), 4) for sample in wave)
    return i_vals, q_vals


def from_sim(
    range_m: float,
    speed_m_s: float,
    target_deg: float = 0.0,
    beam_deg: float = 0.0,
    amplitude: float = 1.0,
    noise: float = 0.04,
    k: float = 3.0,
    seed: int = 1,
    target_el_deg: float = 0.0,
    beam_el_deg: float = 0.0,
) -> Sim:
    distance = float(range_m)
    speed = float(speed_m_s)
    target = float(target_deg)
    beam = float(beam_deg)
    target_el = float(target_el_deg)
    beam_el = float(beam_el_deg)
    level = float(amplitude)
    floor = float(noise)
    factor = float(k)
    if distance < RANGE_MIN_M or distance > RANGE_MAX_M:
        raise ValueError(f"距离必须在 {RANGE_MIN_M:.0f} 到 {RANGE_MAX_M:.0f} m")
    if speed < -80.0 or speed > 80.0:
        raise ValueError("速度必须在 -80 到 80 m/s")
    if target < -90.0 or target > 90.0 or beam < -90.0 or beam > 90.0:
        raise ValueError("方位角必须在 ±90° 以内")
    if abs(target_el) > EL_LIMIT_DEG or abs(beam_el) > EL_LIMIT_DEG:
        raise ValueError(f"俯仰角必须在 ±{EL_LIMIT_DEG:.0f}° 以内")
    if level < 0.1 or level > 1.0:
        raise ValueError("幅度必须在 0.1 到 1")
    if floor < 0.0 or floor > 0.5:
        raise ValueError("噪声必须在 0 到 0.5 之间")
    if factor < 1.0 or factor > 10.0:
        raise ValueError("倍数 k 必须在 1 到 10 之间")

    transmit, matched, chirp_count = _chirp()
    n_samples = max(int(round(LISTEN_S * FS_HZ)), chirp_count + 8)
    delay = 2.0 * distance / SPEED_M_S
    delay_samples = int(round(delay * FS_HZ))
    wavelength = SPEED_M_S / CARRIER_HZ
    doppler = 2.0 * speed / wavelength
    sine_az = math.sin(math.radians(target))
    sine_el = math.sin(math.radians(target_el))

    cube = np.zeros((N_CHIRPS, N_ELEMENTS, n_samples), dtype=np.complex128)
    rng = np.random.default_rng(seed)
    for pulse in range(N_CHIRPS):
        slow = np.exp(1j * 2.0 * np.pi * doppler * PRI_S * pulse)
        for row in range(N_ROW):
            for col in range(N_COL):
                element = row * N_COL + col
                spatial = np.exp(-1j * np.pi * (col * sine_az + row * sine_el))
                start = delay_samples
                end = min(start + chirp_count, n_samples)
                if 0 <= start < end:
                    length = end - start
                    cube[pulse, element, start:end] += (
                        level * transmit[:length] * spatial * slow
                    )
        if floor > 0.0:
            # 每个阵元各有独立噪声。若所有阵元共用同一份噪声，
            # 波束形成会把它当信号相干叠加，噪声底就永远不随波束指向变化。
            noise_iq = (
                rng.normal(0.0, floor, (N_ELEMENTS, n_samples))
                + 1j * rng.normal(0.0, floor, (N_ELEMENTS, n_samples))
            ) / math.sqrt(2.0)
            cube[pulse, :, :] += noise_iq

    steer = from_plane(beam, beam_el)
    # from_plane 返回 4×4 嵌套元组（外层排、内层列），展平顺序要和
    # 上面的 element = row * N_COL + col 对齐，所以用行优先 reshape。
    quant = np.array(steer.quant_deg, dtype=np.float64).reshape(N_ELEMENTS)
    # 符号：回波按 exp(-jπ(col·sin_az + row·sin_el)) 生成，权重必须取
    # exp(+j·quant) 才能把它抵消。用 exp(-j·quant) 会让波束指向镜像方向
    # (-az, -el)，这正是 from_plane 的约定（cut_plane 的传播项也带负号）。
    weights = np.exp(1j * np.deg2rad(quant))
    beamformed = np.tensordot(cube, weights, axes=([1], [0])) / N_ELEMENTS

    profiles = []
    mag_rows = []
    for pulse in range(N_CHIRPS):
        compressed = _correlate_complex(beamformed[pulse], matched)
        mag_rows.append(compressed)
    mag = np.stack(mag_rows, axis=0)

    matched_len = len(matched)
    ranges: list[float] = []
    cols: list[int] = []
    for index in range(chirp_count, mag.shape[1] - chirp_count):
        delay_s = (index - (matched_len - 1)) / FS_HZ
        if delay_s < 0.0:
            continue
        range_bin = delay_s * SPEED_M_S / 2.0
        if range_bin < RANGE_MIN_M:
            continue
        if range_bin > RANGE_MAX_M:
            break
        ranges.append(range_bin)
        cols.append(index)
    if not cols:
        raise ValueError("距离窗里没有采样")

    rd_cube = mag[:, cols]
    doppler_window = np.hanning(N_CHIRPS)[:, None]
    spectrum = np.fft.fftshift(np.fft.fft(rd_cube * doppler_window, axis=0), axes=0)
    power = np.abs(spectrum) ** 2
    peak_power = float(np.max(power))
    peak_flat = int(np.argmax(power))
    peak_d, peak_r = np.unravel_index(peak_flat, power.shape)

    freqs = np.fft.fftshift(np.fft.fftfreq(N_CHIRPS, PRI_S))
    velocity_axis = freqs * wavelength / 2.0
    range_axis = np.array(ranges, dtype=np.float64)

    # 显示用均匀距离轴
    display_ranges = np.linspace(RANGE_MIN_M, RANGE_MAX_M, N_RANGE)
    display = np.zeros((N_CHIRPS, N_RANGE), dtype=np.float64)
    for ri, axis_r in enumerate(display_ranges):
        src = int(np.argmin(np.abs(range_axis - axis_r)))
        display[:, ri] = power[:, src]

    v_unambig = wavelength / (4.0 * PRI_S)
    apparent = alias_velocity_m_s(speed, v_unambig)
    folded = abs(speed) > v_unambig + 0.05
    cut_ri = int(np.argmin(np.abs(display_ranges - distance)))
    cut_vi = int(np.argmin(np.abs(velocity_axis - apparent)))

    # 主瓣宽度（以显示格计）。CFAR 的 guard 必须盖住整个主瓣，
    # 否则参考格会落在主瓣裙边上，估出来的"噪声"其实是目标自己。
    # 加窗会把主瓣撑宽：矩形窗约 2 个分辨率单元，Hamming 约 2.5 个，
    # 取 3 倍分辨率留够余量。
    bin_width_m = (display_ranges[-1] - display_ranges[0]) / (N_RANGE - 1)
    resolution_m = SPEED_M_S / (2.0 * BANDWIDTH_HZ)
    mainlobe_bins = max(1.0, 3.0 * resolution_m / bin_width_m)
    guard = max(CFAR_GUARD, int(math.ceil(mainlobe_bins)) + 1)
    noise_est, threshold, detected = _ca_cfar_1d(
        display[cut_vi, :], cut_ri, guard, CFAR_REF, factor
    )
    cut_power = float(display[cut_vi, cut_ri])

    peak_norm = float(np.max(display)) if float(np.max(display)) > 0 else 1.0
    display_db = 10.0 * np.log10(np.maximum(display, peak_norm * 1e-8) / peak_norm)

    first_profile = np.abs(spectrum[peak_d, :])
    profile_peak = float(np.max(first_profile)) if first_profile.size else 1.0
    profile_db = 20.0 * np.log10(np.maximum(first_profile, profile_peak * 1e-8) / profile_peak)
    if len(ranges) > PROFILE_POINTS:
        step = max(1, len(ranges) // PROFILE_POINTS)
        profile_range = tuple(round(ranges[i], 1) for i in range(0, len(ranges), step))
        profile_db_out = tuple(round(float(profile_db[i]), 2) for i in range(0, len(ranges), step))
    else:
        profile_range = tuple(round(value, 1) for value in ranges)
        profile_db_out = tuple(round(float(value), 2) for value in profile_db)

    element_i, element_q = _waveform_iq(cube[0, 0])
    beam_i, beam_q = _waveform_iq(beamformed[0])

    # 波束方向图：给页面画方位-俯仰热力图用。91×91 只要 9 ms。
    pattern = cut_plane(steer.code, plane_weights(1.0))

    # 沿距离切一刀，把门限也换算到同一条 dB 轴上，方便画图。
    slice_db = tuple(round(float(value), 2) for value in display_db[cut_vi, :])
    threshold_db = 10.0 * math.log10(max(threshold, 1e-12) / peak_norm)
    noise_db = 10.0 * math.log10(max(noise_est, 1e-12) / peak_norm)
    delay_us = 2.0 * distance / SPEED_M_S * 1e6

    peak_range = float(range_axis[peak_r])
    peak_velocity = float(velocity_axis[peak_d])

    return Sim(
        range_m=distance,
        speed_m_s=speed,
        target_deg=target,
        beam_deg=beam,
        target_el_deg=target_el,
        beam_el_deg=beam_el,
        amplitude=level,
        noise=floor,
        k=factor,
        n_pulses=N_CHIRPS,
        n_elements=N_ELEMENTS,
        n_samples=n_samples,
        sample_hz=FS_HZ,
        cube_shape=(N_CHIRPS, N_ELEMENTS, n_samples),
        peak_range_m=peak_range,
        peak_velocity_m_s=peak_velocity,
        apparent_velocity_m_s=apparent,
        velocity_folded=folded,
        peak_power=peak_power,
        detected=detected,
        noise_est=noise_est,
        threshold=threshold,
        cut_power=cut_power,
        n_range=N_RANGE,
        n_doppler=N_CHIRPS,
        wavelength_m=wavelength,
        resolution_m=SPEED_M_S / (2.0 * BANDWIDTH_HZ),
        velocity_resolution_m_s=wavelength / (2.0 * N_CHIRPS * PRI_S),
        unambiguous_velocity_m_s=v_unambig,
        element_i=element_i,
        element_q=element_q,
        beam_i=beam_i,
        beam_q=beam_q,
        profile_range_m=profile_range,
        profile_db=profile_db_out,
        range_m_axis=tuple(round(float(value), 1) for value in display_ranges),
        velocity_m_s=tuple(round(float(value), 2) for value in velocity_axis),
        rd_db=tuple(tuple(round(float(display_db[vi, ri]), 2) for vi in range(N_CHIRPS)) for ri in range(N_RANGE)),
        cut_range_index=cut_ri,
        cut_doppler_index=cut_vi,
        slice_db=slice_db,
        threshold_db=round(threshold_db, 2),
        noise_db=round(noise_db, 2),
        delay_us=round(delay_us, 4),
        mainlobe_bins=round(mainlobe_bins, 3),
        pattern_az_deg=pattern.az_deg,
        pattern_el_deg=pattern.el_deg,
        pattern_db=tuple(
            tuple(round(float(value), 1) for value in line)
            for line in pattern.db
        ),
    )
