"""本地页面：拖动指向角，查看 16 个阵元的相位和方向图。

在这个目录运行：

    uvicorn app:app --reload

然后打开 http://127.0.0.1:8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from beam.angle import from_monopulse
from beam.chain import from_chain
from beam.compress import from_compress
from beam.cfar import from_cfar
from beam.echo import from_range
from beam.pattern import cut, element_weights
from beam.phase import from_angle
from beam.quantize_compare import from_quantize_compare, pattern_payload
from beam.plane import cut_plane, from_plane, plane_weights
from beam.pulse_compare import from_pulse_compare, mode_payload
from beam.rd import from_rd
from beam.sim import from_sim
from beam.speed import from_speed

app = FastAPI(title="相控阵指向")
_WEB = Path(__file__).resolve().parent / "web"

# 只用于页面上显示毫米数。方向图按半波长计算，不读这个值。
_SPACING_MM = (3.0e8 / 10.5e9) / 2.0 * 1000.0


@app.get("/")
def home() -> FileResponse:
    return FileResponse(_WEB / "home.html")


@app.get("/line")
def line() -> FileResponse:
    return FileResponse(_WEB / "index.html")


@app.get("/plane")
def plane_page() -> FileResponse:
    return FileResponse(_WEB / "plane.html")


@app.get("/echo")
def echo_page() -> FileResponse:
    return FileResponse(_WEB / "echo.html")


@app.get("/compress")
def compress_page() -> FileResponse:
    return FileResponse(_WEB / "compress.html")


@app.get("/pulse")
def pulse_page() -> FileResponse:
    return FileResponse(_WEB / "pulse.html")


@app.get("/speed")
def speed_page() -> FileResponse:
    return FileResponse(_WEB / "speed.html")


@app.get("/rd")
def rd_page() -> FileResponse:
    return FileResponse(_WEB / "rd.html")


@app.get("/cfar")
def cfar_page() -> FileResponse:
    return FileResponse(_WEB / "cfar.html")


@app.get("/angle")
def angle_page() -> FileResponse:
    return FileResponse(_WEB / "angle.html")


@app.get("/chain")
def chain_page() -> FileResponse:
    return FileResponse(_WEB / "chain.html")


@app.get("/sim")
def sim_page() -> FileResponse:
    return FileResponse(_WEB / "sim.html")


@app.get("/api/angle")
def angle(beam_deg: float, target_deg: float) -> dict:
    try:
        row = from_monopulse(beam_deg, target_deg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "beam_deg": row.beam_deg,
        "target_deg": row.target_deg,
        "squint_deg": row.squint_deg,
        "left_gain": round(row.left_gain, 4),
        "right_gain": round(row.right_gain, 4),
        "sum": round(row.sum, 4),
        "diff": round(row.diff, 4),
        "scan_deg": round(row.scan_deg, 3),
        "estimate_deg": round(row.estimate_deg, 3),
        "beamwidth_deg": round(row.beamwidth_deg, 2),
        "error_scan_deg": round(row.error_scan_deg, 3),
        "error_est_deg": round(row.error_est_deg, 3),
    }


@app.get("/api/beam")
def beam(theta: float, end: float = 1.0, compare: int = 1) -> dict:
    try:
        row = from_angle(theta)
        amplitudes = element_weights(end)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pattern = cut(row.code, row.commanded_deg, amplitudes)
    payload = {
        "commanded_deg": row.commanded_deg,
        "delta_deg": row.delta_deg,
        "ideal_deg": [round(value, 3) for value in row.ideal_deg],
        "code": list(row.code),
        "quant_deg": [round(value, 4) for value in row.quant_deg],
        "end": end,
        "amplitude": [round(value, 2) for value in amplitudes],
        "peak_deg": pattern.peak_deg,
        "error_deg": pattern.error_deg,
        "beamwidth_deg": pattern.beamwidth_deg,
        "beamwidth_left_deg": pattern.beamwidth_left_deg,
        "beamwidth_right_deg": pattern.beamwidth_right_deg,
        "sidelobe_db": pattern.sidelobe_db,
        "sidelobe_deg": pattern.sidelobe_deg,
        "angle_deg": list(pattern.angle_deg),
        "db": [round(value, 2) for value in pattern.db],
        "spacing_mm": round(_SPACING_MM, 3),
    }
    if compare:
        triple = from_quantize_compare(theta, end)
        payload["quantize"] = {
            "continuous": pattern_payload(triple.continuous),
            "bit7": pattern_payload(triple.bit7),
            "bit4": pattern_payload(triple.bit4),
        }
    return payload


@app.get("/api/plane")
def plane(az: float, el: float, end: float = 1.0) -> dict:
    try:
        grid = from_plane(az, el)
        amplitudes = plane_weights(end)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    pattern = cut_plane(grid.code, amplitudes)
    return {
        "az_deg": grid.az_deg,
        "el_deg": grid.el_deg,
        "delta_az_deg": grid.delta_az_deg,
        "delta_el_deg": grid.delta_el_deg,
        "end": end,
        "ideal_deg": [[round(value, 2) for value in row] for row in grid.ideal_deg],
        "code": [list(row) for row in grid.code],
        "quant_deg": [[round(value, 2) for value in row] for row in grid.quant_deg],
        "amplitude": [[round(value, 2) for value in row] for row in amplitudes],
        "peak_az_deg": pattern.peak_az_deg,
        "peak_el_deg": pattern.peak_el_deg,
        "beamwidth_az_deg": pattern.beamwidth_az_deg,
        "beamwidth_el_deg": pattern.beamwidth_el_deg,
        "sidelobe_db": pattern.sidelobe_db,
        "sidelobe_az_deg": pattern.sidelobe_az_deg,
        "sidelobe_el_deg": pattern.sidelobe_el_deg,
        "angle_deg": list(pattern.az_deg),
        "db": [[round(value, 1) for value in row] for row in pattern.db],
    }


@app.get("/api/pulse")
def pulse_api(range_m: float, amplitude: float = 1.0, window: int = 0) -> dict:
    try:
        row = from_pulse_compare(range_m, amplitude, window=bool(window))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "range_m": row.range_m,
        "amplitude": row.amplitude,
        "short": mode_payload(row.short),
        "long_plain": mode_payload(row.long_plain),
        "lfm": mode_payload(row.lfm),
    }


@app.get("/api/compress")
def compress(range_m: float, amplitude: float = 1.0, window: int = 0) -> dict:
    try:
        row = from_compress(range_m, amplitude, window=bool(window))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "range_m": row.range_m,
        "amplitude": row.amplitude,
        "delay_s": row.delay_s,
        "window": row.window,
        "resolution_m": round(row.resolution_m, 3),
        "compression_gain_db": round(row.compression_gain_db, 2),
        "peak_range_m": round(row.peak_range_m, 2),
        "peak_sidelobe_db": round(row.peak_sidelobe_db, 2),
        "range_m_axis": [round(value, 1) for value in row.range_m_axis],
        "db": [round(value, 2) for value in row.db],
    }


@app.get("/api/echo")
def echo(range_m: float, amplitude: float = 1.0) -> dict:
    try:
        wave = from_range(range_m, amplitude)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "range_m": wave.range_m,
        "amplitude": wave.amplitude,
        "delay_s": wave.delay_s,
        "beat_hz": wave.beat_hz,
        "time_us": [round(value * 1e6, 4) for value in wave.time_s],
        "i": [round(value, 4) for value in wave.i],
        "q": [round(value, 4) for value in wave.q],
    }


@app.get("/api/rd")
def rd(
    range_m: float,
    speed_m_s: float,
    amplitude: float = 1.0,
    noise: float = 0.08,
    k: float = 3.0,
    range2_m: float | None = None,
    speed2_m_s: float = 0.0,
    amplitude2: float = 0.0,
) -> dict:
    try:
        row = from_rd(
            range_m,
            speed_m_s,
            amplitude,
            noise=noise,
            k=k,
            range2_m=range2_m,
            speed2_m_s=speed2_m_s,
            amplitude2=amplitude2,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "range_m": row.range_m,
        "speed_m_s": row.speed_m_s,
        "amplitude": row.amplitude,
        "range2_m": row.range2_m,
        "speed2_m_s": row.speed2_m_s,
        "amplitude2": row.amplitude2,
        "noise_level": row.noise_level,
        "k": row.k,
        "doppler_hz": round(row.doppler_hz, 2),
        "wavelength_mm": round(3e8 / 10.5e9 * 1000, 3),
        "resolution_m": round(row.resolution_m, 3),
        "velocity_resolution_m_s": round(row.velocity_resolution_m_s, 3),
        "unambiguous_velocity_m_s": round(row.unambiguous_velocity_m_s, 2),
        "coherence_gain_db": round(row.coherence_gain_db, 2),
        "peak_range_m": round(row.peak_range_m, 2),
        "peak_velocity_m_s": round(row.peak_velocity_m_s, 2),
        "apparent_velocity_m_s": round(row.apparent_velocity_m_s, 2),
        "apparent_velocity2_m_s": round(row.apparent_velocity2_m_s, 2),
        "velocity_folded": row.velocity_folded,
        "velocity2_folded": row.velocity2_folded,
        "cut_range_index": row.cut_range_index,
        "cut_doppler_index": row.cut_doppler_index,
        "cut_power": round(row.cut_power, 4),
        "noise_est": round(row.noise_est, 4),
        "threshold": round(row.threshold, 4),
        "detected": row.detected,
        "n_range": row.n_range,
        "n_doppler": row.n_doppler,
        "range_m_axis": list(row.range_m_axis),
        "velocity_m_s": list(row.velocity_m_s),
        "db": [list(line) for line in row.db],
    }


@app.get("/api/speed")
def speed(speed_m_s: float) -> dict:
    try:
        pair = from_speed(speed_m_s)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "speed_m_s": pair.speed_m_s,
        "doppler_hz": pair.doppler_hz,
        "phase_deg": pair.phase_deg,
        "beat_hz": pair.beat_hz,
        "pri_us": pair.pri_s * 1e6,
        "wavelength_mm": pair.wavelength_m * 1000.0,
        "time_us": [round(value * 1e6, 4) for value in pair.time_s],
        "i0": [round(value, 4) for value in pair.i0],
        "q0": [round(value, 4) for value in pair.q0],
        "i1": [round(value, 4) for value in pair.i1],
        "q1": [round(value, 4) for value in pair.q1],
        "frame_phase_deg": [round(value, 2) for value in pair.frame_phase_deg],
    }


@app.get("/api/cfar")
def cfar(
    noise: float,
    k: float = 3.0,
    target: float = 3.0,
    clutter: float = 0.0,
) -> dict:
    try:
        row = from_cfar(noise, k, target, clutter)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "noise_level": row.noise_level,
        "k": row.k,
        "target": row.target,
        "clutter": row.clutter,
        "cut_index": row.cut_index,
        "power": [round(value, 3) for value in row.power],
        "noise_est": round(row.noise_est, 4),
        "threshold": round(row.threshold, 4),
        "detected": row.detected,
        "fixed_threshold": round(row.fixed_threshold, 4),
        "fixed_detected": row.fixed_detected,
    }


@app.get("/api/sim")
def sim_api(
    range_m: float,
    speed_m_s: float,
    target_deg: float = 0.0,
    beam_deg: float = 0.0,
    amplitude: float = 1.0,
    noise: float = 0.04,
    k: float = 3.0,
    target_el_deg: float = 0.0,
    beam_el_deg: float = 0.0,
) -> dict:
    try:
        row = from_sim(
            range_m,
            speed_m_s,
            target_deg,
            beam_deg,
            amplitude,
            noise,
            k,
            target_el_deg=target_el_deg,
            beam_el_deg=beam_el_deg,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "range_m": row.range_m,
        "speed_m_s": row.speed_m_s,
        "target_deg": row.target_deg,
        "beam_deg": row.beam_deg,
        "target_el_deg": row.target_el_deg,
        "beam_el_deg": row.beam_el_deg,
        "amplitude": row.amplitude,
        "noise": row.noise,
        "k": row.k,
        "n_pulses": row.n_pulses,
        "n_elements": row.n_elements,
        "n_samples": row.n_samples,
        "sample_hz": row.sample_hz,
        "cube_shape": list(row.cube_shape),
        "peak_range_m": round(row.peak_range_m, 2),
        "peak_velocity_m_s": round(row.peak_velocity_m_s, 2),
        "apparent_velocity_m_s": round(row.apparent_velocity_m_s, 2),
        "velocity_folded": row.velocity_folded,
        "peak_power": round(row.peak_power, 4),
        "detected": row.detected,
        "noise_est": round(row.noise_est, 4),
        "threshold": round(row.threshold, 4),
        "cut_power": round(row.cut_power, 4),
        "n_range": row.n_range,
        "n_doppler": row.n_doppler,
        "resolution_m": round(row.resolution_m, 3),
        "velocity_resolution_m_s": round(row.velocity_resolution_m_s, 3),
        "unambiguous_velocity_m_s": round(row.unambiguous_velocity_m_s, 2),
        "element_i": list(row.element_i),
        "element_q": list(row.element_q),
        "beam_i": list(row.beam_i),
        "beam_q": list(row.beam_q),
        "profile_range_m": list(row.profile_range_m),
        "profile_db": list(row.profile_db),
        "range_m_axis": list(row.range_m_axis),
        "velocity_m_s": list(row.velocity_m_s),
        "rd_db": [list(line) for line in row.rd_db],
        "cut_range_index": row.cut_range_index,
        "cut_doppler_index": row.cut_doppler_index,
        "slice_db": list(row.slice_db),
        "threshold_db": row.threshold_db,
        "noise_db": row.noise_db,
        "delay_us": row.delay_us,
        "pattern_az_deg": list(row.pattern_az_deg),
        "pattern_el_deg": list(row.pattern_el_deg),
        "pattern_db": [list(line) for line in row.pattern_db],
    }


@app.get("/api/chain")
def chain(
    theta: float,
    range_m: float,
    speed_m_s: float,
    noise: float,
    k: float = 3.0,
    target_deg: float | None = None,
) -> dict:
    try:
        row = from_chain(theta, range_m, speed_m_s, noise, k, target_deg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "theta_deg": row.theta_deg,
        "target_deg": row.target_deg,
        "peak_deg": row.peak_deg,
        "error_deg": row.error_deg,
        "range_m": row.range_m,
        "delay_us": round(row.delay_us, 4),
        "beat_hz": row.beat_hz,
        "peak_range_compress_m": round(row.peak_range_compress_m, 2),
        "resolution_m": round(row.resolution_m, 3),
        "speed_m_s": row.speed_m_s,
        "phase_deg": row.phase_deg,
        "doppler_hz": row.doppler_hz,
        "rd_peak_range_m": round(row.rd_peak_range_m, 2),
        "rd_peak_velocity_m_s": round(row.rd_peak_velocity_m_s, 2),
        "noise_level": row.noise_level,
        "k": row.k,
        "rd_threshold": round(row.rd_threshold, 4),
        "cut_power": round(row.cut_power, 4),
        "rd_detected": row.rd_detected,
        "detected": row.rd_detected,
        "threshold": round(row.rd_threshold, 4),
        "angle_scan_deg": round(row.angle_scan_deg, 2),
        "angle_estimate_deg": round(row.angle_estimate_deg, 2),
        "angle_error_est_deg": round(row.angle_error_est_deg, 2),
    }
