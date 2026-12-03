"""本地页面：拖动指向角，查看 16 个阵元的相位和方向图。

在这个目录运行：

    uvicorn app:app --reload

然后打开 http://127.0.0.1:8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from beam.chain import from_chain
from beam.cfar import from_cfar
from beam.echo import from_range
from beam.pattern import cut, element_weights
from beam.phase import from_angle
from beam.plane import cut_plane, from_plane, plane_weights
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


@app.get("/speed")
def speed_page() -> FileResponse:
    return FileResponse(_WEB / "speed.html")


@app.get("/cfar")
def cfar_page() -> FileResponse:
    return FileResponse(_WEB / "cfar.html")


@app.get("/chain")
def chain_page() -> FileResponse:
    return FileResponse(_WEB / "chain.html")


@app.get("/api/beam")
def beam(theta: float, end: float = 1.0) -> dict:
    try:
        row = from_angle(theta)
        amplitudes = element_weights(end)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    pattern = cut(row.code, row.commanded_deg, amplitudes)
    return {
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
def cfar(noise: float, k: float = 3.0, target: float = 3.0) -> dict:
    try:
        row = from_cfar(noise, k, target)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "noise_level": row.noise_level,
        "k": row.k,
        "target": row.target,
        "cut_index": row.cut_index,
        "power": [round(value, 3) for value in row.power],
        "noise_est": round(row.noise_est, 4),
        "threshold": round(row.threshold, 4),
        "detected": row.detected,
    }


@app.get("/api/chain")
def chain(
    theta: float,
    range_m: float,
    speed_m_s: float,
    noise: float,
    k: float = 3.0,
    target: float = 3.0,
) -> dict:
    try:
        row = from_chain(theta, range_m, speed_m_s, noise, k, target)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "theta_deg": row.theta_deg,
        "peak_deg": row.peak_deg,
        "error_deg": row.error_deg,
        "range_m": row.range_m,
        "delay_us": round(row.delay_us, 4),
        "beat_hz": row.beat_hz,
        "speed_m_s": row.speed_m_s,
        "phase_deg": row.phase_deg,
        "doppler_hz": row.doppler_hz,
        "detected": row.detected,
        "threshold": round(row.threshold, 4),
        "cut_power": round(row.cut_power, 4),
    }
