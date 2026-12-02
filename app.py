"""本地页面：拖动指向角，查看 16 个阵元的相位和方向图。

在这个目录运行：

    uvicorn app:app --reload

然后打开 http://127.0.0.1:8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from beam.pattern import cut, element_weights
from beam.phase import from_angle
from beam.plane import from_plane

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
def plane(az: float, el: float) -> dict:
    try:
        grid = from_plane(az, el)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "az_deg": grid.az_deg,
        "el_deg": grid.el_deg,
        "delta_az_deg": grid.delta_az_deg,
        "delta_el_deg": grid.delta_el_deg,
        "ideal_deg": [[round(value, 2) for value in row] for row in grid.ideal_deg],
        "code": [list(row) for row in grid.code],
        "quant_deg": [[round(value, 2) for value in row] for row in grid.quant_deg],
    }
