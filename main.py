"""
InSAR Time Series Chart API
============================

Backend service for visualizing Line-of-Sight (LOS) surface displacement
time series derived from Small Baseline Subset (SBAS) InSAR processing.

The service exposes:
    - GET /getChartData/  : returns LOS displacement time series (JSON)
                             for a given geographic coordinate, aggregated
                             from multiple Sentinel-1 satellite tracks.
    - GET /chart/          : returns an interactive HTML page rendering
                             the time series alongside auxiliary metrics
                             (RMS error, mean velocity, and velocity
                             standard deviation) and basic regression
                             tools (linear and logarithmic trend fitting).

Input data:
    - NetCDF files containing cumulative displacement time series with
      dimensions (time, lat, lon) and a `displacement` variable.
    - GeoTIFF rasters for per-pixel RMS residual, mean LOS velocity, and
      velocity standard deviation, used as auxiliary point metadata.

Configuration:
    All data directory paths are read from environment variables (see
    `.env.example`) to keep the service portable across deployment
    environments. Sensible defaults are provided for local development.
"""

import os

import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from rasterio.transform import rowcol

app = FastAPI(
    title="InSAR Time Series Chart API",
    description=(
        "API for querying and visualizing SBAS-InSAR LOS displacement "
        "time series and derived deformation metrics."
    ),
    version="1.0.0",
)

# CORS is left permissive to allow embedding this service's endpoints
# (e.g. the /chart/ view) inside external WebGIS front ends such as
# TerriaMap. Restrict `allow_origins` in production if the API is
# exposed to untrusted networks.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Configuration: data directories
#
# All paths default to local relative directories so the repository can be
# run out-of-the-box for development/testing. In production, override these
# via environment variables (see .env.example) to point at the actual data
# store and the static assets of the host WebGIS application.
# ---------------------------------------------------------------------------
TERRIA_DIR = os.getenv("TERRIA_DIR", "./static/terria")
DATA_DIR = os.getenv("DATA_DIR", "./data/netcdf_cumulative")
RMS_DIR = os.getenv("RMS_DIR", "./data/rms_residual")
VELOCITY_DIR = os.getenv("VELOCITY_DIR", "./data/velocity")
VSTD_DIR = os.getenv("VSTD_DIR", "./data/velocity_std")

# Serve static assets (favicons, logos) inherited from the host WebGIS
# front end, if present at the configured location.
app.mount(
    "/favicons",
    StaticFiles(directory=os.path.join(TERRIA_DIR, "favicons"), check_dir=False),
    name="favicons",
)
app.mount(
    "/assets",
    StaticFiles(directory=os.path.join(TERRIA_DIR, "assets"), check_dir=False),
    name="assets",
)

# ---------------------------------------------------------------------------
# Dataset registry
#
# Each entry corresponds to one Sentinel-1 acquisition track. Track codes
# follow the convention <relative_orbit><flight_direction>, e.g. "127A"
# denotes relative orbit 127, ascending pass.
# ---------------------------------------------------------------------------
DISPLACEMENT_FILES = [
    "127A_09749_121312.nc",
    "054A_09773_111213.nc",
    "098A_09673_121312.nc",
    "025A_09718_120810.nc",
]

RMS_FILES = [
    "resid_rms127.geo.tif",
    "resid_rms54.geo.tif",
    "resid_rms98.geo.tif",
    "resid_rms25.geo.tif",
]

VELOCITY_FILES = [
    "outfile_127.geo.tif",
    "outfile_54.geo.tif",
    "outfile_98.geo.tif",
    "outfile_25.geo.tif",
]

VSTD_FILES = [
    "vstd127.geo.tif",
    "vstd54.geo.tif",
    "vstd98.geo.tif",
    "vstd25.geo.tif",
]

# Tracks that are subsampled (one sample retained out of every three) when
# building the combined time series, typically because they have a denser
# temporal sampling than the other tracks and would otherwise dominate the
# combined series.
SUBSAMPLED_TRACK_MARKERS = ("127A", "025A")
SUBSAMPLE_STRIDE = 3

# In-memory dataset handles, populated at application startup.
displacement_datasets: list[xr.Dataset] = []
rms_datasets: list[rasterio.DatasetReader] = []
velocity_datasets: list[rasterio.DatasetReader] = []
vstd_datasets: list[rasterio.DatasetReader] = []


@app.on_event("startup")
def load_datasets() -> None:
    """
    Load all displacement (NetCDF) and auxiliary metric (GeoTIFF) datasets
    into memory at service startup.

    Individual load failures are logged and skipped rather than raised, so
    that the service remains available for tracks whose data is present
    even if others are missing.
    """
    for filename in DISPLACEMENT_FILES:
        try:
            dataset = xr.open_dataset(os.path.join(DATA_DIR, filename))
            displacement_datasets.append(dataset)
        except Exception as exc:
            print(f"[startup] Failed to load displacement dataset '{filename}': {exc}")

    for filename in RMS_FILES:
        try:
            raster = rasterio.open(os.path.join(RMS_DIR, filename))
            rms_datasets.append(raster)
        except Exception as exc:
            print(f"[startup] Failed to load RMS raster '{filename}': {exc}")

    for filename in VELOCITY_FILES:
        try:
            raster = rasterio.open(os.path.join(VELOCITY_DIR, filename))
            velocity_datasets.append(raster)
        except Exception as exc:
            print(f"[startup] Failed to load velocity raster '{filename}': {exc}")

    for filename in VSTD_FILES:
        try:
            raster = rasterio.open(os.path.join(VSTD_DIR, filename))
            vstd_datasets.append(raster)
        except Exception as exc:
            print(f"[startup] Failed to load velocity std. raster '{filename}': {exc}")


def sample_raster_value(
    lat: float, lon: float, raster_pool: list[rasterio.DatasetReader]
) -> float | None:
    """
    Sample a scalar value at the given geographic coordinate from the first
    raster in `raster_pool` that yields a valid (non-NaN) reading.

    Rasters are tried in the order provided; this allows a priority fallback
    across tracks when a coordinate falls outside one track's coverage.

    Parameters
    ----------
    lat, lon : float
        Geographic coordinates (WGS84) of the query point.
    raster_pool : list of rasterio.DatasetReader
        Open raster datasets to sample from.

    Returns
    -------
    float or None
        The sampled value rounded to four decimal places, or None if no
        raster in the pool yields a valid value at this location.
    """
    for raster in raster_pool:
        try:
            row, col = rowcol(raster.transform, lon, lat)
            value = raster.read(1)[row, col]
            if not np.isnan(value):
                return round(float(value), 4)
        except Exception:
            continue
    return None


@app.get("/getChartData/", response_class=JSONResponse)
def get_displacement_timeseries(lat: float = Query(...), lon: float = Query(...)):
    """
    Return the combined LOS displacement time series at a given coordinate.

    For each configured Sentinel-1 track, the nearest grid cell to
    (lat, lon) is located and its displacement time series extracted.
    Densely-sampled tracks are subsampled for consistency with sparser
    tracks before all series are merged, sorted chronologically, and
    averaged where timestamps coincide.

    Parameters
    ----------
    lat : float
        Latitude of the query point (WGS84).
    lon : float
        Longitude of the query point (WGS84).

    Returns
    -------
    JSONResponse
        A list of {"x": <unix_timestamp_ms>, "y": <displacement_mm>}
        records sorted by time, or an error payload on failure.
    """
    try:
        combined_records = []

        for track_index, dataset in enumerate(displacement_datasets):
            lat_index = np.abs(dataset.lat - lat).argmin().item()
            lon_index = np.abs(dataset.lon - lon).argmin().item()

            timestamps = pd.to_datetime(dataset.time.values)
            series = dataset.displacement[:, lat_index, lon_index].values
            filename = DISPLACEMENT_FILES[track_index]

            is_subsampled_track = any(
                marker in filename for marker in SUBSAMPLED_TRACK_MARKERS
            )
            step = SUBSAMPLE_STRIDE if is_subsampled_track else 1

            for i in range(0, len(series), step):
                if not np.isnan(series[i]):
                    timestamp_ms = int(timestamps[i].timestamp() * 1000)
                    combined_records.append((timestamp_ms, float(series[i])))

        frame = pd.DataFrame(combined_records, columns=["time", "value"])
        frame = frame.sort_values("time")
        frame = frame.groupby("time").mean().reset_index()

        result = [
            {"x": int(row["time"]), "y": round(row["value"], 4)}
            for _, row in frame.iterrows()
            if not pd.isna(row["time"]) and not pd.isna(row["value"])
        ]
        return JSONResponse(content=result)

    except Exception as exc:
        return JSONResponse(
            content={"status": "error", "message": str(exc)}, status_code=500
        )


@app.get("/chart/", response_class=HTMLResponse)
def render_chart_view(lat: float = Query(...), lon: float = Query(...)):
    """
    Render an interactive HTML dashboard for a given coordinate, combining:

        - Point metadata: RMS residual error, mean LOS velocity, and
          velocity standard deviation, sampled from the auxiliary raster
          layers.
        - A mini reference map (Leaflet) showing the queried location.
        - A time series chart (Chart.js) of LOS displacement, fetched from
          the `/getChartData/` endpoint, with optional linear/logarithmic
          trend fitting and forecast extrapolation.
        - Tools for adding comparison points by clicking the mini map, to
          visually contrast deformation behaviour at nearby locations.

    Parameters
    ----------
    lat : float
        Latitude of the query point (WGS84).
    lon : float
        Longitude of the query point (WGS84).

    Returns
    -------
    HTMLResponse
        A self-contained HTML document (inline CSS/JS) rendering the
        dashboard described above.
    """
    lat_formatted = f"{lat:.6f}"
    lon_formatted = f"{lon:.6f}"

    rms_value = sample_raster_value(lat, lon, rms_datasets)
    velocity_value = sample_raster_value(lat, lon, velocity_datasets)
    vstd_value = sample_raster_value(lat, lon, vstd_datasets)

    metadata_html = f"""
    <div class="metadata-item">
        <div class="metadata-label">Coordinates</div>
        <div class="metadata-value">{lat_formatted}, {lon_formatted}</div>
    </div>
    """

    if rms_value is not None:
        metadata_html += f"""
    <div class="metadata-item">
        <div class="metadata-label">LOS RMS Error</div>
        <div class="metadata-value">{rms_value} mm</div>
    </div>
    """
    if velocity_value is not None:
        metadata_html += f"""
    <div class="metadata-item">
        <div class="metadata-label">LOS Velocity</div>
        <div class="metadata-value">{velocity_value} mm/year</div>
    </div>
    """
    if vstd_value is not None:
        metadata_html += f"""
    <div class="metadata-item">
        <div class="metadata-label">LOS Std of Velocity</div>
        <div class="metadata-value">{vstd_value} mm/year</div>
    </div>
    """

    mini_map_html = f"""
    <div class="map-container">
        <div class="map-title">Point Location</div>
        <div id="mini-map" style="height: 200px;"></div>
        <div class="map-links">
            <a href="https://www.openstreetmap.org/?mlat={lat}&amp;mlon={lon}#map=17/{lat}/{lon}" target="_blank">View Full Map</a>
        </div>
    </div>
    """

    controls_html = """
    <div class="map-container controls-container">
        <div class="map-title">Analysis Tools</div>
        <div class="controls-grid">
            <button class="control-btn" id="log-btn">
                <i class="fas fa-chart-line"></i> Logarithmic Model
            </button>
            <button class="control-btn" id="linear-btn">
                <i class="fas fa-chart-line"></i> Linear Model
            </button>
            <button class="control-btn" id="clear-btn">
                <i class="fas fa-times-circle"></i> Clear Model
            </button>
            <button class="control-btn" id="clear-points-btn">
                <i class="fas fa-map-marker-alt"></i> Clear Points
            </button>
        </div>
        <div id="regression-info"></div>
    </div>
    """

    html = f"""
    <!DOCTYPE html>
    <html lang="en" class="terria">
    <head>
        <base href="/">
        <meta charset="utf-8">
        <meta http-equiv="X-UA-Compatible" content="IE=Edge,chrome=1">
        <meta name="viewport" content="width=device-width, height=device-height, initial-scale=1, maximum-scale=1, minimum-scale=1, user-scalable=no">
        <meta name="description" content="Interactive LOS displacement time series viewer for SBAS-InSAR deformation monitoring">
        <meta name="apple-mobile-web-app-capable" content="yes">

        <!-- Font Awesome (icons) -->
        <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">

        <!-- Favicons served from the host WebGIS front end, if available -->
        <link rel="apple-touch-icon" sizes="57x57" href="/favicons/apple-icon-57x57.png">
        <link rel="apple-touch-icon" sizes="60x60" href="/favicons/apple-icon-60x60.png">
        <link rel="apple-touch-icon" sizes="72x72" href="/favicons/apple-icon-72x72.png">
        <link rel="apple-touch-icon" sizes="76x76" href="/favicons/apple-icon-76x76.png">
        <link rel="apple-touch-icon" sizes="114x114" href="/favicons/apple-icon-114x114.png">
        <link rel="apple-touch-icon" sizes="120x120" href="/favicons/apple-icon-120x120.png">
        <link rel="apple-touch-icon" sizes="144x144" href="/favicons/apple-icon-144x144.png">
        <link rel="apple-touch-icon" sizes="152x152" href="/favicons/apple-icon-152x152.png">
        <link rel="apple-touch-icon" sizes="180x180" href="/favicons/apple-icon-180x180.png">
        <link rel="icon" type="image/png" sizes="192x192" href="/favicons/android-icon-192x192.png">
        <link rel="icon" type="image/png" sizes="96x96" href="/favicons/favicon-96x96.png">
        <link rel="icon" type="image/png" sizes="32x32" href="/favicons/favicon-32x32.png">
        <link rel="icon" type="image/png" sizes="16x16" href="/favicons/favicon-16x16.png">
        <link rel="shortcut icon" href="/favicons/favicon.ico">
        <link rel="manifest" href="/favicons/manifest.json">
        <meta name="msapplication-TileColor" content="#282D32">
        <meta name="msapplication-TileImage" content="/favicons/ms-icon-144x144.png">
        <meta name="theme-color" content="#282D32">

        <!-- Leaflet (interactive reference map) -->
        <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
        <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>

        <title>InSAR LOS Displacement Chart</title>

        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/luxon@3.3.0/build/global/luxon.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/chartjs-adapter-luxon@1.3.1/dist/chartjs-adapter-luxon.umd.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/chartjs-plugin-zoom@2.0.1/dist/chartjs-plugin-zoom.umd.min.js"></script>
        <script src="https://cdn.jsdelivr.net/npm/regression@2.0.1/dist/regression.min.js"></script>
        <style>
            * {{
                box-sizing: border-box;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            }}
            body {{
                margin: 0;
                padding: 20px;
                background-color: #000;
                color: #fff;
                font-family: Arial, sans-serif;
            }}
            .content-wrapper {{
                display: flex;
                flex-wrap: wrap;
                gap: 20px;
                margin-bottom: 20px;
            }}
            .left-panel {{
                flex: 0.6;
                min-width: 220px;
            }}
            .right-panel {{
                flex: 2.4;
                min-width: 500px;
            }}
            .metadata-container {{
                display: flex;
                flex-wrap: wrap;
                gap: 6px;
                background-color: #222;
                padding: 10px;
                border-radius: 6px;
                margin-bottom: 15px;
                box-shadow: 0 4px 8px rgba(0,0,0,0.3);
            }}
            .metadata-item {{
                background: linear-gradient(145deg, #1a1a1a, #2a2a2a);
                border-radius: 6px;
                padding: 6px 10px;
                min-width: 120px;
                flex: 1;
                box-shadow: 0 2px 4px rgba(0,0,0,0.2);
            }}
            .metadata-label {{
                font-size: 11px;
                color: #aaa;
                margin-bottom: 2px;
            }}
            .metadata-value {{
                font-size: 14px;
                font-weight: bold;
                color: #4FC3F7;
            }}
            .map-container {{
                background-color: #222;
                padding: 10px;
                border-radius: 8px;
                box-shadow: 0 4px 8px rgba(0,0,0,0.3);
                margin-bottom: 15px;
            }}
            .controls-container {{
                margin-top: 0;
            }}
            .map-title {{
                font-size: 14px;
                font-weight: bold;
                margin-bottom: 6px;
                color: #fff;
            }}
            .map-links {{
                margin-top: 10px;
                text-align: center;
            }}
            .map-links a {{
                color: #4FC3F7;
                text-decoration: none;
                font-weight: bold;
            }}
            .map-links a:hover {{
                text-decoration: underline;
            }}
            .controls-grid {{
                display: grid;
                grid-template-columns: repeat(2, 1fr);
                gap: 10px;
                margin-top: 8px;
            }}
            .control-btn {{
                background: linear-gradient(145deg, #1A43BF, #0D2C75);
                color: white;
                border: none;
                padding: 12px 8px;
                border-radius: 8px;
                cursor: pointer;
                font-size: 14px;
                font-weight: 600;
                transition: all 0.3s;
                box-shadow: 0 4px 6px rgba(0,0,0,0.3);
                display: flex;
                flex-direction: column;
                align-items: center;
                justify-content: center;
                text-align: center;
                height: 100%;
            }}
            .control-btn i {{
                font-size: 18px;
                margin-bottom: 5px;
            }}
            .control-btn:hover {{
                background: linear-gradient(145deg, #4FC3F7, #1A43BF);
                transform: translateY(-3px);
                box-shadow: 0 6px 8px rgba(0,0,0,0.4);
            }}
            /* Active-state highlight for the currently applied regression model */
            .control-btn.active-model {{
                background: linear-gradient(145deg, #4FC3F7, #1A43BF);
                box-shadow:
                    0 0 15px rgba(79, 195, 247, 0.8),
                    inset 0 0 10px rgba(255, 255, 255, 0.5);
                position: relative;
                overflow: hidden;
            }}
            .control-btn.active-model::after {{
                content: '';
                position: absolute;
                top: -50%;
                left: -50%;
                width: 200%;
                height: 200%;
                background: linear-gradient(
                    to right,
                    rgba(255, 255, 255, 0) 0%,
                    rgba(255, 255, 255, 0.3) 50%,
                    rgba(255, 255, 255, 0) 100%
                );
                transform: rotate(30deg);
                animation: shine 3s infinite;
            }}
            @keyframes shine {{
                0% {{ transform: rotate(30deg) translateX(-100%); }}
                100% {{ transform: rotate(30deg) translateX(100%); }}
            }}
            #regression-info {{
                margin-top: 10px;
                padding: 10px;
                background: rgba(0,0,0,0.3);
                border-radius: 8px;
                font-size: 14px;
                text-align: center;
                font-weight: 600;
            }}
            .chart-container {{
                width: 100%;
                aspect-ratio: 16 / 9;
                margin: auto;
                position: relative;
            }}
            canvas {{
                width: 100% !important;
                height: 100% !important;
            }}
            #earth-loader {{
                position: absolute;
                top: 30%;
                left: 50%;
                transform: translate(-50%, -50%);
                display: flex;
                flex-direction: column;
                align-items: center;
                z-index: 10;
            }}
            .earth {{
                width: 80px;
                height: 80px;
                border-radius: 50%;
                background:
                    radial-gradient(circle at 30% 30%, #4FC3F7, #1A43BF 70%),
                    linear-gradient(to bottom, rgba(0,0,0,0) 0%, rgba(0,0,0,0.1) 100%);
                position: relative;
                overflow: hidden;
                box-shadow:
                    inset 0 0 20px rgba(0,0,0,0.8),
                    0 0 30px rgba(79, 195, 247, 0.6);
                animation: rotateEarth 15s infinite linear;
            }}
            .earth::before {{
                content: '';
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                background:
                    radial-gradient(circle at 20% 20%, rgba(0,100,0,0.3) 0%, rgba(0,100,0,0) 25%),
                    radial-gradient(circle at 80% 40%, rgba(139,69,19,0.3) 0%, rgba(139,69,19,0) 25%),
                    radial-gradient(circle at 40% 70%, rgba(0,100,0,0.3) 0%, rgba(0,100,0,0) 25%);
                border-radius: 50%;
            }}
            .earth::after {{
                content: '';
                position: absolute;
                width: 200%;
                height: 100%;
                background: radial-gradient(circle at center, rgba(255,255,255,0.5) 0%, rgba(255,255,255,0) 60%);
                top: 0;
                left: -50%;
                animation: shine 5s infinite;
            }}
            @keyframes rotateEarth {{
                0% {{ transform: rotate(0deg); }}
                100% {{ transform: rotate(360deg); }}
            }}
            @keyframes shine {{
                0% {{ transform: translateX(-100%) rotate(30deg); opacity: 0.3; }}
                50% {{ transform: translateX(100%) rotate(30deg); opacity: 0.8; }}
                100% {{ transform: translateX(100%) rotate(30deg); opacity: 0.3; }}
            }}
            .loading-text {{
                color: #4FC3F7;
                font-size: 15px;
                margin-top: 15px;
                text-align: center;
                font-weight: bold;
            }}
            .logo-kanan-atas {{
                position: absolute;
                top: 20px;
                right: 20px;
                width: 400px;
                height: auto;
                z-index: 20;
                opacity: 0.95;
            }}
            .chart-controls {{
                position: absolute;
                top: 15px;
                left: 15px;
                background: rgba(0, 0, 0, 0.7);
                padding: 10px;
                border-radius: 5px;
                z-index: 100;
                max-width: 50%;
            }}
            .map-marker-info {{
                background: rgba(0, 0, 0, 0.8);
                color: white;
                padding: 5px;
                border-radius: 3px;
                font-size: 12px;
                margin-top: 5px;
            }}
            .point-loader {{
                position: absolute;
                top: 50%;
                left: 50%;
                transform: translate(-50%, -50%);
                display: none;
                flex-direction: column;
                align-items: center;
                z-index: 1000;
                background: rgba(0,0,0,0.8);
                padding: 20px;
                border-radius: 10px;
                box-shadow: 0 0 20px rgba(79, 195, 247, 0.5);
            }}
            .point-loader .earth {{
                width: 40px;
                height: 40px;
                box-shadow: inset 0 0 10px rgba(0,0,0,0.8), 0 0 15px rgba(79, 195, 247, 0.6);
            }}
            .point-loader .loading-text {{
                font-size: 12px;
                margin-top: 10px;
            }}
            .notification {{
                position: fixed;
                top: 20px;
                left: 50%;
                transform: translateX(-50%);
                background-color: #ff5252;
                color: white;
                padding: 10px 20px;
                border-radius: 5px;
                box-shadow: 0 4px 8px rgba(0,0,0,0.3);
                z-index: 2000;
                display: none;
                font-weight: bold;
            }}
            @media (max-width: 768px) {{
                .content-wrapper {{
                    flex-direction: column;
                }}
                .left-panel, .right-panel {{
                    min-width: 100%;
                }}
                .logo-kanan-atas {{
                    width: 200px;
                }}
                .controls-grid {{
                    grid-template-columns: 1fr;
                }}
                .chart-controls {{
                    max-width: 70%;
                }}
            }}
        </style>
    </head>
    <body>
        <img src="/assets/logo.png" alt="Institution logo" class="logo-kanan-atas">

        <!-- Notification banner for the comparison-point limit -->
        <div id="max-point-notification" class="notification">
            Maximum of 2 comparison points reached!
        </div>

        <div class="content-wrapper">
            <div class="left-panel">
                <div class="metadata-container">
                    {metadata_html}
                </div>
                {mini_map_html}
                {controls_html}
            </div>

            <div class="right-panel">
                <div class="chart-container">
                    <div id="earth-loader">
                        <div class="earth"></div>
                        <div class="loading-text">Loading LOS displacement data...</div>
                    </div>
                    <canvas id="chartCanvas" style="display:none;"></canvas>
                </div>
            </div>
        </div>

        <div id="point-loader" class="point-loader">
            <div class="earth"></div>
            <div class="loading-text">Loading comparison point data...</div>
        </div>

        <script>
            // ---------------------------------------------------------------
            // Client-side state
            // ---------------------------------------------------------------
            let mainChart = null;
            let regressionPoints = null;
            let comparisonPoints = [];
            const maxComparisonPoints = 2;
            const comparisonColors = ['#FF6384', '#36A2EB', '#4BC0C0'];
            const predictionEndDate = new Date('2026-12-31').getTime();

            // Reference map showing the main query point
            const miniMap = L.map('mini-map').setView([{lat}, {lon}], 13);
            L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{
                attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            }}).addTo(miniMap);

            const mainMarker = L.marker([{lat}, {lon}]).addTo(miniMap)
                .bindPopup('Main Point<br>Lat: {lat_formatted}<br>Lon: {lon_formatted}')
                .openPopup();

            function showPointLoader() {{
                document.getElementById('point-loader').style.display = 'flex';
            }}

            function hidePointLoader() {{
                document.getElementById('point-loader').style.display = 'none';
            }}

            function showDataMissingWarning() {{
                alert("Warning: no displacement data available for the selected point.");
            }}

            function showMaxPointsNotification() {{
                const notification = document.getElementById('max-point-notification');
                notification.style.display = 'block';
                setTimeout(() => {{
                    notification.style.display = 'none';
                }}, 3000);
            }}

            // Add an additional point to the mini map for visual comparison
            // against the main query location, and fetch its time series.
            function addComparisonPoint(lat, lon) {{
                if (comparisonPoints.length >= maxComparisonPoints) {{
                    showMaxPointsNotification();
                    return;
                }}

                showPointLoader();

                const color = comparisonColors[comparisonPoints.length];
                const marker = L.marker([lat, lon], {{
                    icon: L.divIcon({{
                        className: 'custom-div-icon',
                        html: `<div style="background-color:${{color}}; width: 12px; height: 12px; border-radius: 50%; border: 2px solid white;"></div>`,
                        iconSize: [12, 12]
                    }})
                }}).addTo(miniMap);

                const pointLabel = `Comparison Point ${{comparisonPoints.length + 1}}`;
                marker.bindPopup(`${{pointLabel}}<br>Lat: ${{lat.toFixed(6)}}<br>Lon: ${{lon.toFixed(6)}}`).openPopup();

                comparisonPoints.push({{ lat, lon, marker, color, label: pointLabel }});

                fetchComparisonSeries(lat, lon, color);
            }}

            function clearComparisonPoints() {{
                comparisonPoints.forEach(point => {{
                    miniMap.removeLayer(point.marker);
                }});
                comparisonPoints = [];

                if (mainChart) {{
                    mainChart.data.datasets = mainChart.data.datasets.filter(ds =>
                        !ds.label.includes('Comparison')
                    );
                    mainChart.update();
                }}
            }}

            function fetchComparisonSeries(lat, lon, color) {{
                fetch(`/getChartData/?lat=${{lat}}&lon=${{lon}}`)
                    .then(response => {{
                        if (!response.ok) {{
                            throw new Error('Network response was not ok');
                        }}
                        return response.json();
                    }})
                    .then(data => {{
                        hidePointLoader();
                        if (data.length === 0) {{
                            showDataMissingWarning();
                            const lastPoint = comparisonPoints.pop();
                            if (lastPoint) {{
                                miniMap.removeLayer(lastPoint.marker);
                            }}
                        }} else {{
                            addComparisonDataset(data, color);
                        }}
                    }})
                    .catch(err => {{
                        hidePointLoader();
                        console.error('Error fetching comparison data:', err);
                        const lastPoint = comparisonPoints.pop();
                        if (lastPoint) {{
                            miniMap.removeLayer(lastPoint.marker);
                        }}
                        alert('Failed to load data for this point. Please try another location.');
                    }});
            }}

            function addComparisonDataset(data, color) {{
                if (!mainChart) return;

                const formattedData = data.map(item => ({{ x: item.x, y: item.y }}));

                mainChart.data.datasets.push({{
                    label: `LOS Displacement (Comparison)`,
                    data: formattedData,
                    borderColor: color,
                    pointBackgroundColor: color,
                    pointRadius: 3,
                    borderWidth: 1.5,
                    tension: 0.3,
                    fill: false
                }});

                mainChart.update();
            }}

            // -----------------------------------------------------------
            // Trend fitting
            //
            // Both regressions normalize the independent variable (time,
            // expressed as Unix milliseconds) prior to fitting, to avoid
            // numerical overflow from the large raw timestamp magnitudes.
            // -----------------------------------------------------------
            function fitLinearTrend(data) {{
                if (data.length < 2) return null;

                const xValues = data.map(p => p.x);
                const yValues = data.map(p => p.y);
                const minX = Math.min(...xValues);
                const maxX = Math.max(...xValues);
                const rangeX = maxX - minX || 1;

                const xNorm = xValues.map(x => (x - minX) / rangeX);

                let sumX = 0, sumY = 0, sumXY = 0, sumX2 = 0;
                for (let i = 0; i < xNorm.length; i++) {{
                    sumX += xNorm[i];
                    sumY += yValues[i];
                    sumXY += xNorm[i] * yValues[i];
                    sumX2 += xNorm[i] * xNorm[i];
                }}

                const n = xNorm.length;
                const slope = (n * sumXY - sumX * sumY) / (n * sumX2 - sumX * sumX);
                const intercept = (sumY - slope * sumX) / n;

                return {{
                    equation: [intercept, slope],
                    predict: function(x) {{
                        const xn = (x - minX) / rangeX;
                        return intercept + slope * xn;
                    }},
                    points: data,
                    string: `y = ${{slope.toFixed(4)}} * x + ${{intercept.toFixed(4)}}`,
                    type: 'linear'
                }};
            }}

            function fitLogarithmicTrend(data) {{
                if (data.length < 2) return null;

                const xValues = data.map(p => p.x);
                const yValues = data.map(p => p.y);
                const minX = Math.min(...xValues);
                const maxX = Math.max(...xValues);
                const rangeX = maxX - minX || 1;

                // Add 1 before taking the logarithm to avoid log(0) at x = minX.
                const xLog = xValues.map(x => Math.log((x - minX) / rangeX + 1));

                let sumX = 0, sumY = 0, sumXY = 0, sumX2 = 0;
                for (let i = 0; i < xLog.length; i++) {{
                    sumX += xLog[i];
                    sumY += yValues[i];
                    sumXY += xLog[i] * yValues[i];
                    sumX2 += xLog[i] * xLog[i];
                }}

                const n = xLog.length;
                const slope = (n * sumXY - sumX * sumY) / (n * sumX2 - sumX * sumX);
                const intercept = (sumY - slope * sumX) / n;

                return {{
                    equation: [intercept, slope],
                    predict: function(x) {{
                        const xNorm = (x - minX) / rangeX;
                        const xLogVal = Math.log(xNorm + 1);
                        return intercept + slope * xLogVal;
                    }},
                    points: data,
                    string: `y = ${{slope.toFixed(4)}} * ln(x) + ${{intercept.toFixed(4)}}`,
                    type: 'logarithmic'
                }};
            }}

            // Coefficient of determination (R²) for the fitted trend against
            // the original observed series.
            function calculateRSquared(originalData, regressionData) {{
                if (originalData.length < 2) {{
                    return 0;
                }}

                const meanY = originalData.reduce((sum, point) => sum + point.y, 0) / originalData.length;

                let ssTotal = 0;
                let ssResidual = 0;

                for (const point of originalData) {{
                    ssTotal += Math.pow(point.y - meanY, 2);
                    const predictedY = regressionData.predict(point.x);
                    ssResidual += Math.pow(point.y - predictedY, 2);
                }}

                if (ssTotal === 0) {{
                    return originalData[0].y === 0 ? 0 : 1;
                }}

                const rSquared = 1 - (ssResidual / ssTotal);
                return Math.max(0, Math.min(1, rSquared));
            }}

            // Extrapolate the fitted trend beyond the last observation, up
            // to `predictionEnd`, sampled at a 3-month interval.
            function createForecastSeries(regressionData, originalData, predictionEnd) {{
                if (originalData.length === 0) return [];

                const sortedData = [...originalData].sort((a, b) => a.x - b.x);
                const lastDataPoint = sortedData[sortedData.length - 1];

                if (lastDataPoint.x >= predictionEnd) return [];

                const threeMonthsMs = 3 * 30 * 24 * 60 * 60 * 1000;
                const forecast = [];
                let currentTime = lastDataPoint.x + threeMonthsMs;

                while (currentTime <= predictionEnd) {{
                    forecast.push({{ x: currentTime, y: regressionData.predict(currentTime) }});
                    currentTime += threeMonthsMs;
                }}

                return forecast;
            }}

            function applyRegression(regressionData, type) {{
                if (!mainChart || !regressionData) return;

                // Remove any previously plotted regression/forecast series.
                mainChart.data.datasets = mainChart.data.datasets.filter(ds =>
                    !ds.id || (!ds.id.includes('-regression') && !ds.id.includes('-prediction'))
                );

                document.getElementById('log-btn').classList.remove('active-model');
                document.getElementById('linear-btn').classList.remove('active-model');

                const originalPoints = mainChart.data.datasets[0].data;
                const r2 = calculateRSquared(originalPoints, regressionData);

                const styles = {{
                    logarithmic: {{
                        color: '#FFA726',
                        pointColor: '#FFA726',
                        gradientStart: 'rgba(255, 167, 38, 0.7)',
                        gradientEnd: 'rgba(255, 167, 38, 0.1)',
                        label: 'Logarithmic'
                    }},
                    linear: {{
                        color: '#FF5252',
                        pointColor: '#FF5252',
                        gradientStart: 'rgba(255, 82, 82, 0.7)',
                        gradientEnd: 'rgba(255, 82, 82, 0.1)',
                        label: 'Linear'
                    }}
                }};
                const style = styles[type];

                document.getElementById('regression-info').innerHTML = `
                    <div style="color:${{style.color}}; font-weight:bold; margin-bottom:5px;">
                        ${{style.label.toUpperCase()}} MODEL
                    </div>
                    <div style="color:${{style.color}};">R\u00b2 = ${{r2.toFixed(4)}}</div>
                    <div style="color:${{style.color}}; font-size:12px;">Forecast through 2026</div>
                `;

                const fittedPoints = originalPoints.map(point => ({{
                    x: point.x,
                    y: regressionData.predict(point.x)
                }}));

                const regressionDataset = {{
                    id: `${{type}}-regression`,
                    label: `${{style.label}} Regression`,
                    data: fittedPoints,
                    borderColor: style.color,
                    pointBackgroundColor: style.pointColor,
                    pointRadius: 6,
                    pointHoverRadius: 8,
                    pointHitRadius: 12,
                    borderWidth: 3,
                    borderDash: type === 'linear' ? [] : [5, 5],
                    fill: false,
                    tension: 0,
                    pointStyle: 'rectRot',
                    pointBorderColor: '#FFFFFF',
                    pointBorderWidth: 2
                }};

                mainChart.data.datasets.push(regressionDataset);

                const forecastSeries = createForecastSeries(regressionData, originalPoints, predictionEndDate);
                if (forecastSeries.length > 0) {{
                    mainChart.data.datasets.push({{
                        id: `${{type}}-prediction`,
                        label: `${{style.label}} Prediction`,
                        data: forecastSeries,
                        borderColor: style.color,
                        pointBackgroundColor: style.pointColor,
                        pointRadius: 5,
                        pointHoverRadius: 8,
                        pointHitRadius: 15,
                        borderWidth: 2,
                        borderDash: [5, 5],
                        fill: false,
                        tension: 0,
                        pointStyle: 'triangle'
                    }});
                }}

                regressionPoints = regressionDataset;
                mainChart.update();

                document.getElementById(`${{type}}-btn`).classList.add('active-model');
            }}

            function clearRegression() {{
                if (!mainChart) return;

                mainChart.data.datasets = mainChart.data.datasets.filter(
                    ds => !ds.id || (!ds.id.includes('-regression') && !ds.id.includes('-prediction'))
                );

                regressionPoints = null;
                document.getElementById('regression-info').innerHTML = '';

                document.getElementById('log-btn').classList.remove('active-model');
                document.getElementById('linear-btn').classList.remove('active-model');

                mainChart.update();
            }}

            // ---------------------------------------------------------------
            // Initial chart load
            // ---------------------------------------------------------------
            fetch(`/getChartData/?lat={lat}&lon={lon}`)
                .then(response => {{
                    if (!response.ok) {{
                        throw new Error('Network response was not ok');
                    }}
                    return response.json();
                }})
                .then(data => {{
                    document.getElementById('earth-loader').style.display = 'none';
                    const canvas = document.getElementById('chartCanvas');
                    canvas.style.display = 'block';

                    const ctx = canvas.getContext('2d');
                    const formattedData = data.map(item => ({{ x: item.x, y: item.y }}));
                    const originalData = [...formattedData];

                    mainChart = new Chart(ctx, {{
                        type: 'line',
                        data: {{
                            datasets: [{{
                                label: 'LOS Displacement (mm)',
                                data: formattedData,
                                borderColor: '#1A43BF',
                                pointBackgroundColor: '#1A43BF',
                                pointRadius: 4,
                                pointHoverRadius: 6,
                                borderWidth: 2,
                                tension: 0.3,
                                fill: false
                            }}]
                        }},
                        options: {{
                            responsive: true,
                            maintainAspectRatio: true,
                            aspectRatio: 16 / 9,
                            layout: {{
                                padding: {{ top: 40 }}
                            }},
                            plugins: {{
                                legend: {{
                                    position: 'top',
                                    align: 'start',
                                    labels: {{
                                        color: '#fff',
                                        boxWidth: 15,
                                        padding: 15,
                                        font: {{ size: 12, weight: 'bold' }}
                                    }}
                                }},
                                tooltip: {{
                                    callbacks: {{
                                        label: function(context) {{
                                            if (context.dataset.label.includes('Regression')) {{
                                                return "Predicted Displacement: " + context.parsed.y.toFixed(4) + " mm";
                                            }} else if (context.dataset.label.includes('Prediction')) {{
                                                return "Forecast Displacement: " + context.parsed.y.toFixed(4) + " mm";
                                            }}
                                            return "LOS Displacement: " + context.parsed.y + " mm";
                                        }},
                                        title: function(context) {{
                                            const date = new Date(context[0].parsed.x);
                                            if (isNaN(date)) {{
                                                return "Invalid Date";
                                            }}
                                            return luxon.DateTime.fromMillis(context[0].parsed.x).toFormat('dd MMMM yyyy');
                                        }}
                                    }}
                                }},
                                zoom: {{
                                    pan: {{ enabled: true, mode: 'x' }},
                                    zoom: {{
                                        wheel: {{ enabled: true }},
                                        pinch: {{ enabled: true }},
                                        mode: 'x'
                                    }}
                                }}
                            }},
                            scales: {{
                                x: {{
                                    type: 'time',
                                    time: {{ unit: 'year', tooltipFormat: 'dd MMMM yyyy' }},
                                    min: '2019-01-01',
                                    max: '2026-12-31',
                                    ticks: {{
                                        color: '#fff',
                                        autoSkip: false,
                                        maxRotation: 0,
                                        callback: function(val) {{
                                            return luxon.DateTime.fromMillis(val).toFormat("yyyy");
                                        }}
                                    }},
                                    title: {{ display: true, text: 'Time', color: '#fff' }},
                                    grid: {{ color: 'rgba(255,255,255,0.1)' }}
                                }},
                                y: {{
                                    title: {{ display: true, text: 'LOS Displacement (mm)', color: '#fff' }},
                                    ticks: {{ color: '#fff' }},
                                    grid: {{ color: 'rgba(255,255,255,0.1)' }}
                                }}
                            }},
                            animation: {{ duration: 2000, easing: 'easeOutQuart' }}
                        }}
                    }});

                    document.getElementById('log-btn').addEventListener('click', () => {{
                        const regressionData = fitLogarithmicTrend(originalData);
                        if (regressionData) {{
                            applyRegression(regressionData, 'logarithmic');
                        }}
                    }});

                    document.getElementById('linear-btn').addEventListener('click', () => {{
                        const regressionData = fitLinearTrend(originalData);
                        if (regressionData) {{
                            applyRegression(regressionData, 'linear');
                        }}
                    }});

                    document.getElementById('clear-btn').addEventListener('click', () => {{
                        clearRegression();
                    }});

                    document.getElementById('clear-points-btn').addEventListener('click', () => {{
                        clearComparisonPoints();
                    }});

                    miniMap.on('click', function(e) {{
                        addComparisonPoint(e.latlng.lat, e.latlng.lng);
                    }});
                }})
                .catch(err => {{
                    document.getElementById('earth-loader').innerHTML =
                        '<p style="color:red;">Error loading chart: ' + err.message + '</p>';
                    console.error(err);
                }});
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html)
