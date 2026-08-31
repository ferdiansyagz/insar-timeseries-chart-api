# InSAR Time Series Chart API

A backend service for visualizing Line-of-Sight (LOS) surface displacement time series derived from Small Baseline Subset (SBAS) InSAR processing. The service reads pre-processed NetCDF cumulative displacement stacks and auxiliary GeoTIFF metric rasters, and exposes both a JSON data endpoint and an interactive HTML dashboard for point-based time series inspection.

Built with **FastAPI**, **xarray**, and **rasterio** on the backend, and **Chart.js** / **Leaflet** on the frontend.

## Features

- **Point-based time series query** — retrieve the LOS displacement history at any coordinate, aggregated across multiple Sentinel-1 acquisition tracks (ascending/descending).
- **Auxiliary point metadata** — RMS residual error, mean LOS velocity, and velocity standard deviation, sampled from GeoTIFF rasters at the query location.
- **Interactive chart dashboard** — a self-contained HTML view combining the time series chart, a reference map, and analysis tools.
- **Trend fitting** — linear and logarithmic regression fitted to the observed series, with the coefficient of determination (R²) reported and a forecast extrapolated through the end of 2026.
- **Multi-point comparison** — click anywhere on the reference map to overlay a second and third time series for visual comparison against the main query point.

## Screenshots

**Single-point time series**
Displacement history at a query point, along with its RMS error, mean velocity, and velocity standard deviation.

![Single point time series](assets/images/chart-single-point.png)

**Multi-point comparison**
A second point added by clicking the reference map, overlaid on the same chart for direct visual comparison of deformation behavior between locations.

![Comparison between two points](assets/images/chart-comparison-points.png)

**Linear trend fitting and forecast**
A linear regression fitted to the observed series (R² = 0.98 in this example), with a forecast extrapolated through 2026.

![Linear regression and forecast](assets/images/chart-linear-regression.png)

## API Endpoints

### `GET /getChartData/`

Returns the combined LOS displacement time series at a given coordinate.

**Query parameters**

| Parameter | Type  | Description        |
|-----------|-------|---------------------|
| `lat`     | float | Latitude (WGS84)   |
| `lon`     | float | Longitude (WGS84)  |

**Example**
```
GET /getChartData/?lat=-7.275721&lon=112.721180
```

**Response**
```json
[
  { "x": 1546300800000, "y": -2.1043 },
  { "x": 1546992000000, "y": -1.8765 }
]
```
`x` is a Unix timestamp in milliseconds; `y` is the LOS displacement in millimeters.

### `GET /chart/`

Returns a full interactive HTML dashboard for the given coordinate (metadata panel, reference map, time series chart, and analysis tools).

**Example**
```
GET /chart/?lat=-7.275721&lon=112.721180
```

## Input Data

| Data type              | Format  | Description                                                        |
|-------------------------|---------|----------------------------------------------------------------------|
| Cumulative displacement | NetCDF  | Dimensions `(time, lat, lon)`, variable `displacement` (mm)         |
| RMS residual error       | GeoTIFF | Per-pixel residual RMS from the SBAS inversion (mm)                 |
| Mean LOS velocity        | GeoTIFF | Per-pixel mean LOS velocity (mm/year)                                |
| Velocity standard deviation | GeoTIFF | Per-pixel uncertainty of the estimated velocity (mm/year)       |

Each dataset corresponds to one Sentinel-1 acquisition track (e.g. relative orbit 127, ascending pass). Multiple tracks are combined into a single time series per query point.

## Configuration

Data directory paths are read from environment variables, allowing the service to run against different data stores without code changes. Copy `.env.example` to `.env` and adjust the paths:

```bash
cp .env.example .env
```

| Variable        | Description                                             |
|------------------|----------------------------------------------------------|
| `TERRIA_DIR`     | Path to the host WebGIS front end's static assets (favicons, logo) |
| `DATA_DIR`       | Path to the NetCDF cumulative displacement files          |
| `RMS_DIR`        | Path to the RMS residual GeoTIFF files                     |
| `VELOCITY_DIR`   | Path to the mean velocity GeoTIFF files                    |
| `VSTD_DIR`       | Path to the velocity standard deviation GeoTIFF files      |

If unset, all paths default to relative `./data/...` directories for local development.

## Installation & Usage

```bash
# Clone the repository
git clone https://github.com/<username>/insar-timeseries-chart-api.git
cd insar-timeseries-chart-api

# Install dependencies
pip install -r requirements.txt

# Configure data paths
cp .env.example .env
# edit .env with the actual paths to your data

# Run the service
uvicorn main:app --host 0.0.0.0 --port 4001
```

The API will be available at `http://localhost:4001`, with interactive documentation at `http://localhost:4001/docs`.

## Tech Stack

- **Backend**: FastAPI, xarray, rasterio, pandas, NumPy
- **Frontend**: Chart.js, Leaflet, Luxon
- **Data formats**: NetCDF (displacement time series), GeoTIFF (auxiliary rasters)

## License

MIT License — see [LICENSE](LICENSE) for details.
