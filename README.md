# InSAR Time Series Chart API

A backend service for the visualization and interactive analysis of Line-of-Sight (LOS) surface displacement time series derived from Small Baseline Subset (SBAS) Interferometric Synthetic Aperture Radar (InSAR) processing. The service ingests pre-processed NetCDF cumulative displacement stacks together with auxiliary GeoTIFF metric rasters, and exposes both a programmatic JSON endpoint and a self-contained interactive HTML dashboard for point-based time series inspection.

This service is designed to integrate as an embeddable chart component within [TerriaJS](https://terria.io/)-based WebGIS front ends — such as the [peta.its.ac.id](https://peta.its.ac.id) platform — by inheriting the host application's static branding assets (favicons and logo) and rendering as a linked popup view from the map interface.

The backend is implemented in **FastAPI**, with **xarray** and **rasterio** handling NetCDF and GeoTIFF data access respectively. The frontend visualization layer is composed of **Chart.js** for charting and **Leaflet** for the auxiliary reference map.

## Features

- **Point-based time series retrieval** — extraction of the LOS displacement history at an arbitrary geographic coordinate, aggregated across multiple Sentinel-1 acquisition tracks of differing viewing geometry (ascending and descending passes).
- **Auxiliary deformation metrics** — RMS residual error, mean LOS velocity, and velocity standard deviation, each sampled from their respective GeoTIFF raster layer at the queried location.
- **Interactive analytical dashboard** — a self-contained HTML view integrating the time series chart, a georeferenced reference map, and a set of analysis tools.
- **Trend fitting and forecasting** — linear and logarithmic regression models fitted to the observed displacement series, reported with the coefficient of determination (R²) and extrapolated as a forecast through the end of 2026.
- **Multi-point comparative analysis** — additional query points may be selected interactively on the reference map, overlaying their respective time series for direct visual comparison of deformation behavior between locations.

## Illustrative Results

**Single-point displacement time series.**
Displacement history at a queried location, accompanied by its associated RMS residual error, mean LOS velocity, and velocity standard deviation.

![Single point time series](assets/images/chart-single-point.png)

**Comparative analysis between two points.**
A second point selected interactively on the reference map, with its time series overlaid for direct comparison of deformation behavior against the primary query location.

![Comparison between two points](assets/images/chart-comparison-points.png)

**Linear trend fitting with forecast extrapolation.**
A linear regression fitted to the observed displacement series (R² = 0.98 in this example), with the resulting trend extrapolated as a forecast through 2026.

![Linear regression and forecast](assets/images/chart-linear-regression.png)

## API Reference

### `GET /getChartData/`

Returns the combined LOS displacement time series at a given geographic coordinate.

**Query parameters**

| Parameter | Type  | Description         |
|-----------|-------|-----------------------|
| `lat`     | float | Latitude, in WGS84    |
| `lon`     | float | Longitude, in WGS84   |

**Example request**
```
GET /getChartData/?lat=-7.275721&lon=112.721180
```

**Example response**
```json
[
  { "x": 1546300800000, "y": -2.1043 },
  { "x": 1546992000000, "y": -1.8765 }
]
```
The field `x` denotes a Unix timestamp in milliseconds, and `y` denotes the LOS displacement in millimeters.

### `GET /chart/`

Returns a complete interactive HTML dashboard for the given coordinate, comprising the metadata panel, reference map, time series chart, and analysis tools described above.

**Example request**
```
GET /chart/?lat=-7.275721&lon=112.721180
```

## Input Data Specification

| Data type                    | Format  | Description                                                          |
|-------------------------------|---------|-------------------------------------------------------------------------|
| Cumulative displacement        | NetCDF  | Dimensions `(time, lat, lon)`; variable `displacement`, in millimeters |
| RMS residual error              | GeoTIFF | Per-pixel residual RMS from the SBAS inversion, in millimeters        |
| Mean LOS velocity                | GeoTIFF | Per-pixel mean LOS velocity, in millimeters per year                   |
| Velocity standard deviation      | GeoTIFF | Per-pixel uncertainty of the estimated velocity, in millimeters per year |

Each dataset corresponds to a single Sentinel-1 acquisition track (identified by relative orbit number and flight direction, e.g. orbit 127, ascending). Time series from multiple tracks are combined into a single aggregated series per query point.

## Configuration

Data directory paths are supplied via environment variables, allowing the service to be deployed against different data stores without modification of the source code. Copy `.env.example` to `.env` and adjust the paths accordingly:

```bash
cp .env.example .env
```

| Variable        | Description                                                              |
|------------------|-----------------------------------------------------------------------------|
| `TERRIA_DIR`     | Path to the TerriaMap installation's static assets (favicons and logo)    |
| `DATA_DIR`       | Path to the directory containing NetCDF cumulative displacement files      |
| `RMS_DIR`        | Path to the directory containing RMS residual GeoTIFF files                |
| `VELOCITY_DIR`   | Path to the directory containing mean velocity GeoTIFF files               |
| `VSTD_DIR`       | Path to the directory containing velocity standard deviation GeoTIFF files |

If left unset, all paths default to relative `./data/...` directories, suitable for local development and testing.

## Installation and Usage

```bash
# Clone the repository
git clone https://github.com/<username>/insar-timeseries-chart-api.git
cd insar-timeseries-chart-api

# Install dependencies
pip install -r requirements.txt

# Configure data paths
cp .env.example .env
# edit .env to reflect the actual location of your data

# Start the service
uvicorn main:app --host 0.0.0.0 --port 4001
```

Once running, the API is available at `http://localhost:4001`, with interactive OpenAPI documentation accessible at `http://localhost:4001/docs`.

## Technology Stack

- **Backend**: FastAPI, xarray, rasterio, pandas, NumPy
- **Frontend**: Chart.js, Leaflet, Luxon
- **WebGIS integration**: TerriaJS (host front end)
- **Data formats**: NetCDF (displacement time series), GeoTIFF (auxiliary rasters)

## License

Distributed under the MIT License. See [LICENSE](LICENSE) for details.
