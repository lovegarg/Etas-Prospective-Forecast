# Earthquake Prediction — multi-domain geohazard study & prediction platform

Research/deploy project for building **our own** earthquake study and
prediction pipeline, fusing four observation domains into one feature store:

1. **Seismic logs** — real-time + historical earthquake catalogs & waveforms
2. **Geodesy** — plate motion vectors (GNSS/GPS velocity fields, plate models)
3. **Volcanic & geothermal** — eruption databases, alert feeds, thermal anomalies
4. **Satellite** — InSAR deformation, optical change detection, thermal hotspots

Each domain cross-validates the others; the fused feature store feeds
forecasting models. End goal (matching the radar setup): ingestion + scoring

## Architecture (target)

```
USGS / EMSC / IRIS ─┐
GVP / USGS volcano  ─┤     │  normalize -> Parquet/SQLite feature store
Sentinel / Landsat ─┘      ▼
                      model experiments (local notebooks -> scored model)
                           │  scoring API
                           ▼
                           ▼
        API gateway  ──  /v1/quakes
```

## Scientific honesty

Literal short-term earthquake **prediction** is scientifically unsettled.
Scope as **forecasting / probability estimation**:

- aftershock forecasting (ETAS-class models)
- seismic-rate change detection (swarms vs background)
- precursor correlation studies (deformation + seismicity + thermal)

Track calibration (reliability diagrams, Brier score) — a forecast that
isn't calibrated is worse than none.

## Docs
- `EARTHQUAKE_RESEARCH.md` — seismic data sources (real-time + historical)
- `GEODESY_RESEARCH.md` — plate motion vectors, GNSS velocity fields
- `VOLCANIC_RESEARCH.md` — volcanic & geothermal activity sources
- `SATELLITE_RESEARCH.md` — satellite remote sensing modalities & access APIs

## Known risks
- **Data volume:** InSAR scenes are GB-scale; keep raw scenes out of the box
  storage budget or process streaming-style on demand.
- **Feed drift:** USGS/EMSC GeoJSON schemas occasionally add fields; write
  tolerant parsers, pin to stable endpoints.
- **ARM64:** same as radar — prefer pure-Python/ARM-safe deps for ingestion;
