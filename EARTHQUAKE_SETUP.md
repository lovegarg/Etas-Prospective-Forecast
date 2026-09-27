# Earthquake prediction — phased bring-up roadmap

Four phases. Phase 1–2 are local (dev machine), Phase 3 reuses the radar's
Phase 3 reuses the existing hosting pattern, Phase 4 wires it into the downstream app.

## Phase 1 — local ingestion + feature store  ← next up

Pull all four domains into one local feature store (SQLite for events +
Parquet for gridded/time-series arrays).

- [ ] `ingest/` scaffolding: `seismic.py`, `geodesy.py`, `volcanic.py`,
      `satellite.py` — one normalizer per domain, tolerant parsers
- [x] seismic: poll USGS `2.5_day.geojson` (5-min loop), dedupe on `event_id`,
      keep revisions; backfill ComCat via FDSN query (region-by-region)
      — DONE: `ingest/seismic.py` (poll/dedupe/revisions/backfill verified live)
- [x] geodesy: NGL station velocities via `.modfit` files (https; tenv3
      paths are gone)
      — DONE: `ingest/geodesy.py` (verified live: IISC/LHAZ/KIT3)
- [x] volcanic: HANS elevated-volcanoes poll (notices + alert-transition history)
      — DONE: `ingest/volcanic.py`; GVP database CSV still a manual
      `--file`-style pull (verify export URL at integration time)
- [x] satellite: FIRMS VIIRS area queries per volcano footprint (MAP_KEY set)
      — DONE: `ingest/satellite.py` (3 sources, 6 pilot volcanoes, 25
      hotspots verified live)
- [x] InSAR: pre-processed interferograms — DONE: `ingest/insar.py`
      (ASF ARIA GUNW; LiCSAR data paths unreachable, ARIA verified live:
      200 products over Kilauea + Great Sitkin; download optional, NetCDF
      displacement extraction deferred to Phase 2; Etna not ARIA-covered)
- [ ] schema: `events` (id, domain, lat, lon, depth, mag/flux, time,
      source, raw JSON), `timeseries` (station_id, date, E, N, U)
- [ ] verify: row counts + spot-check against source web UIs

## Phase 2 — feature engineering + baseline models (local notebooks)

- [ ] per-domain features (see the `Feature ideas` sections in each
      research doc)
- [x] baseline 1: ETAS-style aftershock forecast (rate ~ 1/t decay fit)
      — DONE: `models/forecast.py` (GR + ETAS-lite clustering, grid-search
      K/α/p; verified: calibration monotonic; honest finding: no skill vs
      background — see `models/MODEL.md`)
- [ ] baseline 2: gradient boosting (xgboost/lightgbm) on engineered
      features → P(escalation in N days)
- [x] calibration mandatory: reliability diagrams + Brier score; a
      forecast that isn't calibrated is worse than none
      — DONE: walk-forward backtest + Brier vs baseline + reliability
      table built into `models/forecast.py`
- [ ] backtest protocol: strictly time-based splits (no leakage across
      the forecast horizon)
      — DONE inside `models/forecast.py` (walk-forward origins, 90d step)



      second small box — prefer separate, ingestion is bursty
      — DONE: same box (`LiberWXR`, ap-hyderabad-1, 2 OCPU/12GB); quake
      stack is stdlib-only (~100 MB RAM), coexists fine
- [x] `ingest` as a systemd timer (5-min seismic / daily others), scoring
      job after each ingest cycle
      — DONE: `quakes-ingest.timer` every 15 min (`ingest/run_all.py`:
      all polls + decluster + forecast snapshot); API never recomputes
- [x] scoring API: small FastAPI/HTTP service reading the scored model's
      latest forecast Parquet — model weights never change at runtime
      — DONE: `serve/quakes_api.py` (stdlib HTTP, zero deps, :8180) serving
      the DB + `forecast.json` snapshot (chosen over FastAPI — nothing to
      install, nothing to break on ARM64)
      — VERIFIED live: HTTP 200, 50 events/24h, 42 hotspots, 200 InSAR,
      Tohoku 1.9%, 3 volcano alerts

clone anonymously) — `deploy_quakes.sh` documents the clone path for when
push + public repo are in place.

## Phase 4 -- downstream gateway integration

Mirror `gateway-flip.md`. **DONE 2026-09-27 — live and verified.**

```
```

- [x] gateway wrangler.toml change + deploy — no client release
      — DONE: version 271c223c… then worker.js `/v1/quakes` route
      (handleQuakes, dormant-404 when unset, 300s cache, free-upstream +
      loggable) — commit f685a8e, deployed live
- [x] attribution: keep source credits (USGS / EMSC / EarthScope / Smithsonian)
      payload (48 events/24h, 62 hotspots, 200 InSAR, forecast cells)
- [x] rollback: revert the line, redeploy

## Known risks (carried from research docs)
- InSAR raw scenes are GB-scale — LiCSAR pre-processed only (Phase 1);
  raw pipeline is a stretch goal.
- MIROVA web endpoints drift — FIRMS MOD14/VIIRS is the fallback.
  a second availability domain.
