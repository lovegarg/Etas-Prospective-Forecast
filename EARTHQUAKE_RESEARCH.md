# Seismic logs — real-time & historical earthquake data

Domain 1: earthquake catalogs and waveforms. This is the ground truth the
models learn from and score against.

## Real-time feeds

| Source | What | Access | Latency |
|---|---|---|---|
| USGS GeoJSON feed | Worldwide quakes M2.5+, minute-by-minute | `https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/{all_5min,all_hour,all_day}.geojson` | ~1–5 min |
| USGS FDSN event API | Arbitrary query (region, mag, time window) | `https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&...` | query |
| EMSC SeismicPortal | Worldwide, good European + Asia coverage | `https://www.seismicportal.eu/fdsnws/event/1/query?format=json&...` + websocket push | ~1–10 min |
| IRIS DMC / EarthScope | Waveforms + station metadata (FDSN webservices) | `https://service.iris.edu/fdsnws/{event,station,dataselect}/1/...` | minutes |

Notes:
- **GeoJSON shape:** `features[].properties` = mag, place, time (ms epoch),
  updated, tsunami, type; `geometry.coordinates` = [lon, lat, depth_km].
  Poll `all_5min`, dedupe on `event_id`, reconcile `updated` (magnitudes get
  revised — keep the revision history, don't overwrite).
- **EMSC websocket** (`wss://www.seismicportal.eu/standing_order`) is a push
  alternative to polling — lower latency, less waste.
- **Waveforms** (miniSEED via `dataselect`) are big; only pull for specific
  study windows, not bulk ingestion.

## Historical catalogs (training data)

| Catalog | Coverage | Access |
|---|---|---|
| USGS ComCat | Global M≥2.5, ~1970s→now (regional catalogs vary) | FDSN query, pagination via `offset` |
| ISC-GEM | Global, instrumentally refined, 1904→now | `https://www.isc.ac.uk/iscgem/` downloads (CSV) |
| ISC Event Bulletin | Global, everything, 1964→now | `https://www.isc.ac.uk/iscbulletin/` |

Notes:
- **ComCat** for recent decades (dense, homogeneous enough for ML features);
  **ISC-GEM** for century-scale baselines (magnitudes recalibrated to a
  consistent scale — critical, else the model learns reporting artifacts).
- Known bias to expect and flag: magnitude-of-completeness rises with age
  (pre-1960 catalogs only "see" M≥6.5-ish). Any rate-trend analysis must
  model completeness, not raw counts.

## Feature ideas from this domain
- inter-event times, distance-to-previous, b-value (Gutenberg–Richter slope)
  in rolling windows
- Omori-law aftershock decay fit residuals
- swarm detectors: spatio-temporal clustering (DBSCAN on space+time)
- Coulomb stress proxy: distance to recent M≥5 ruptures

## Access snippets

```bash
# last 24h worldwide M2.5+ (real-time poll target)
curl -s "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/2.5_day.geojson" | head -c 300

# historical: Japan region M5+, 2010-2024, GeoJSON pages
curl -s "https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson&starttime=2010-01-01&endtime=2024-01-01&minmagnitude=5&minlatitude=30&maxlatitude=46&minlongitude=128&maxlongitude=146&limit=20000"
```
