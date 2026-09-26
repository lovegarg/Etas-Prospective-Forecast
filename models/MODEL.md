# First forecast model — regional GR + ETAS-lite, calibrated

`models/forecast.py` (zero deps, ARM-safe) — the Phase-2 baseline model.
Reads the ingest DB (events + `event_clusters`), fits a GR magnitude
distribution on the mainshock series, adds an Omori-decay clustering term
per grid cell, forecasts `P(M ≥ M* within Δt)` per cell — with mandatory
calibration: walk-forward backtest, Brier score vs background-only
baseline, reliability table.

## Model spec

```
P(M ≥ M* in Δt | cell, t) = 1 − exp(−λ(t, cell) · Δt)

λ = (λ_bg(cell)/365.25 + λ_clust(cell, t)) · P_GR(M ≥ M* | M ≥ Mc)

λ_bg(cell)     = (n_mainshocks + 0.5) / years          (Jeffreys-smoothed)
λ_clust        = Σ_{mainshocks in window W}  K·10^(α(M−6))·(t−t_i+c)^(−p)
P_GR           = 10^(−b(M*−Mc)),  b from mainshock series (Aki MLE)

K, α, p by grid search over walk-forward origins (Brier-minimizing)
Mc by MAXC (mode of the frequency–magnitude histogram)
```

## Verified results (ingest DB: Japan M5+ 2010–2024 + live polls)

```
catalog: 1312 events >= Mc=5.10 (MAXC), 328 mainshocks, b=1.044
target: P(M>=6.0 within 30d), grid=2.0 deg, window=90d

grid search best: K=0.005, alpha=0.5, p=1.0 (Brier 0.006387)

backtest (52 walk-forward origins, 90d step):
  Brier model      : 0.006387
  Brier background : 0.006382  (no clustering term)
  skill            : -0.1%

reliability (forecast bins -> observed frequency):
  0.00-0.02   n=2189  observed=0.005   <- calibrated
  0.02-0.05   n= 129  observed=0.031   <- calibrated
  0.05-0.10   n=   9  observed=0.000

current top-risk cells (P(M>=6.0, 30d)):
  (39.0, 143.0)  1.90%   <- offshore Tohoku
  (37.0, 141.0)  1.57%
  (41.0, 143.0)  1.51%
```

## What works, what doesn't

**Works (verified):**
- **Calibration is real and monotonic** — forecast bins track observed
  frequencies (0–2% → 0.5% observed; 2–5% → 3.1%). This is the harness
  every future model must pass; it exists now.
- **Walk-forward protocol works** — strictly time-based origins, no
  leakage across the horizon.
- Background rates are sane (Tohoku region tops at ~1.9%/30d for M≥6).

**Doesn't work (honest finding):**
- **The clustering term adds zero skill** (−0.1% at M≥6/30d, −0.2% at
  M≥5.5/7d) — grid search collapses to the smallest K, i.e. to the
  background-only baseline. Two causes:
  1. cell-level Brier with rare events is **insensitive** to the Omori
     term's magnitude (K·10^(α(M−6))·(t−ti)^−p ≈ 0.003/day vs background
     ≈ 0.007/day)
  2. grid-search-on-Brier cannot recover the true ETAS K — proper MLE on
     inter-event times is needed (the catalog is 75% clustered, so the
     offspring signal exists — the estimator is the limit)
- Consequence: this model is a **calibrated baseline**, not a
  skillful forecast. Its value: the harness + the floor every upgrade
  must beat.

## Upgrade path (Phase 2 continuation)
1. **ETAS MLE** on inter-event times (obspy/pyetas or custom; see ETAS.md)
   — fit K, α, p properly, score with the same walk-forward harness
2. **Cell-level inter-event features** (time since last mainshock,
   renewal/BPT hazard, see IMPACT_FREQUENCY.md) — time-dependence the
   background Poisson lacks
3. **Cross-domain features**: station velocities (slip-deficit proximity),
   hotspots (thermal), volcano alert history — from the same DB
4. **Skill metric upgrade**: paired-permutation test (CSEP-style) instead
   of raw Brier difference — Brier gaps of 0.000005 are not decisions

## Usage

```bash
python3 models/forecast.py                          # M>=6.0, 30d, full backtest
python3 models/forecast.py --mstar 5.5 --horizon 7  # short horizon
python3 models/forecast.py --grid 1.0 --window 60   # finer grid
python3 models/forecast.py --no-grid-search         # fixed defaults, faster
```

## Caveats
- The catalog has a **2024→2026 gap** (backfill ends 2024-01; live polls
  resume 2026-09) — pass `--years 14`-style durations explicitly for rate
  inference; walk-forward origins spanning the gap contribute noise.
- Mc=5.10 (MAXC) mixes live-polled M2.5+ with backfilled M5+ — refit Mc
  after a clean full backfill.
- Rare-event Brier is dominated by the many-zero cells — reliability
  bins with n<20 are noise; do not read them.
- Cell-level forecasts assume within-cell homogeneity — 2° cells mix
  onshore/offshore sources; finer grids need denser catalogs.
