#!/usr/bin/env python3
"""First forecast model: regional GR + ETAS-lite clustering, walk-forward backtest.

Pure Python, zero external dependencies (ARM-safe). Reads the ingest DB
(events + event_clusters), fits a GR magnitude distribution on the
mainshock series, adds an Omori-decay clustering term per grid cell, and
forecasts P(M >= M* within horizon) per cell. Calibration is mandatory:
Brier score vs a background-only baseline + reliability table. See
IMPACT_FREQUENCY.md, ETAS.md, DECLUSTERING.md.

Usage:
  python3 models/forecast.py                     # full backtest + current forecast
  python3 models/forecast.py --mstar 6.5 --horizon 30
  python3 models/forecast.py --grid 1.0 --window 60
"""

import argparse
import math
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "ingest"))
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from decluster import estimate_mc_maxc, GK_WINDOW_DAYS, GK_WINDOW_KM
from collision_time import angular_distance_deg, unit_vector
from geodata import EPOCH

EPOCH_OFFSET_DAYS = EPOCH.timestamp() / 86400.0

BBOX = (-60.0, 70.0, -180.0, 180.0)   # global (excl. poles)

BG_WINDOW_DAYS = 5.0 * 365.25   # climatology window: dense global backfill spans 5yr

OMORI_K_GRID = [0.005, 0.01, 0.02, 0.05, 0.1]
OMORI_ALPHA_GRID = [0.5, 1.0, 1.5]
OMORI_P_GRID = [1.0, 1.2, 1.5]

REL_BINS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.01]


def now_iso():
    return datetime.now(tz=timezone.utc).isoformat()


MOMENT_TYPES = ("mww", "mwc", "mwb", "mwr", "mwb_mwr")


def load_events(conn, min_mag):
    q = "SELECT event_id, epoch_ms, lat, lon, mag, mag_type FROM events WHERE mag IS NOT NULL AND epoch_ms IS NOT NULL AND mag >= ?"
    return [(e, ms / 86400000.0 - EPOCH_OFFSET_DAYS, la, lo, m, mt)
            for e, ms, la, lo, m, mt in conn.execute(q, (min_mag,))
            if BBOX[0] <= la <= BBOX[1] and BBOX[2] <= lo <= BBOX[3]]


def load_roles(conn):
    q = "SELECT event_id, role FROM event_clusters"
    return {e: role for e, role in conn.execute(q)}


def cell_of(lat, lon, grid_deg):
    minlat, maxlat, minlon, maxlon = BBOX
    clat = round((lat - minlat) / grid_deg) * grid_deg + minlat + grid_deg / 2
    clon = round((lon - minlon) / grid_deg) * grid_deg + minlon + grid_deg / 2
    return (round(clat, 2), round(clon, 2))


def fit_b(mags, mag_types=None, min_n=30):
    if mag_types is not None:
        mags = [m for m, t in zip(mags, mag_types) if t in MOMENT_TYPES]
    n = len(mags)
    if n < min_n:
        return None
    mean_m = sum(mags) / n
    mc = min(mags)
    if mean_m - mc <= 0.05:
        return None
    return math.log10(math.e) / (mean_m - mc)


def p_ge(mstar, mc, b):
    return 10 ** (-b * (mstar - mc)) if b else 0.0


def background_rate(mainshocks, grid_deg, years):
    cells = {}
    for day, lat, lon, mag in mainshocks:
        c = cell_of(lat, lon, grid_deg)
        cells.setdefault(c, []).append(day)
    return {c: (len(d) + 0.5) / years for c, d in cells.items()}, cells


def omori_rate(mainshocks, grid_deg, t_now, K, alpha, p, window_days, c=0.01):
    cells = {}
    for day, lat, lon, mag in mainshocks:
        if not (t_now - window_days <= day < t_now):
            continue
        lam = K * 10 ** (alpha * (mag - 6.0)) * (t_now - day + c) ** (-p)
        c_cell = cell_of(lat, lon, grid_deg)
        cells[c_cell] = cells.get(c_cell, 0.0) + lam
    return cells


def forecast_cells(b, lam_bg, lam_cl, mstar, mc, horizon_days):
    out = {}
    for c, bg in lam_bg.items():
        rate_per_day = (bg / 365.25 + lam_cl.get(c, 0.0)) * p_ge(mstar, mc, b)
        out[c] = 1.0 - math.exp(-rate_per_day * horizon_days)
    return out


def brier(pairs):
    if not pairs:
        return None
    return sum((p - y) ** 2 for p, y in pairs) / len(pairs)


def backtest(mainshocks, mstar, mc, b, grid_deg, horizon_days, window_days, params):
    K, alpha, p = params
    start, end = min(d for d, *_ in mainshocks), max(d for d, *_ in mainshocks)
    origins = []
    t = start + 365.0
    while t + horizon_days <= end:
        origins.append(t)
        t += 90.0

    model_pairs, baseline_pairs, rel = [], [], {b_: [0, 0] for b_ in REL_BINS[:-1]}
    for t in origins:
        train = [m for m in mainshocks if m[0] < t]
        if len(train) < 30:
            continue
        lam_bg, cells_train = background_rate(train, grid_deg, max(1.0, (t - start) / 365.25))
        lam_cl = omori_rate(train, grid_deg, t, K, alpha, p, window_days)
        fc = forecast_cells(b, lam_bg, lam_cl, mstar, mc, horizon_days)
        actual_cells = {cell_of(lat, lon, grid_deg)
                        for day, lat, lon, mag in mainshocks if t <= day < t + horizon_days and mag >= mstar}
        for c, prob in fc.items():
            y = 1 if c in actual_cells else 0
            model_pairs.append((prob, y))
            baseline_pairs.append((1.0 - math.exp(-lam_bg[c] / 365.25 * p_ge(mstar, mc, b) * horizon_days), y))
            for lo_b in REL_BINS[:-1]:
                if lo_b <= prob < REL_BINS[REL_BINS.index(lo_b) + 1]:
                    rel[lo_b][0] += 1
                    rel[lo_b][1] += y
                    break
    return model_pairs, baseline_pairs, rel, len(origins)


def main():
    ap = argparse.ArgumentParser(description="First forecast model (GR + ETAS-lite)")
    ap.add_argument("--db", default="ingest/data/earthquakes.db")
    ap.add_argument("--mc", type=float, default=None)
    ap.add_argument("--mstar", type=float, default=6.0, help="forecast threshold magnitude")
    ap.add_argument("--horizon", type=float, default=30.0, help="forecast horizon (days)")
    ap.add_argument("--grid", type=float, default=2.0, help="grid cell size (deg)")
    ap.add_argument("--window", type=float, default=90.0, help="clustering window (days)")
    ap.add_argument("--no-grid-search", action="store_true", help="skip K/alpha/p grid search")
    args = ap.parse_args()

    conn = sqlite3.connect(args.db)
    mc = args.mc or estimate_mc_maxc([r[0] for r in conn.execute("SELECT mag FROM events WHERE mag IS NOT NULL")])
    events = load_events(conn, mc)
    roles = load_roles(conn)
    mainshocks = [(d, la, lo, m) for e, d, la, lo, m, mt in events if roles.get(e, "mainshock") == "mainshock"]
    types = [mt for e, d, la, lo, m, mt in events if roles.get(e, "mainshock") == "mainshock"]
    if len(mainshocks) < 30:
        print("fewer than 30 mainshocks — backfill more first", file=sys.stderr)
        raise SystemExit(1)

    b = fit_b([m for _, _, _, m in mainshocks], types)
    print(f"== model setup ==\n")
    print(f"  catalog: {len(events)} events >= Mc={mc:.2f}, {len(mainshocks)} mainshocks, b={b:.3f} (moment-tensor types only)")
    print(f"  target: P(M>={args.mstar} within {args.horizon:g}d), grid={args.grid} deg, window={args.window:g}d\n")

    params = (0.02, 1.0, 1.2)
    if not args.no_grid_search:
        print("  grid search over K, alpha, p (Brier on walk-forward origins)...")
        best = None
        for K in OMORI_K_GRID:
            for alpha in OMORI_ALPHA_GRID:
                for p in OMORI_P_GRID:
                    mp, bp_, rel, n_orig = backtest(mainshocks, args.mstar, mc, b,
                                                    args.grid, args.horizon, args.window, (K, alpha, p))
                    score = brier(mp)
                    if score is not None and (best is None or score < best[0]):
                        best = (score, (K, alpha, p))
        params = best[1]
        print(f"  best: K={params[0]}, alpha={params[1]}, p={params[2]} (Brier {best[0]:.6f})\n")

    mp, bp_, rel, n_orig = backtest(mainshocks, args.mstar, mc, b,
                                    args.grid, args.horizon, args.window, params)
    bs_model, bs_baseline = brier(mp), brier(bp_)
    print(f"== backtest ({n_orig} walk-forward origins, 90d step) ==\n")
    print(f"  Brier score  model      : {bs_model:.6f}")
    print(f"  Brier score  background : {bs_baseline:.6f}  (no clustering term)")
    if bs_model and bs_baseline:
        print(f"  skill vs background     : {(1 - bs_model / bs_baseline) * 100:+.1f}%\n")

    print("  reliability (forecast bins -> observed frequency):\n")
    print(f"    {'bin':>12}  {'n':>6}  {'observed':>9}")
    for lo_b in REL_BINS[:-1]:
        n, hits = rel[lo_b]
        hi_b = REL_BINS[REL_BINS.index(lo_b) + 1]
        mid = (lo_b + hi_b) / 2
        obs = hits / n if n else float("nan")
        mark = "  <-- miscalibrated" if n >= 20 and abs(obs - mid) > mid else ""
        print(f"    {lo_b:.2f}-{hi_b:.2f}  {n:6d}  {obs:9.3f}{mark}")
    print()

    t_now = max(d for d, *_ in mainshocks)
    recent = [(d, la, lo, m) for d, la, lo, m in mainshocks if d >= t_now - BG_WINDOW_DAYS]
    lam_bg, _ = background_rate(recent, args.grid, BG_WINDOW_DAYS / 365.25)
    lam_cl = omori_rate(mainshocks, args.grid, t_now, *params, args.window)
    fc = forecast_cells(b, lam_bg, lam_cl, args.mstar, mc, args.horizon)
    print(f"== current forecast: top-risk cells, P(M>={args.mstar} in {args.horizon:g}d) ==\n")
    for (clat, clon), prob in sorted(fc.items(), key=lambda kv: -kv[1])[:5]:
        print(f"  ({clat:6.1f}, {clon:7.1f}):  {prob * 100:6.2f}%")


if __name__ == "__main__":
    main()
