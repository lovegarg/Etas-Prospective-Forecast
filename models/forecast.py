#!/usr/bin/env python3
"""ETAS earthquake forecast: MLE-fit temporal ETAS + smoothed-seismicity
background, evaluated by information gain (CSEP-style).

Pure Python, zero external dependencies (ARM-safe). Reads the ingest DB
(events), fits the temporal ETAS point-process parameters (mu, K, alpha, c, p)
by maximum likelihood on the FULL catalog (not grid-search-on-Brier), builds a
kernel-smoothed spatial background, distributes aftershock triggering with a
spatial kernel, and forecasts P(M >= M* within horizon) per cell.

Five upgrades over the first baseline (see MODEL.md):
  1. ETAS parameters fit by MLE on the point process (Nelder-Mead), not
     grid-search-on-Brier — grid-search-on-Brier could not recover K.
  2. Retargeted to M>=4.5 / 7 days — the magnitude/horizon where clustering
     skill is actually measurable (M6/30d is too rare for any metric to see).
  3. Smoothed-seismicity background (Gaussian KDE) instead of raw cell counts.
  4. Skill measured by information gain per earthquake (Poisson log-likelihood
     vs background), not cell-Brier — Brier gaps on rare events are undecidable.
  5. Fits on the full catalog (every event triggers), not declustered
     mainshocks only — the correct ETAS formulation and far more data.

Usage:
  python3 models/forecast.py                        # MLE fit + backtest + forecast
  python3 models/forecast.py --mstar 5.0 --horizon 14
  python3 models/forecast.py --grid 1.0 --no-backtest
"""

import argparse
import json
import math
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "ingest"))
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from decluster import estimate_mc_maxc
from geodata import EPOCH

EPOCH_OFFSET_DAYS = EPOCH.timestamp() / 86400.0

BBOX = (-60.0, 70.0, -180.0, 180.0)          # global (excl. poles)
BG_WINDOW_DAYS = 100.0 * 365.25              # background climatology: full catalog (M>=5.5 backfilled to 1964)
TRIG_WINDOW_DAYS = 500.0                      # aftershock triggering lookback (cost bound)
MLE_FIT_DAYS = 3.0 * 365.25                   # fit temporal ETAS on the recent window (cost bound; params ~stationary)
BG_BANDWIDTH_KM = 75.0                        # background KDE bandwidth
CLUSTER_BANDWIDTH_KM = 30.0                   # aftershock spatial spread
DEG_KM = 111.19                               # km per degree (great-circle)
REL_BINS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.01]
MOMENT_TYPES = ("mww", "mwc", "mwb", "mwr", "mwb_mwr")
AFT_MIN_MAG = 6.5                             # aftershock watch: mainshocks at/above
AFT_WINDOW_DAYS = 90.0                        # ...and within this lookback
AFT_HORIZON_DAYS = 7.0                        # ...get P(aftershock >= M-1 within this)
CAL_FILE = Path(__file__).parent / "calibration.json"
DEEP_DEPTH_KM = 70.0                          # depth covariate: at/below this ...
DEEP_PRODUCTIVITY = 0.5                       # ...mainshocks trigger half as many aftershocks
ANISO_RATIO = 2.5                             # aftershock kernel elongated along fault strike
FAULT_CELLS_FILE = Path(__file__).parent.parent / "ingest" / "data" / "fault_cells.json"
PLATES_FILE = Path(__file__).parent.parent / "ingest" / "data" / "plates_pb2002.json"
FAULT_DIST_KM = 150.0                         # background floor for cells within this of a plate boundary
FAULT_FLOOR_FRAC = 0.5                        # ...floor = this fraction of the mean cell rate

# per-region b/Mc (name, lat0, lat1, lon0, lon1); regions with < 50 events fall
# back to the global values. Tonga-Kermadec spans the dateline -> two entries.
REGIONS_B = [
    ("japan-kuril",       30.0,  55.0, 125.0, 160.0),
    ("kamchatka",         50.0,  62.0, 155.0, 175.0),
    ("alaska-aleutian",   50.0,  60.0, -180.0, -140.0),
    ("cascadia-calif",    32.0,  50.0, -130.0, -114.0),
    ("mexico-centam",      8.0,  22.0, -105.0, -85.0),
    ("south-america",    -45.0,  -5.0, -80.0, -65.0),
    ("caribbean",         10.0,  22.0, -75.0, -60.0),
    ("med-turkey",        30.0,  45.0, 15.0, 45.0),
    ("himalaya",          25.0,  38.0, 70.0, 95.0),
    ("indonesia-phil",   -12.0,  20.0, 95.0, 145.0),
    ("tonga-kermadec",   -42.0, -12.0, -180.0, -170.0),
    ("tonga-kermadec-e", -42.0, -12.0, 170.0, 180.0),
    ("solomon-vanuatu",  -15.0,  -5.0, 150.0, 170.0),
]


def now_iso():
    return datetime.now(tz=timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# data loading                                                                #
# --------------------------------------------------------------------------- #
def load_events(conn, min_mag):
    """Full catalog >= min_mag as (event_id, day, lat, lon, mag, mag_type,
    depth_km), time-sorted. ETAS uses every event as a potential trigger."""
    q = ("SELECT event_id, epoch_ms, lat, lon, mag, mag_type, depth_km FROM events "
         "WHERE mag IS NOT NULL AND epoch_ms IS NOT NULL AND mag >= ? "
         "AND event_type = 'earthquake'")
    rows = [(e, ms / 86400000.0 - EPOCH_OFFSET_DAYS, la, lo, m, mt, dep)
            for e, ms, la, lo, m, mt, dep in conn.execute(q, (min_mag,))
            if BBOX[0] <= la <= BBOX[1] and BBOX[2] <= lo <= BBOX[3]]
    rows.sort(key=lambda r: r[1])
    return rows


def load_roles(conn):
    return {e: role for e, role in conn.execute("SELECT event_id, role FROM event_clusters")}


def cell_of(lat, lon, grid_deg):
    minlat, _, minlon, _ = BBOX
    clat = round((lat - minlat) / grid_deg) * grid_deg + minlat + grid_deg / 2
    clon = round((lon - minlon) / grid_deg) * grid_deg + minlon + grid_deg / 2
    return (round(clat, 2), round(clon, 2))


def fit_b(mags, mag_types=None, min_n=30):
    """Gutenberg-Richter b-value (Aki MLE). Moment-tensor types only when given."""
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
    """GR fraction of events at/above mstar given completeness mc. Capped at 1:
    targeting below Mc is undefined, so callers clamp mstar >= mc."""
    if not b:
        return 0.0
    return min(1.0, 10 ** (-b * (mstar - mc)))


def _km(lat1, lon1, lat2, lon2):
    """Local equirectangular distance (km). Exact enough at KDE scales
    (<~250 km) and far cheaper than an acos great-circle per pair."""
    dlat = lat1 - lat2
    dlon = ((lon1 - lon2 + 180) % 360) - 180
    dlon *= math.cos(math.radians((lat1 + lat2) * 0.5))
    return math.hypot(dlat, dlon) * DEG_KM


# --------------------------------------------------------------------------- #
# per-region b/Mc + plate-boundary covariate                                   #
# --------------------------------------------------------------------------- #
def region_of(lat, lon):
    for name, la0, la1, lo0, lo1 in REGIONS_B:
        if la0 <= lat <= la1 and lo0 <= lon <= lo1:
            return name
    return None


def fit_regions(events, b_global, mc_global, min_n=50):
    """Per-region b (moment-tensor Aki MLE) and Mc (MAXC on all events in the
    region); sparse regions fall back to the global values."""
    b_region, mc_region = {}, {}
    for name, la0, la1, lo0, lo1 in REGIONS_B:
        regs = [ev for ev in events if la0 <= ev[2] <= la1 and lo0 <= ev[3] <= lo1]
        if len(regs) < min_n:
            continue
        mc_region[name] = estimate_mc_maxc([ev[4] for ev in regs])
        b_r = fit_b([ev[4] for ev in regs], [ev[5] for ev in regs], min_n=30)
        if b_r:
            b_region[name] = b_r
    return b_region, mc_region


CELL_PARAMS = {}


def cell_b_mc(c, b_global, b_region, mc_region, mc_global):
    """Cached (b, Mc) for a cell from its region, falling back to global."""
    cp = CELL_PARAMS.get(c)
    if cp is None:
        rn = region_of(c[0], c[1])
        rb = (rn and b_region.get(rn)) or b_global
        rmc = (rn and mc_region.get(rn)) or mc_global
        cp = (rb, rmc)
        CELL_PARAMS[c] = cp
    return cp


def load_plates():
    """PB2002 tectonic plate boundaries (downloaded by ingest/faults.py)."""
    try:
        return json.loads(PLATES_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def load_fault_dists():
    """{cell: dist_km} from ingest/faults.py's precomputed table, if present."""
    try:
        d = json.loads(FAULT_CELLS_FILE.read_text())
        return {(c[0], c[1]): c[2] for c in d.get("cells", [])}
    except (OSError, json.JSONDecodeError, IndexError, TypeError):
        return None


def _plate_bands(plates):
    """Bucket plate-boundary segments into 5-degree lat/lon bands."""
    bands = {}
    for f in plates.get("features", []):
        g = f.get("geometry", {})
        lines = []
        if g.get("type") == "MultiLineString":
            lines = g.get("coordinates", [])
        elif g.get("type") == "LineString":
            lines = [g.get("coordinates", [])]
        for line in lines:
            for i in range(len(line) - 1):
                lo1, la1 = line[i][0], line[i][1]
                lo2, la2 = line[i + 1][0], line[i + 1][1]
                mid_la, mid_lo = (la1 + la2) / 2, (lo1 + lo2) / 2
                if not (BBOX[0] - 8 <= mid_la <= BBOX[1] + 8):
                    continue
                bands.setdefault((int(mid_la // 5), int(mid_lo // 5)), []).append((la1, lo1, la2, lo2))
    return bands


def fault_bearings(events, plates, max_km=300.0):
    """Per-event bearing (radians, east-of-north? no: atan2(dy, dx), i.e.
    east of north measured as compass-from-x-axis) of the nearest
    plate-boundary segment, for anisotropic aftershock kernels. None when no
    boundary within max_km — those events keep the isotropic kernel."""
    if not plates:
        return None
    bands = _plate_bands(plates)
    out = {}
    for i, ev in enumerate(events):
        lat, lon = ev[2], ev[3]
        coslat = math.cos(math.radians(lat))
        dla = max_km / DEG_KM
        dlo = max_km / max(DEG_KM * coslat, 1.0)
        best, bearing = 1e18, None
        for bl in range(int((lat - dla) // 5), int((lat + dla) // 5) + 1):
            for bo in range(int((lon - dlo) // 5), int((lon + dlo) // 5) + 1):
                for la1, lo1, la2, lo2 in bands.get((bl, bo), ()):
                    x1 = (lo1 - lon) * DEG_KM * coslat
                    y1 = (la1 - lat) * DEG_KM
                    x2 = (lo2 - lon) * DEG_KM * coslat
                    y2 = (la2 - lat) * DEG_KM
                    dx, dy = x2 - x1, y2 - y1
                    l2 = dx * dx + dy * dy
                    t = 0.0 if l2 <= 0 else max(0.0, min(1.0, -(x1 * dx + y1 * dy) / l2))
                    d = math.hypot(x1 + t * dx, y1 + t * dy)
                    if d < best and l2 > 0:
                        best = d
                        bearing = math.atan2(dy, dx)
        if bearing is not None and best <= max_km:
            out[i] = bearing
    return out


# --------------------------------------------------------------------------- #
# cached kernel geometry (200x faster backtests)                               #
# --------------------------------------------------------------------------- #
def kernel_cache(events, cells, grid_deg, bw_bg=BG_BANDWIDTH_KM, bw_cl=CLUSTER_BANDWIDTH_KM):
    """Per-event cached kernel geometry: [(cell, dx_km, dy_km)] for every cell
    within reach of either kernel (dx/dy are km offsets from the event; the
    wrapped-dlon formula keeps dateline cells consistent). Computed once and
    reused across all walk-forward origins — the per-origin geometry was the
    dominant backtest cost (~2h -> ~6min)."""
    reach = 3.0 * max(bw_bg, bw_cl) / DEG_KM
    reach_km = 3.0 * max(bw_bg, bw_cl)
    minlat, maxlat, minlon, _ = BBOX
    cache = []
    for ev in events:
        lat, lon = ev[2], ev[3]
        coslat = math.cos(math.radians(lat))
        dlo = reach / max(coslat, 1e-6)
        near = []
        la = minlat + math.floor((lat - reach - minlat) / grid_deg) * grid_deg + grid_deg / 2
        la_stop = lat + reach + grid_deg
        while la <= la_stop:
            if minlat <= la <= maxlat:
                lo = minlon + math.floor((lon - dlo - minlon) / grid_deg) * grid_deg + grid_deg / 2
                lo_stop = lon + dlo + grid_deg
                while lo <= lo_stop:
                    dx = (((lo - lon + 180) % 360) - 180) * DEG_KM * coslat
                    dy = (la - lat) * DEG_KM
                    if dx * dx + dy * dy <= reach_km * reach_km:
                        near.append(((round(la, 2), round(lo, 2)), dx, dy))
                    lo += grid_deg
            la += grid_deg
        cache.append(near)
    return cache


# --------------------------------------------------------------------------- #
# temporal ETAS log-likelihood + MLE (lever #1, #5)                           #
# --------------------------------------------------------------------------- #
def etas_loglik(times, mags, mc, t0, t1, mu, K, alpha, c, p):
    """Temporal ETAS log-likelihood over [t0, t1] on a time-sorted catalog.

        lambda(t) = mu + sum_{ti<t} K * exp(alpha*(mi-mc)) / (t-ti+c)^p

    logL = sum_i log lambda(ti) - integral_{t0}^{t1} lambda(s) ds
    Triggering contributions are summed within TRIG_WINDOW_DAYS to bound cost.
    Returns -inf for invalid parameters (caller minimises the negative)."""
    if mu <= 0 or K <= 0 or c <= 0 or p <= 0:
        return -math.inf
    n = len(times)
    om1 = 1.0 - p
    ll = 0.0
    # intensity term: sum over events inside the fitting window
    j_start = 0
    for i in range(n):
        ti = times[i]
        if ti < t0 or ti > t1:
            continue
        while times[j_start] < ti - TRIG_WINDOW_DAYS:
            j_start += 1
        lam = mu
        for j in range(j_start, i):
            dt = ti - times[j]
            if dt <= 0:
                continue
            lam += K * math.exp(alpha * (mags[j] - mc)) * (dt + c) ** (-p)
        if lam <= 0:
            return -math.inf
        ll += math.log(lam)
    # integral term: background + per-trigger productivity integral to t1
    integ = mu * (t1 - t0)
    for j in range(n):
        tj = times[j]
        if tj > t1:
            break
        lo = max(t0, tj)
        a = t1 - tj + c
        bnd = lo - tj + c
        if p == 1.0:
            h = math.log(a) - math.log(bnd)
        else:
            h = (a ** om1 - bnd ** om1) / om1
        integ += K * math.exp(alpha * (mags[j] - mc)) * h
    return ll - integ


def _nelder_mead(f, x0, steps, maxiter=300, tol=1e-5):
    """Minimal Nelder-Mead simplex minimiser (stdlib-only)."""
    nd = len(x0)
    simplex = [list(x0)]
    for i in range(nd):
        p = list(x0)
        p[i] += steps[i]
        simplex.append(p)
    fv = [f(p) for p in simplex]
    for _ in range(maxiter):
        order = sorted(range(nd + 1), key=lambda k: fv[k])
        simplex = [simplex[k] for k in order]
        fv = [fv[k] for k in order]
        if abs(fv[-1] - fv[0]) <= tol * (abs(fv[0]) + abs(fv[-1]) + 1e-12):
            break
        centroid = [sum(simplex[k][d] for k in range(nd)) / nd for d in range(nd)]
        # reflection
        xr = [centroid[d] + (centroid[d] - simplex[-1][d]) for d in range(nd)]
        fr = f(xr)
        if fv[0] <= fr < fv[-2]:
            simplex[-1], fv[-1] = xr, fr
        elif fr < fv[0]:                                   # expansion
            xe = [centroid[d] + 2.0 * (centroid[d] - simplex[-1][d]) for d in range(nd)]
            fe = f(xe)
            simplex[-1], fv[-1] = (xe, fe) if fe < fr else (xr, fr)
        else:                                              # contraction
            xc = [centroid[d] + 0.5 * (simplex[-1][d] - centroid[d]) for d in range(nd)]
            fc = f(xc)
            if fc < fv[-1]:
                simplex[-1], fv[-1] = xc, fc
            else:                                          # shrink
                for k in range(1, nd + 1):
                    simplex[k] = [simplex[0][d] + 0.5 * (simplex[k][d] - simplex[0][d]) for d in range(nd)]
                    fv[k] = f(simplex[k])
    best = min(range(nd + 1), key=lambda k: fv[k])
    return simplex[best], fv[best]


def fit_etas_mle(events, mc, t0=None, t1=None):
    """Fit temporal ETAS (mu, K, alpha, c, p) by MLE. Optimises in log-space
    for the positive params so the simplex stays feasible."""
    t1 = events[-1][1] if t1 is None else t1
    # fit on the recent window only — ETAS params are ~stationary and this
    # bounds the O(N*k) likelihood cost for the box's 15-min timer. Fall back
    # to the full catalog if the recent window is too sparse to fit.
    fit_ev = [e for e in events if e[1] >= t1 - MLE_FIT_DAYS]
    if len(fit_ev) < 200:
        fit_ev = events
    times = [d for _, d, *_ in fit_ev]
    mags = [m for _, _, _, _, m, _, _ in fit_ev]
    if len(times) < 50:
        return None
    t0 = times[0] if t0 is None else max(t0, times[0])
    span = max(1.0, t1 - t0)
    mu0 = 0.5 * len(times) / span                          # half the mean rate as background

    def neg(x):
        lmu, lK, alpha, lc, lp = x
        val = etas_loglik(times, mags, mc, t0, t1,
                          math.exp(lmu), math.exp(lK), alpha, math.exp(lc), math.exp(lp))
        return -val if math.isfinite(val) else 1e18

    x0 = [math.log(mu0), math.log(0.01), 1.0, math.log(0.02), math.log(1.1)]
    steps = [0.5, 0.7, 0.4, 0.7, 0.15]
    xbest, fbest = _nelder_mead(neg, x0, steps, maxiter=400)
    lmu, lK, alpha, lc, lp = xbest
    return {"mu": math.exp(lmu), "K": math.exp(lK), "alpha": alpha,
            "c": math.exp(lc), "p": math.exp(lp), "loglik": -fbest,
            "t0": t0, "t1": t1, "n": len(times)}


# --------------------------------------------------------------------------- #
# spatial forecast: smoothed background (#3) + kernel-spread triggering        #
# --------------------------------------------------------------------------- #
def candidate_cells(events, grid_deg):
    """Cells that have ever hosted an event — the forecast support."""
    cells = {}
    for _, _, lat, lon, _, _, _ in events:
        c = cell_of(lat, lon, grid_deg)
        cells[c] = cells.get(c, 0) + 1
    return cells


def smoothed_background(events, cells, mu_per_day, bw_km=BG_BANDWIDTH_KM, kern=None, fault_dists=None):
    """Distribute the region background rate mu_per_day (events/day, all >= Mc)
    across cells by Gaussian KDE of past seismicity. Cache-accelerated when
    `kern` (per-event [(cell, dx_km, dy_km)]) is given; optional plate-boundary
    floor for near-boundary cells. Returns rate/day per cell."""
    two_h2 = 2.0 * bw_km * bw_km
    w = {}
    if kern is not None:
        for i in range(len(events)):
            for cell, dx, dy in kern[i]:
                wi = math.exp(-0.5 * (dx * dx + dy * dy) / (bw_km * bw_km))
                w[cell] = w.get(cell, 0.0) + wi
    else:
        reach = 3.0 * bw_km / DEG_KM
        pts = [(lat, lon) for _, _, lat, lon, _, _, _ in events]
        for (clat, clon) in cells:
            acc = 0.0
            for (lat, lon) in pts:
                if abs(lat - clat) > reach or abs(((lon - clon + 180) % 360) - 180) > reach:
                    continue
                acc += math.exp(-(_km(clat, clon, lat, lon) ** 2) / two_h2)
            w[(clat, clon)] = acc
    total = sum(w.values())
    if total <= 0:
        return {c: mu_per_day / len(cells) for c in cells}
    lam = {c: mu_per_day * wc / total for c, wc in w.items()}
    if fault_dists:
        floor = FAULT_FLOOR_FRAC * mu_per_day / max(len(cells), 1)
        for c in lam:
            fd = fault_dists.get(c)
            if fd is not None and fd <= FAULT_DIST_KM:
                lam[c] = max(lam[c], floor)
    return lam


def cluster_rate(events, cells, t_now, params, mc,
                 window_days=TRIG_WINDOW_DAYS, bw_km=CLUSTER_BANDWIDTH_KM,
                 kern=None, bearings=None):
    """ETAS triggering rate/day per cell at t_now: each recent event contributes
    K*exp(alpha*(m-mc))*(t_now-t+c)^-p, spread by a Gaussian kernel —
    anisotropic (elongated along the nearest plate-boundary strike) when a
    bearing is known, and halved for deep (slab) mainshocks."""
    K, alpha, c, p = params["K"], params["alpha"], params["c"], params["p"]
    two_h2 = 2.0 * bw_km * bw_km
    reach = 3.0 * bw_km / DEG_KM
    cell_list = list(cells)
    rate = {}
    for i, ev in enumerate(events):
        day, lat, lon, mag = ev[1], ev[2], ev[3], ev[4]
        dep = ev[6] if len(ev) > 6 else None
        if not (t_now - window_days <= day < t_now):
            continue
        g = K * math.exp(alpha * (mag - mc)) * (t_now - day + c) ** (-p)
        if dep is not None and dep >= DEEP_DEPTH_KM:
            g *= DEEP_PRODUCTIVITY
        if g <= 0:
            continue
        near, zw = [], 0.0
        th = bearings.get(i) if bearings else None
        ca, sa = (math.cos(th), math.sin(th)) if th is not None else (None, None)
        if kern is not None:
            for cell, dx, dy in kern[i]:
                if th is None:
                    wgt = math.exp(-0.5 * (dx * dx + dy * dy) / (bw_km * bw_km))
                else:
                    al = dx * ca + dy * sa
                    ac = -dx * sa + dy * ca
                    s_a = ANISO_RATIO * bw_km
                    wgt = math.exp(-0.5 * (al * al / (s_a * s_a) + ac * ac / (bw_km * bw_km)))
                near.append((cell, wgt))
                zw += wgt
        else:
            for cl in cell_list:
                clat, clon = cl
                if abs(lat - clat) > reach or abs(((lon - clon + 180) % 360) - 180) > reach:
                    continue
                wgt = math.exp(-(_km(clat, clon, lat, lon) ** 2) / two_h2)
                near.append((cl, wgt))
                zw += wgt
        if zw <= 0:
            continue
        for cell, wgt in near:
            rate[cell] = rate.get(cell, 0.0) + g * wgt / zw
    return rate


def expected_counts(lam_bg, lam_cl, b, mstar, mc, horizon_days,
                    b_region=None, mc_region=None, mc_global=None):
    """Poisson mean number of M>=mstar events per cell over the horizon.
    Uses per-region (b, Mc) when available, falling back to global."""
    mcg = mc_global if mc_global is not None else mc
    out = {}
    for c in set(lam_bg) | set(lam_cl):
        rb, rmc = cell_b_mc(c, b, b_region or {}, mc_region or {}, mcg)
        frac = p_ge(mstar, rmc, rb)
        out[c] = (lam_bg.get(c, 0.0) + lam_cl.get(c, 0.0)) * frac * horizon_days
    return out


def forecast_probs(expected):
    """P(at least one M>=mstar in horizon) per cell from Poisson mean."""
    return {c: 1.0 - math.exp(-mu) for c, mu in expected.items()}


def median_max_mag(lam_per_day, mc, b, horizon_days):
    """Median of the max-magnitude distribution for a Poisson rate of >=Mc
    events with a GR tail: solve exp(-lam*T*10^(-b*(M-mc))) = 0.5 for M.
    Returns None when no >=Mc event is expected — the answer is then 'below
    Mc with high confidence'."""
    lam_T = lam_per_day * horizon_days
    if lam_T <= 0.0 or not b:
        return None
    return mc - math.log10(math.log(2.0) / lam_T) / b


# --------------------------------------------------------------------------- #
# skill metrics: information gain (#4) + Brier (kept for calibration)          #
# --------------------------------------------------------------------------- #
def poisson_loglik(expected, observed):
    """Sum_c [-mu_c + n_c*log(mu_c)] over cells (drops the n! constant, which
    cancels in model-vs-baseline differences)."""
    ll = 0.0
    for c, mu in expected.items():
        mu = max(mu, 1e-12)
        n = observed.get(c, 0)
        ll += -mu + n * math.log(mu)
    return ll


def brier(pairs):
    if not pairs:
        return None
    return sum((prob - y) ** 2 for prob, y in pairs) / len(pairs)


# --------------------------------------------------------------------------- #
# probability calibration: bin-wise isotonic map                               #
# --------------------------------------------------------------------------- #
def fit_calibration(pairs, n_bins=10):
    """Bin-wise calibration map from (prob, observed) pairs, isotonic-smoothed
    (pool-adjacent-violators) so it stays monotone. Returns [[p_model, p_cal]]
    anchor points — apply_calibration() interpolates between them and clamps
    outside. Rare high-probability forecasts are ~4-5x over-confident in the
    raw Poisson output; this map corrects that empirically."""
    if not pairs or len(pairs) < 100:
        return None
    pairs = sorted(pairs)
    chunk = max(1, len(pairs) // n_bins)
    blocks = []
    for i in range(0, len(pairs), chunk):
        b = pairs[i:i + chunk]
        blocks.append([sum(p for p, _ in b) / len(b), sum(y for _, y in b) / len(b), len(b)])
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][1] > blocks[i + 1][1]:                    # violator: pool
            w1, w2 = blocks[i][2], blocks[i + 1][2]
            y = (blocks[i][1] * w1 + blocks[i + 1][1] * w2) / (w1 + w2)
            blocks[i] = [blocks[i][0], y, w1 + w2]
            del blocks[i + 1]
            if i > 0:
                i -= 1
        else:
            i += 1
    return [[b[0], b[1]] for b in blocks]


def apply_calibration(prob, cal):
    """Piecewise-linear interpolation of the calibration map, clamped at ends."""
    if not cal or prob is None:
        return prob
    if prob <= cal[0][0]:
        return cal[0][1]
    if prob >= cal[-1][0]:
        return cal[-1][1]
    for i in range(len(cal) - 1):
        x0, y0 = cal[i]
        x1, y1 = cal[i + 1]
        if x0 <= prob <= x1:
            return y0 + (prob - x0) * (y1 - y0) / (x1 - x0) if x1 > x0 else y1
    return prob


def backtest(events, mc, b, grid_deg, mstar, horizon_days, params=None, step_days=30.0,
             refit_days=90.0, bw_km=BG_BANDWIDTH_KM):
    """Walk-forward: at each origin, fit/refit background + triggering on the
    past, forecast the next horizon, score by Poisson LL (model vs smoothed
    background) and accumulate a reliability table.

    Speed: kernel geometry is cached per event (computed once for all origins)
    and the temporal ETAS is refit every `refit_days` of origin time (params
    are ~stationary between refits) — the earlier refit-per-origin +
    per-origin-geometry version took ~2h on the box catalog, this ~6 min.

    Returns dict with information gain per earthquake, Brier scores (incl.
    holdout calibration), N-test, reliability, origins, total observed."""
    mstar = max(mstar, mc)                       # can't forecast below completeness
    times = [d for _, d, *_ in events]
    start, end = times[0], times[-1]
    cells = candidate_cells(events, grid_deg)
    kern = kernel_cache(events, cells, grid_deg)
    plates = load_plates()
    bearings = fault_bearings(events, plates) if plates else None
    b_region, mc_region = fit_regions(events, b, mc)
    fault_dists = load_fault_dists()
    origins = []
    t = start + 365.0
    while t + horizon_days <= end:
        origins.append(t)
        t += step_days

    ll_model = ll_bg = 0.0
    n_target = 0
    model_pairs, rel = [], {lb: [0, 0] for lb in REL_BINS[:-1]}
    zs = []
    pr = None
    last_fit = None
    idx = 0                                       # events[:idx] = train (times sorted)
    for t in origins:
        while idx < len(times) and times[idx] < t:
            idx += 1
        if idx < 50:
            continue
        train = events[:idx]
        if params is not None:
            pr = params
        elif pr is None or last_fit is None or t - last_fit >= refit_days:
            pr = fit_etas_mle(train, mc, t0=start, t1=t)
            if pr is None:
                continue
            last_fit = t
        bg_window = [e for e in train if e[1] >= t - BG_WINDOW_DAYS]
        lam_bg = smoothed_background(bg_window, cells, pr["mu"], bw_km=bw_km,
                                     kern=kern, fault_dists=fault_dists)
        lam_cl = cluster_rate(train, cells, t, pr, mc, kern=kern, bearings=bearings)
        exp_model = expected_counts(lam_bg, lam_cl, b, mstar, mc, horizon_days,
                                    b_region, mc_region, mc)
        exp_bg = expected_counts(lam_bg, {}, b, mstar, mc, horizon_days,
                                 b_region, mc_region, mc)
        observed = {}
        for _, day, lat, lon, mag, _, _ in events:
            if t <= day < t + horizon_days and mag >= mstar:
                cc = cell_of(lat, lon, grid_deg)
                observed[cc] = observed.get(cc, 0) + 1
        n_target += sum(observed.values())
        ll_model += poisson_loglik(exp_model, observed)
        ll_bg += poisson_loglik(exp_bg, observed)
        # N-test (Poisson z-score on total counts): detects count
        # over/under-prediction that information gain can miss.
        n_fc = sum(exp_model.values())
        zs.append((sum(observed.values()) - n_fc) / math.sqrt(max(n_fc, 1e-9)))
        probs = forecast_probs(exp_model)
        for c, prob in probs.items():
            y = 1 if observed.get(c, 0) > 0 else 0
            model_pairs.append((prob, y))
            for k, lb in enumerate(REL_BINS[:-1]):
                if lb <= prob < REL_BINS[k + 1]:
                    rel[lb][0] += 1
                    rel[lb][1] += y
                    break
    ig = (ll_model - ll_bg) / n_target if n_target else None
    # calibration: fit the map on the first half of origins (chronological),
    # evaluate the calibrated Brier on the held-out second half — honest skill.
    half = len(model_pairs) // 2
    cal = fit_calibration(model_pairs[:half])
    brier_raw = brier(model_pairs[half:])
    brier_cal = brier([(apply_calibration(p, cal), y) for p, y in model_pairs[half:]])
    return {"ig_per_quake": ig, "ll_model": ll_model, "ll_bg": ll_bg,
            "brier": brier(model_pairs), "brier_holdout_raw": brier_raw,
            "brier_holdout_cal": brier_cal, "calibration": cal,
            "n_z_mean": sum(zs) / len(zs) if zs else None,
            "n_fail_frac": sum(1 for z in zs if abs(z) > 2) / len(zs) if zs else None,
            "reliability": rel,
            "origins": len(origins), "n_target": n_target}


# --------------------------------------------------------------------------- #
# current forecast snapshot (used by ingest/run_all.py)                        #
# --------------------------------------------------------------------------- #
def aftershock_watch(events, mc, b, params, b_region=None,
                     min_mag=AFT_MIN_MAG, window_days=AFT_WINDOW_DAYS,
                     horizon_days=AFT_HORIZON_DAYS, top_n=10):
    """Computed aftershock watch (Båth's law made predictive): for each recent
    M>=min_mag mainshock, P(at least one aftershock >= M-1 within horizon) via
    the fitted Omori trigger rate integrated over the horizon and the GR
    fraction of aftershocks above M-1. Deep (slab) mainshocks get the reduced
    productivity factor; region b used where known."""
    K, alpha, c, p = params["K"], params["alpha"], params["c"], params["p"]
    t_now = events[-1][1]
    q = 1.0 - p
    out = []
    for ev in events:
        day, lat, lon, mag, dep = ev[1], ev[2], ev[3], ev[4], ev[6]
        if mag < min_mag or day < t_now - window_days:
            continue
        d_ago = t_now - day
        # integrate the decaying trigger rate over the NEXT horizon days
        # (i.e. [d_ago, d_ago+horizon] since the mainshock) — not [0, horizon],
        # which would ignore Omori decay for sequences already in progress.
        if abs(q) < 1e-9:
            integ = math.log((d_ago + horizon_days + c) / (d_ago + c))
        else:
            integ = ((d_ago + horizon_days + c) ** q - (d_ago + c) ** q) / q
        n_aft = K * math.exp(alpha * (mag - mc)) * integ
        if dep is not None and dep >= DEEP_DEPTH_KM:
            n_aft *= DEEP_PRODUCTIVITY
        rn = region_of(lat, lon)
        rb = (rn and (b_region or {}).get(rn)) or b
        frac = p_ge(mag - 1.0, mc, rb)
        prob = 1.0 - math.exp(-n_aft * frac)
        out.append({"lat": round(lat, 1), "lon": round(lon, 1), "mag": mag,
                    "days_ago": round(d_ago, 1), "p_aft": round(prob, 4)})
    return sorted(out, key=lambda x: -x["p_aft"])[:top_n]


def forecast_snapshot(events, mc, b, grid_deg, mstar, horizons, params=None, cal=None):
    """One MLE fit + one background/trigger build, forecasts at every horizon
    in `horizons` (they share lam_bg/lam_cl — only the Poisson mean × horizon
    differs). Returns (params, {horizon: [top cells]}) with calibrated
    probabilities, per-region (b, Mc), and the median max magnitude per cell."""
    mstar = max(mstar, mc)                       # can't forecast below completeness
    pr = params or fit_etas_mle(events, mc)
    if pr is None:
        raise SystemExit("ETAS MLE failed — need more events")
    cells = candidate_cells(events, grid_deg)
    t_now = events[-1][1]
    b_region, mc_region = fit_regions(events, b, mc)
    kern = kernel_cache(events, cells, grid_deg)
    plates = load_plates()
    bearings = fault_bearings(events, plates) if plates else None
    bg_window = [e for e in events if e[1] >= t_now - BG_WINDOW_DAYS]
    lam_bg = smoothed_background(bg_window, cells, pr["mu"], kern=kern,
                                 fault_dists=load_fault_dists())
    lam_cl = cluster_rate(events, cells, t_now, pr, mc, kern=kern, bearings=bearings)
    out = {}
    for h in horizons:
        exp = expected_counts(lam_bg, lam_cl, b, mstar, mc, h, b_region, mc_region, mc)
        probs = forecast_probs(exp)
        top = sorted(probs.items(), key=lambda kv: -kv[1])[:10]
        out[h] = [{"lat": c[0], "lon": c[1],
                   "prob": round(apply_calibration(p, cal), 6),
                   "mmed": (round(median_max_mag(lam_bg.get(c, 0.0) + lam_cl.get(c, 0.0),
                                                 mc, b, h), 2) or None)}
                  for c, p in top]
    return pr, out


def bootstrap_etas(events, mc, n_boot=50):
    """Bootstrap the MLE fit: resample events with replacement, refit, return
    param percentiles [p16, p50, p84] for honest forecast uncertainty. Slow
    (~n_boot MLE fits) — run via --bootstrap or a daily job, not every cycle."""
    import random
    rng = random.Random(42)
    fits = []
    for _ in range(n_boot):
        sample = [events[rng.randrange(len(events))] for _ in range(len(events))]
        pr = fit_etas_mle(sample, mc)
        if pr:
            fits.append(pr)
    if len(fits) < 10:
        return None
    out = {}
    for k in ("mu", "K", "alpha", "c", "p"):
        vals = sorted(f[k] for f in fits)
        out[k] = [vals[len(vals) // 6], vals[len(vals) // 2], vals[(5 * len(vals)) // 6]]
    return out


def main():
    ap = argparse.ArgumentParser(description="ETAS forecast (MLE + smoothed background + info gain)")
    ap.add_argument("--db", default="ingest/data/earthquakes.db")
    ap.add_argument("--mc", type=float, default=None)
    ap.add_argument("--mstar", type=float, default=None, help="forecast threshold magnitude (default: catalog Mc)")
    ap.add_argument("--horizon", type=float, default=7.0, help="forecast horizon (days)")
    ap.add_argument("--grid", type=float, default=1.0, help="grid cell size (deg)")
    ap.add_argument("--no-backtest", action="store_true", help="skip the walk-forward skill test")
    ap.add_argument("--bootstrap", type=int, default=0, metavar="N",
                    help="bootstrap the ETAS fit N times for param uncertainty (slow)")
    ap.add_argument("--bw-sweep", action="store_true",
                    help="sweep background KDE bandwidth and report IG per value")
    args = ap.parse_args()

    conn = sqlite3.connect(args.db)
    mc = args.mc or estimate_mc_maxc([r[0] for r in conn.execute("SELECT mag FROM events WHERE mag IS NOT NULL")])
    events = load_events(conn, mc)
    if len(events) < 50:
        print("fewer than 50 events >= Mc — backfill more first", file=sys.stderr)
        raise SystemExit(1)
    if args.mstar is None:
        args.mstar = round(mc, 1)                # forecast at completeness by default
    types = [ev[5] for ev in events]
    b = fit_b([ev[4] for ev in events], types) or 1.0

    print("== model setup ==\n")
    print(f"  catalog: {len(events)} events >= Mc={mc:.2f}, b={b:.3f}")
    b_region, mc_region = fit_regions(events, b, mc)
    if b_region or mc_region:
        print("  per-region (b, Mc):")
        for name, *_ in REGIONS_B:
            rb = b_region.get(name)
            rmc = mc_region.get(name)
            if rb or rmc:
                print(f"    {name:18s} b={rb if rb is not None else float('nan'):.3f}"
                      f"  Mc={rmc if rmc is not None else float('nan'):.2f}")
        print()
    print(f"  target : P(M>={args.mstar} within {args.horizon:g}d), grid={args.grid} deg\n")

    print("  fitting temporal ETAS by MLE (Nelder-Mead)...")
    pr = fit_etas_mle(events, mc)
    if pr is None:
        raise SystemExit("MLE failed")
    print(f"  ETAS: mu={pr['mu']:.4f}/day  K={pr['K']:.4f}  alpha={pr['alpha']:.3f}  "
          f"c={pr['c']:.4f}  p={pr['p']:.3f}   (logL={pr['loglik']:.1f})\n")

    if not args.no_backtest:
        print("  walk-forward backtest (kernel cache + refit every 90d)...")
        bt = backtest(events, mc, b, args.grid, args.mstar, args.horizon)
        print(f"\n== backtest ({bt['origins']} origins, {bt['n_target']} target events) ==\n")
        if bt["ig_per_quake"] is not None:
            print(f"  information gain / earthquake vs smoothed background : {bt['ig_per_quake']:+.4f} nats")
            print(f"    (> 0 means the ETAS clustering term adds real skill)")
        print(f"  Poisson logL  model / background : {bt['ll_model']:.1f} / {bt['ll_bg']:.1f}")
        print(f"  Brier (calibration)              : {bt['brier']}")
        if bt.get("brier_holdout_raw") is not None:
            print(f"  Brier  holdout raw / calibrated  : {bt['brier_holdout_raw']:.6f} / {bt['brier_holdout_cal']:.6f}"
                  f"  (cal map fit on first half of origins)")
        if bt.get("n_z_mean") is not None:
            print(f"  N-test  mean z / |z|>2 fraction  : {bt['n_z_mean']:+.3f} / {bt['n_fail_frac'] * 100:.1f}%")
        print("\n  reliability (forecast bin -> observed frequency):\n")
        print(f"    {'bin':>12}  {'n':>7}  {'observed':>9}")
        for k, lb in enumerate(REL_BINS[:-1]):
            n, hits = bt["reliability"][lb]
            hi = REL_BINS[k + 1]
            obs = hits / n if n else float("nan")
            print(f"    {lb:.2f}-{hi:.2f}  {n:7d}  {obs:9.3f}")
        print()

        if bt.get("calibration"):
            CAL_FILE.write_text(json.dumps(
                {"fitted_at": now_iso(), "mstar": args.mstar, "horizon_days": args.horizon,
                 "n_pairs": bt["n_target"], "map": [[round(x, 6), round(y, 6)] for x, y in bt["calibration"]]},
                indent=2))
            print(f"  calibration map -> {CAL_FILE.name} ({len(bt['calibration'])} anchors)\n")

    if args.bw_sweep:
        print("  background bandwidth sweep (IG per bandwidth, walk-forward)...")
        for bw in (50.0, 75.0, 100.0, 150.0):
            bt_bw = backtest(events, mc, b, args.grid, args.mstar, args.horizon, bw_km=bw)
            ig_bw = bt_bw["ig_per_quake"]
            print(f"    bw={bw:6.1f} km : IG {ig_bw if ig_bw is not None else float('nan'):+.4f} nats"
                  f"  ({bt_bw['origins']} origins)")
        print()

    if args.bootstrap:
        print(f"  bootstrapping the ETAS fit ({args.bootstrap} resamples)...")
        ci = bootstrap_etas(events, mc, args.bootstrap)
        if ci:
            print("  param uncertainty [p16, p50, p84]:")
            for k, (lo, med, hi) in ci.items():
                print(f"    {k:5s}: {lo:.4g}  {med:.4g}  {hi:.4g}")
        else:
            print("  bootstrap failed (too few valid refits)")
        print()

    print("  building multi-horizon forecast...")
    horizons = [1.0, 7.0, 30.0]
    cal = None
    if CAL_FILE.exists():
        try:
            cal = json.loads(CAL_FILE.read_text()).get("map")
        except (json.JSONDecodeError, AttributeError):
            cal = None
    pr, by_hz = forecast_snapshot(events, mc, b, args.grid, args.mstar, horizons, params=pr, cal=cal)
    watch = aftershock_watch(events, mc, b, pr, b_region)
    for h in horizons:
        label = f"{int(h)}d" if h >= 1 else f"{h * 24:g}h"
        print(f"== current forecast: top cells, P(M>={args.mstar} in {label}) ==\n")
        for cell in by_hz[h][:5]:
            mm = cell["mmed"]
            print(f"  ({cell['lat']:6.1f}, {cell['lon']:7.1f}):  {cell['prob'] * 100:6.2f}%"
                  f"   E[Mmax] {mm if mm is not None else '—'}")
        print()
    print("== aftershock watch: P(aftershock >= M-1 in 7d), recent M>=6.5 mains ==\n")
    if not watch:
        print("  (none in the last 90d)")
    for a in watch[:5]:
        print(f"  M{a['mag']:.1f} · {a['days_ago']:5.1f}d ago · ({a['lat']:6.1f}, {a['lon']:7.1f}):  {a['p_aft'] * 100:5.1f}%")


if __name__ == "__main__":
    main()
