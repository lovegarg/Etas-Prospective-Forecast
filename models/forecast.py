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
BG_WINDOW_DAYS = 5.0 * 365.25                # smoothed-background climatology window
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


def now_iso():
    return datetime.now(tz=timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# data loading                                                                #
# --------------------------------------------------------------------------- #
def load_events(conn, min_mag):
    """Full catalog >= min_mag as (event_id, day, lat, lon, mag, mag_type),
    time-sorted. ETAS uses every event as a potential trigger."""
    q = ("SELECT event_id, epoch_ms, lat, lon, mag, mag_type FROM events "
         "WHERE mag IS NOT NULL AND epoch_ms IS NOT NULL AND mag >= ? "
         "AND event_type = 'earthquake'")
    rows = [(e, ms / 86400000.0 - EPOCH_OFFSET_DAYS, la, lo, m, mt)
            for e, ms, la, lo, m, mt in conn.execute(q, (min_mag,))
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
    times = [d for _, d, _, _, _, _ in fit_ev]
    mags = [m for _, _, _, _, m, _ in fit_ev]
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
    for _, _, lat, lon, _, _ in events:
        c = cell_of(lat, lon, grid_deg)
        cells[c] = cells.get(c, 0) + 1
    return cells


def smoothed_background(events, cells, mu_per_day, bw_km=BG_BANDWIDTH_KM):
    """Distribute the region background rate mu_per_day (events/day, all >= Mc)
    across cells by Gaussian KDE of past seismicity. Returns rate/day per cell."""
    two_h2 = 2.0 * bw_km * bw_km
    reach = 3.0 * bw_km / DEG_KM
    pts = [(lat, lon) for _, _, lat, lon, _, _ in events]
    w = {}
    total = 0.0
    for (clat, clon) in cells:
        acc = 0.0
        for (lat, lon) in pts:
            if abs(lat - clat) > reach or abs(((lon - clon + 180) % 360) - 180) > reach:
                continue
            acc += math.exp(-(_km(clat, clon, lat, lon) ** 2) / two_h2)
        w[(clat, clon)] = acc
        total += acc
    if total <= 0:
        return {c: mu_per_day / len(cells) for c in cells}
    return {c: mu_per_day * wc / total for c, wc in w.items()}


def cluster_rate(events, cells, t_now, params, mc,
                 window_days=TRIG_WINDOW_DAYS, bw_km=CLUSTER_BANDWIDTH_KM):
    """ETAS triggering rate/day per cell at t_now: each recent event contributes
    K*exp(alpha*(m-mc))*(t_now-t+c)^-p, spread spatially by a Gaussian kernel."""
    K, alpha, c, p = params["K"], params["alpha"], params["c"], params["p"]
    two_h2 = 2.0 * bw_km * bw_km
    reach = 3.0 * bw_km / DEG_KM
    cell_list = list(cells)
    rate = {cl: 0.0 for cl in cell_list}
    for _, day, lat, lon, mag, _ in events:
        if not (t_now - window_days <= day < t_now):
            continue
        g = K * math.exp(alpha * (mag - mc)) * (t_now - day + c) ** (-p)
        if g <= 0:
            continue
        near, zw = [], 0.0
        for cl in cell_list:
            clat, clon = cl
            if abs(lat - clat) > reach or abs(((lon - clon + 180) % 360) - 180) > reach:
                continue
            wgt = math.exp(-(_km(clat, clon, lat, lon) ** 2) / two_h2)
            near.append((cl, wgt))
            zw += wgt
        if zw <= 0:
            continue
        for cl, wgt in near:
            rate[cl] += g * wgt / zw
    return rate


def expected_counts(lam_bg, lam_cl, b, mstar, mc, horizon_days):
    """Poisson mean number of M>=mstar events per cell over the horizon."""
    frac = p_ge(mstar, mc, b)
    return {c: (lam_bg.get(c, 0.0) + lam_cl.get(c, 0.0)) * frac * horizon_days
            for c in set(lam_bg) | set(lam_cl)}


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


def backtest(events, mc, b, grid_deg, mstar, horizon_days, params=None, step_days=30.0):
    """Walk-forward: at each origin, fit/refit background + triggering on the
    past, forecast the next horizon, score by Poisson LL (model vs smoothed
    background) and accumulate a reliability table.

    Returns dict with information gain per earthquake, Brier scores, reliability,
    origins, and total observed target events."""
    mstar = max(mstar, mc)                       # can't forecast below completeness
    times = [d for _, d, _, _, _, _ in events]
    start, end = times[0], times[-1]
    cells = candidate_cells(events, grid_deg)
    origins = []
    t = start + 365.0
    while t + horizon_days <= end:
        origins.append(t)
        t += step_days

    ll_model = ll_bg = 0.0
    n_target = 0
    model_pairs, rel = [], {lb: [0, 0] for lb in REL_BINS[:-1]}
    zs = []
    for t in origins:
        train = [e for e in events if e[1] < t]
        if len(train) < 50:
            continue
        pr = params or fit_etas_mle(train, mc, t0=start, t1=t)
        if pr is None:
            continue
        mu_day = pr["mu"]
        bg_window = [e for e in train if e[1] >= t - BG_WINDOW_DAYS]
        lam_bg = smoothed_background(bg_window, cells, mu_day)
        lam_cl = cluster_rate(train, cells, t, pr, mc)
        exp_model = expected_counts(lam_bg, lam_cl, b, mstar, mc, horizon_days)
        exp_bg = expected_counts(lam_bg, {}, b, mstar, mc, horizon_days)
        observed = {}
        for _, day, lat, lon, mag, _ in events:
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
def aftershock_watch(events, mc, b, params,
                     min_mag=AFT_MIN_MAG, window_days=AFT_WINDOW_DAYS,
                     horizon_days=AFT_HORIZON_DAYS, top_n=10):
    """Computed aftershock watch (Båth's law made predictive): for each recent
    M>=min_mag mainshock, P(at least one aftershock >= M-1 within horizon) via
    the fitted Omori trigger rate integrated over the horizon and the GR
    fraction of aftershocks above M-1."""
    K, alpha, c, p = params["K"], params["alpha"], params["c"], params["p"]
    t_now = events[-1][1]
    q = 1.0 - p
    out = []
    for _, day, lat, lon, mag, _ in events:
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
        frac = p_ge(mag - 1.0, mc, b)
        prob = 1.0 - math.exp(-n_aft * frac)
        out.append({"lat": round(lat, 1), "lon": round(lon, 1), "mag": mag,
                    "days_ago": round(d_ago, 1), "p_aft": round(prob, 4)})
    return sorted(out, key=lambda x: -x["p_aft"])[:top_n]


def forecast_snapshot(events, mc, b, grid_deg, mstar, horizons, params=None, cal=None):
    """One MLE fit + one background/trigger build, forecasts at every horizon
    in `horizons` (they share lam_bg/lam_cl — only the Poisson mean × horizon
    differs). Returns (params, {horizon_label: [top cells]}) with calibrated
    probabilities and the median max magnitude per cell."""
    mstar = max(mstar, mc)                       # can't forecast below completeness
    pr = params or fit_etas_mle(events, mc)
    if pr is None:
        raise SystemExit("ETAS MLE failed — need more events")
    cells = candidate_cells(events, grid_deg)
    t_now = events[-1][1]
    bg_window = [e for e in events if e[1] >= t_now - BG_WINDOW_DAYS]
    lam_bg = smoothed_background(bg_window, cells, pr["mu"])
    lam_cl = cluster_rate(events, cells, t_now, pr, mc)
    out = {}
    for h in horizons:
        exp = expected_counts(lam_bg, lam_cl, b, mstar, mc, h)
        probs = forecast_probs(exp)
        top = sorted(probs.items(), key=lambda kv: -kv[1])[:10]
        out[h] = [{"lat": c[0], "lon": c[1],
                   "prob": round(apply_calibration(p, cal), 6),
                   "mmed": (round(median_max_mag(lam_bg.get(c, 0.0) + lam_cl.get(c, 0.0),
                                                 mc, b, h), 2) or None)}
                  for c, p in top]
    return pr, out


def main():
    ap = argparse.ArgumentParser(description="ETAS forecast (MLE + smoothed background + info gain)")
    ap.add_argument("--db", default="ingest/data/earthquakes.db")
    ap.add_argument("--mc", type=float, default=None)
    ap.add_argument("--mstar", type=float, default=None, help="forecast threshold magnitude (default: catalog Mc)")
    ap.add_argument("--horizon", type=float, default=7.0, help="forecast horizon (days)")
    ap.add_argument("--grid", type=float, default=1.0, help="grid cell size (deg)")
    ap.add_argument("--no-backtest", action="store_true", help="skip the walk-forward skill test")
    args = ap.parse_args()

    conn = sqlite3.connect(args.db)
    mc = args.mc or estimate_mc_maxc([r[0] for r in conn.execute("SELECT mag FROM events WHERE mag IS NOT NULL")])
    events = load_events(conn, mc)
    if len(events) < 50:
        print("fewer than 50 events >= Mc — backfill more first", file=sys.stderr)
        raise SystemExit(1)
    if args.mstar is None:
        args.mstar = round(mc, 1)                # forecast at completeness by default
    types = [mt for _, _, _, _, _, mt in events]
    b = fit_b([m for _, _, _, _, m, _ in events], types) or 1.0

    print("== model setup ==\n")
    print(f"  catalog: {len(events)} events >= Mc={mc:.2f}, b={b:.3f}")
    print(f"  target : P(M>={args.mstar} within {args.horizon:g}d), grid={args.grid} deg\n")

    print("  fitting temporal ETAS by MLE (Nelder-Mead)...")
    pr = fit_etas_mle(events, mc)
    if pr is None:
        raise SystemExit("MLE failed")
    print(f"  ETAS: mu={pr['mu']:.4f}/day  K={pr['K']:.4f}  alpha={pr['alpha']:.3f}  "
          f"c={pr['c']:.4f}  p={pr['p']:.3f}   (logL={pr['loglik']:.1f})\n")

    if not args.no_backtest:
        print("  walk-forward backtest (refit per origin)...")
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

    print("  building multi-horizon forecast...")
    horizons = [1.0, 7.0, 30.0]
    cal = None
    if CAL_FILE.exists():
        try:
            cal = json.loads(CAL_FILE.read_text()).get("map")
        except (json.JSONDecodeError, AttributeError):
            cal = None
    pr, by_hz = forecast_snapshot(events, mc, b, args.grid, args.mstar, horizons, params=pr, cal=cal)
    watch = aftershock_watch(events, mc, b, pr)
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
