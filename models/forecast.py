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
import os
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "ingest"))
sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

from decluster import estimate_mc_maxc
from geodata import EPOCH

EPOCH_OFFSET_DAYS = EPOCH.timestamp() / 86400.0
MODERN_ERA_YEAR = 2010.0                       # completeness audit: post-2010 = the
                                               # uncontaminated modern network
MODERN_ERA_DAY = (MODERN_ERA_YEAR - 1970.0) * 365.25 - EPOCH_OFFSET_DAYS

BBOX = (-90.0, 90.0, -180.0, 180.0)           # full world — the poles are aseismic
                                              # (no events -> no cells -> no memory cost)
BG_WINDOW_DAYS = 100.0 * 365.25              # background climatology: full catalog
                                             # (M>=5.5 backfilled to 1964, M>=4.5 modern from 2010)
TRIG_WINDOW_DAYS = 500.0                      # aftershock triggering lookback (cost bound)
MLE_FIT_DAYS = 3.0 * 365.25                   # fit temporal ETAS on the recent window (cost bound; params ~stationary)
BG_BANDWIDTH_KM = 75.0                        # background KDE bandwidth
CLUSTER_BANDWIDTH_KM = 30.0                   # aftershock spatial spread
DEG_KM = 111.19                               # km per degree (great-circle)
REL_BINS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.01]
MOMENT_TYPES = ("mww", "mwc", "mwb", "mwr", "mwb_mwr")
# Scordilis (2006) global moment-magnitude conversions: mb and Ms saturate and
# would bias ETAS productivity (exp(alpha*(m-mc))) and the rate integrals if fed
# raw. Homogenize every event to an Mw-equivalent so one scale drives triggering.
MW_POLICY = 4.5                                # forecast target: BELOW the rate stratum
#                                                (5.5) — the GR ratio p_ge extrapolates the
#                                                >=5.5 rate down to M>=4.5 (the M4.5/7d band
#                                                is where clustering skill is measurable and
#                                                the event counts support calibration);
#                                                sub-5.5 events (M>=4.5 ComCat backfill from
#                                                2010) enter via the spatial climatology,
#                                                candidate cells, and observed counts
MAG_BIN = 0.1                                  # catalog magnitude bin width (Utsu dm/2 correction in fit_b)
BACKFILL_MC = 5.5                              # stratum complete since 1964 (backfill floor):
#                                                rate inference must not open below it — the
#                                                sub-5.5 events from rolling live polls are patchy
#                                                (33-103/yr, zero in 2024-25), so a MAXC pulled
#                                                under the floor by live M2.5+ polls would run
#                                                rate inference over an era with a hole in it
AFT_MIN_MAG = 6.5                             # aftershock watch: mainshocks at/above
AFT_WINDOW_DAYS = 90.0                        # ...and within this lookback
AFT_HORIZON_DAYS = 7.0                        # ...get P(aftershock >= M-1 within this)
REGIONAL_TOP_N = 2                            # per-region cells published alongside the
                                              # global top-10 (see forecast_snapshot) so a
                                              # zoomed regional view is never empty just
                                              # because one distant swarm owns the top-10
CAL_FILE = Path(__file__).parent / "calibration.json"
SKILL_FILE = Path(__file__).parent / "skill.json"    # walk-forward skill for the dashboard
DEEP_DEPTH_KM = 70.0                         # depth covariate: at/below this ...
DEEP_PRODUCTIVITY = 0.5                       # ...mainshocks trigger half as many aftershocks
ANISO_RATIO = 2.5                             # aftershock kernel elongated along fault strike
FAULT_CELLS_FILE = Path(__file__).parent.parent / "ingest" / "data" / "fault_cells.json"
PLATES_FILE = Path(__file__).parent.parent / "ingest" / "data" / "plates_pb2002.json"
STRAIN_CELLS_FILE = Path(__file__).parent.parent / "ingest" / "data" / "strain_cells.json"
FAULT_DIST_KM = 150.0                         # background floor for cells within this of a plate boundary
FAULT_FLOOR_FRAC = 0.5                        # ...floor = this fraction of the mean cell rate
STRAIN_MIN_INV = 10.0                         # GPS strain-rate floor (Kreemer GSRM): cells with second
STRAIN_FULL_INV = 50.0                        # invariant above this (nanostrain/yr) get a background floor,
STRAIN_FLOOR_FRAC = 0.5                       # scaled linearly up to full at STRAIN_FULL_INV
RECENT_BG_DAYS = 90.0                         # adaptive background: last 90d of seismicity
RECENT_BG_WEIGHT = 0.25                       # default blend (fitted per backtest as recent_weight)
RECENT_BG_KM = 50.0                           # ...sharper bandwidth than the climatology's
RECENT_BG_TAU = 30.0                          # ...exponential recency decay (Omori-like)
REFINE_KM = 150.0                             # cells within this of a plate boundary use 0.5-deg cells
COULOMB_MIN_MAG = 6.0                         # stress-lobe weighting for mainshocks at/above
COULOMB_LOBE = 0.35                           # ...lobe amplitude (along-strike + perpendicular boost)
B_ANOMALY_WINDOW_DAYS = 90.0                  # foreshock covariate: local b over the recent window
B_ANOMALY_MIN_N = 8                           # ...needs this many events in a cell to judge
B_ANOMALY_DROP_REF = 0.3                      # ...a b-drop of this much hits full boost
B_ANOMALY_BOOST = 0.5                         # ...max ETAS-term multiplier (1 + boost)
STACK_P_SCALE = 1e3                           # log10(1 + rate*scale) features for the ML stack
STACK_P_CLIP = 1e-6                           # logit clip floor for the Poisson-prob feature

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

# Kagan (1991, 2002) tapered-GR corner magnitudes per region: the seismic-moment
# distribution decays exponentially past the corner, so a straight GR line
# hard-extrapolated past M7.5 mis-states the M7-8 range that dominates the
# M-test (overstates ridge/transform rates, understates subduction excess).
# Subduction shows no corner below ~M8.7 (Kagan 2002); continental collision
# hosts M8+; mixed transform/collision regimes sit lower. Unlisted areas
# (mid-ocean ridges, oceanic transforms, diffuse interiors) fall back to the
# whole-catalog corner.
CORNER_MC_GLOBAL = 7.7        # whole-catalog corner (Kagan 2002)
CORNER_MC_REGION = {
    "japan-kuril": 8.7, "kamchatka": 8.7, "alaska-aleutian": 8.7,
    "cascadia-calif": 8.7, "mexico-centam": 8.7, "south-america": 8.7,
    "indonesia-phil": 8.7, "tonga-kermadec": 8.7, "tonga-kermadec-e": 8.7,
    "solomon-vanuatu": 8.7,                    # circum-Pacific subduction
    "himalaya": 8.0,                           # continental collision
    "med-turkey": 7.5, "caribbean": 7.5,       # transform + subduction mixes
}


def now_iso():
    return datetime.now(tz=timezone.utc).isoformat()


def _sanitize(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _sanitize(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_sanitize(v) for v in x]
    return x


def atomic_write_text(path, text):
    """Write via a temp file + os.replace so a concurrent reader (the API
    reads forecast.json/calibration.json per request, mid-run) never sees a
    torn file — torn reads produce intermittent 500s or silent fallbacks."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


# --------------------------------------------------------------------------- #
# data loading                                                                #
# --------------------------------------------------------------------------- #
def to_mw(mag, mag_type):
    """Homogenize a magnitude to an Mw-equivalent (Scordilis 2006). Moment-tensor
    types pass through; mb and Ms (which saturate) are converted so ETAS
    productivity and rates run on one consistent scale. ml/unknown left as-is."""
    if mag is None:
        return mag
    t = (mag_type or "").lower()
    if t == "mb":                                 # valid 3.5 <= mb <= 6.2
        return 0.85 * mag + 1.03
    if t == "ms":                                 # two-branch Ms->Mw
        return 0.67 * mag + 2.07 if mag <= 6.1 else 0.99 * mag + 0.08
    return mag                                     # mw/mww/mwc/mwb/mwr/ml/unknown


def homogenized_mc(conn):
    """Mc (MAXC) computed on Mw-homogenized magnitudes of earthquakes only, so
    the completeness threshold matches the scale the forecast runs on — floored
    at the backfill stratum (BACKFILL_MC): the catalog is only complete to
    ~5.5 across its full span (1964+ backfill), and the sub-5.5 events
    sprinkled by rolling live polls are patchy (33-103/yr, zero in 2024-25),
    so a MAXC pulled under the floor by live M2.5+ polls would run rate
    inference over an era with a hole in it."""
    mags = [to_mw(m, mt) for m, mt in conn.execute(
        "SELECT mag, mag_type FROM events "
        "WHERE mag IS NOT NULL AND event_type = 'earthquake'")]
    return max(estimate_mc_maxc(mags), BACKFILL_MC)


def load_events(conn, min_mag):
    """Full catalog >= min_mag (Mw-homogenized) as (event_id, day, lat, lon, mag,
    mag_type, depth_km), time-sorted. ETAS uses every event as a potential
    trigger. Magnitudes are homogenized to Mw (see to_mw) before filtering so mb/
    Ms saturation does not distort triggering; the SQL floor is set below Mc to
    avoid clipping events that convert upward across the threshold."""
    q = ("SELECT event_id, epoch_ms, lat, lon, mag, mag_type, depth_km FROM events "
         "WHERE mag IS NOT NULL AND epoch_ms IS NOT NULL AND mag >= ? "
         "AND event_type = 'earthquake'")
    floor = min_mag - 0.6                          # widest downward conversion (Ms)
    rows = [(e, ms / 86400000.0 - EPOCH_OFFSET_DAYS, la, lo, mw, mt, dep)
            for e, ms, la, lo, m, mt, dep in conn.execute(q, (floor,))
            for mw in (to_mw(m, mt),)
            if mw >= min_mag and BBOX[0] <= la <= BBOX[1] and BBOX[2] <= lo <= BBOX[3]]
    rows.sort(key=lambda r: r[1])
    return rows


def load_roles(conn):
    return {e: role for e, role in conn.execute("SELECT event_id, role FROM event_clusters")}


def cell_of(lat, lon, grid_deg):
    """Adaptive cell: 0.5-deg sub-cell where the 1.0-deg parent lies within
    REFINE_KM of a plate boundary (risk concentrates there — sharper maps),
    1.0-deg elsewhere. grid_deg != 1.0 keeps the uniform lattice."""
    minlat, _, minlon, _ = BBOX
    clat = round((lat - minlat) / grid_deg) * grid_deg + minlat + grid_deg / 2
    clon = round((lon - minlon) / grid_deg) * grid_deg + minlon + grid_deg / 2
    key = (round(clat, 2), round(clon, 2))
    if grid_deg == 1.0 and key in _refined_set():
        h = grid_deg / 2
        fl = round((lat - minlat) / h) * h + minlat + h / 2
        fo = round((lon - minlon) / h) * h + minlon + h / 2
        return (round(fl, 2), round(fo, 2))
    return key


_refined = None


def _refined_set():
    """Set of 1.0-deg cell keys to refine to 0.5-deg: cells whose centre lies
    within REFINE_KM of a plate-boundary vertex. Computed once (lazy)."""
    global _refined
    if _refined is None:
        _refined = set()
        plates = load_plates()
        if plates:
            pad = int(REFINE_KM / DEG_KM) + 2
            for f in plates.get("features", []):
                g = f.get("geometry", {})
                lines = (g.get("coordinates", []) if g.get("type") == "MultiLineString"
                         else [g.get("coordinates", [])])
                for line in lines:
                    for p in line:
                        la, lo = p[1], p[0]
                        if not (BBOX[0] - 2 <= la <= BBOX[1] + 2):
                            continue
                        ia = math.floor(la - BBOX[0])
                        io = math.floor(lo - BBOX[2])
                        for i in range(-pad, pad + 1):
                            for j in range(-pad, pad + 1):
                                c = (round(BBOX[0] + ia + i + 0.5, 2),
                                     round(BBOX[2] + io + j + 0.5, 2))
                                if _km(c[0], c[1], la, lo) <= REFINE_KM:
                                    _refined.add(c)
    return _refined


def fit_b(mags, mag_types=None, min_n=30):
    """Gutenberg-Richter b-value: Aki (1965) MLE with the Utsu (1966) dm/2
    rounding correction. Catalog magnitudes are binned to MAG_BIN, so the
    effective threshold sits half a bin below the smallest reported magnitude;
    plain Aki biases b high and thins the large-event tail. Moment-tensor
    types only when given."""
    if mag_types is not None:
        mags = [m for m, t in zip(mags, mag_types) if t in MOMENT_TYPES]
    n = len(mags)
    if n < min_n:
        return None
    mean_m = sum(mags) / n
    mc = min(mags)
    if mean_m - mc <= 0.05:
        return None
    return math.log10(math.e) / (mean_m - (mc - MAG_BIN / 2.0))


def p_ge(mstar, mc, b, corner=None):
    """Tapered Gutenberg-Richter RATIO of events at/above mstar relative to the
    rate stratum at completeness mc: straight GR 10^(-b*(m-mc)) up to the
    corner magnitude, then exponential decay in MOMENT space past it (M ∝
    10^(1.5 m)). `corner` is the per-regime corner magnitude (region_corner);
    None falls back to the global corner. For mstar BELOW the rate stratum
    (the two-stratum design: rates inferred on the >=mc backfill, target
    below it) the ratio extrapolates UP — 10^(+b*(mc-mstar)) — with no corner
    taper (the taper acts above mc). Straight-GR extrapolation one unit below
    completeness is the standard hazard practice; the walk-forward N/M-tests
    at the target judge the level. Returns 0 when b is unknown."""
    if not b:
        return 0.0
    dm = mstar - mc
    if dm <= 0.0:
        if dm == 0.0:
            return 1.0
        # level correction (#4): the deconvolved band rate implies a higher
        # effective b below completeness — the factor enters as a b-increment
        # (b_eff = b + log10(BAND_FACTOR)), continuous at the boundary, and
        # makes the implied band rate reproduce the deconvolved observed rate
        # exactly. BAND_FACTOR defaults to 1.0 (uncorrected).
        return (10.0 ** b * BAND_FACTOR) ** (-dm)
    p = 10 ** (-b * dm)
    if corner is None:
        corner = CORNER_MC_GLOBAL
    # (M - M_t)/M_c in moment space: moment ratio 10^(1.5 dm) scaled by the
    # corner-moment ratio 10^(1.5 (mc - corner))
    expo = (10 ** (1.5 * dm) - 1.0) * 10 ** (1.5 * (mc - corner))
    return min(1.0, p * math.exp(-expo))


def region_corner(rn):
    """Tapered-GR corner magnitude for a region (Kagan 2002); unlisted areas
    (mid-ocean ridges, oceanic transforms, diffuse interiors) fall back to the
    whole-catalog corner."""
    return (rn and CORNER_MC_REGION.get(rn)) or CORNER_MC_GLOBAL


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


def bspan_regions(train, t_now, b, mc, b_span_days):
    """Regional (b, Mc) fit on the MODERN window — the b-span remedy, done per
    region (not one global modern b, which would overwrite the regional
    structure). Window start = max(t_now - b_span_days, MODERN_ERA_DAY): the
    completeness audit says post-2010 is the uncontaminated network, so the
    window must be uniformly modern — a fixed rolling window would be mixed-era
    for most origins and refit the truncation bias in its backfill part.
    Guard 1 (Mc co-moves): the window carries its own MAXC Mc — b and Mc are
    jointly estimated, so a modern b at the backfill floor refits the removed
    bias. Guard 4 (no sweep): the window comes from the audit, not an IG scan.
    Empty/short windows fall back to the global (modern) values."""
    if not b_span_days:
        return fit_regions(train, b, mc)
    w0 = max(t_now - b_span_days * 86400.0, MODERN_ERA_DAY)
    bwin = [e for e in train if e[1] >= w0]
    if len(bwin) < 100:
        return {}, {}
    mc_win = estimate_mc_maxc([ev[4] for ev in bwin])
    b_win = fit_b([ev[4] for ev in bwin], [ev[5] for ev in bwin]) or b
    return fit_regions(bwin, b_win, mc_win)


CELL_PARAMS = {}

# below-mc GR-extrapolation level correction (#4): the model's implied M>=mstar
# band rate vs the DECONVOLVED observed band rate — the factor closes the
# b-choice part of the raw N-test gap (the mains-vs-all part is already
# handled by the rate balance: the per-cell rates sum to the all-events >=mc
# rate). Set per walk-forward origin in the backtest (train window only — no
# look-ahead) and per serve cycle; p_ge's below-mc branch multiplies by it.
# Default 1.0 = uncorrected (the ablation flag --no-band-factor pins it).
BAND_FACTOR = 1.0
SIGMA_MB_MW = 0.3    # Scordilis mb->Mw conversion scatter (sd, mag units)

# module flags, set from args in main(); read at call time (not def time).
# DEFAULTS = the validated #2-state (both OFF): the #3/#4 gate (2026-10-08)
# showed the per-region alpha + band factor REDUCE held-out IG 34%
# (0.0697 vs 0.1051) — improvements ship only after a gate picks them, so
# off is the honest default; --region-alpha/--band-factor enable explicitly.
REGION_ALPHA = False
BAND_CORRECTION = False


def _apply_band_factor(f):
    global BAND_FACTOR
    BAND_FACTOR = f


def set_band_factor(events, mstar, mc, b, t_now=None, modern_cutoff=None,
                    enabled=None):
    """Compute and set the module-global BAND_FACTOR: the deconvolved observed
    M>=mstar band rate divided by the model's implied rate (all-events >=mc
    rate x straight-GR p_ge). Deconvolution: conv-mb events carry Scordilis
    scatter — each is weighted by P(true Mw >= mstar) = 1 - Phi((mstar - m)/
    sigma); moment/ms/ml events are real (pass-through, weight 1). The
    moment-only band's incompleteness below ~5.0 means the corrected rate is
    still an UNDER-estimate — the factor errs conservative. Bounded
    [0.25, 10]. Returns the factor; enabled=False pins it at 1.0."""
    global BAND_FACTOR
    if enabled is None:
        enabled = BAND_CORRECTION
    if not enabled or not b or not events:
        BAND_FACTOR = 1.0
        return 1.0
    t1 = t_now if t_now is not None else events[-1][1]
    cutoff = modern_cutoff if modern_cutoff is not None else MODERN_ERA_DAY
    band = [e for e in events if cutoff <= e[1] <= t1 and e[4] is not None]
    if not band:
        BAND_FACTOR = 1.0
        return 1.0
    years = max((t1 - cutoff) / (365.25 * 86400.0), 1e-9)
    sq2 = SIGMA_MB_MW * math.sqrt(2.0)
    wsum = 0.0
    for _, _, _, _, m, mt, *_ in band:
        if (mt or "").lower() == "mb":
            # P(true Mw >= mstar | observed Mw-equiv m under Scordilis scatter)
            wsum += 1.0 - 0.5 * (1.0 + math.erf((mstar - m) / sq2))
        else:
            wsum += 1.0
    obs_band = wsum / years
    rate_ev = [e for e in band if e[4] >= mc]
    implied = (len(rate_ev) / years) * p_ge(mstar, mc, b, None)
    if implied <= 0.0:
        BAND_FACTOR = 1.0
        return 1.0
    BAND_FACTOR = min(max(obs_band / implied, 0.25), 10.0)
    return BAND_FACTOR


def b_anomaly(events, i0, i1, grid_deg, t_now, b_region, mc_region, b_global, mc_global,
              window_days=B_ANOMALY_WINDOW_DAYS, min_n=B_ANOMALY_MIN_N, homog=False):
    """Foreshock covariate: per-cell ETAS-term multiplier from the b-value
    anomaly. Local b (Aki MLE) over the recent window in each cell vs its
    regional b — b falls before mainshocks (a documented precursor), so cells
    with a significant drop get up to 1+B_ANOMALY_BOOST on the clustering
    rate. Cells with fewer than `min_n` recent events stay at 1.0.

    homog (--b-anom-homog): the local fit runs on Mw-homogenized
    moment-tensor magnitudes ONLY. The default path fits raw mixed scales in
    the cell window — a saturating mb cluster can fake a b-drop and boost
    the clustering rate spuriously (the mixed-magnitude artifact of
    DATA_QUALITY.md, live in miniature). Cells without enough moment events
    stay at 1.0: no boost beats a false boost."""
    out = {}
    t0 = t_now - window_days
    cell_ev = {}
    for i in range(i0, i1):
        ev = events[i]
        if ev[1] < t0:
            continue
        c = cell_of(ev[2], ev[3], grid_deg)
        if homog:
            cell_ev.setdefault(c, []).append((to_mw(ev[4], ev[5]), ev[5]))
        else:
            cell_ev.setdefault(c, []).append(ev[4])
    for c, vals in cell_ev.items():
        if len(vals) < min_n:
            continue
        rb, _, _ = cell_b_mc(c, b_global, b_region or {}, mc_region or {}, mc_global)
        if homog:
            mom = [m for m, t in vals if t in MOMENT_TYPES]
            lb = fit_b(mom, None, min_n=min_n) if len(mom) >= min_n else None
        else:
            lb = fit_b(vals, None, min_n=min_n)
        if lb is None:
            continue
        drop = rb - lb
        if drop > 0:
            out[c] = 1.0 + B_ANOMALY_BOOST * min(1.0, drop / B_ANOMALY_DROP_REF)
    return out


def nowcast(events, days=365.0, b_region=None, mc_global=None, b_global=1.0, mstar=None):
    """Earthquake-deficit nowcast (Rundle-style, CSEP-adjacent): per region,
    how many events one magnitude band up SHOULD have occurred given the
    observed count at mstar (the GR expectation N_{m+0.5} = N_m * 10^(-b/2))
    vs how many did. ratio < 1 = deficit (fewer large events than the small-
    event rate implies — stress accumulating), > 1 = surplus. Regions with
    fewer than 20 events at mstar are skipped."""
    mstar = mstar if mstar is not None else (mc_global or 5.5)
    t0 = events[-1][1] - days
    obs = {}
    for _, day, lat, lon, mag, _, _ in events:
        if day < t0:
            continue
        rn = region_of(lat, lon) or "other"
        o = obs.setdefault(rn, [0, 0])
        if mag >= mstar:
            o[0] += 1
            if mag >= mstar + 0.5:
                o[1] += 1
    out = []
    for rn, (n_at, n_up) in sorted(obs.items(), key=lambda kv: -kv[1][0]):
        if n_at < 20:
            continue
        rb = (b_region or {}).get(rn, b_global)
        exp_up = n_at * (10 ** (-rb * 0.5))
        out.append({"region": rn, "n_obs": n_at, "n_one_up": n_up,
                    "n_expected": round(exp_up, 1),
                    "ratio": round(n_up / exp_up, 2) if exp_up > 0 else None})
    return out


def cell_b_mc(c, b_global, b_region, mc_region, mc_global):
    """Cached (b, Mc, corner-Mc) for a cell from its region, falling back to
    global."""
    cp = CELL_PARAMS.get(c)
    if cp is None:
        rn = region_of(c[0], c[1])
        rb = (rn and b_region.get(rn)) or b_global
        rmc = (rn and mc_region.get(rn)) or mc_global
        cp = (rb, rmc, region_corner(rn))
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


def load_strain_cells():
    """{cell: second-invariant nstrain/yr} from ingest/strain.py's precomputed
    GSRM table, if present."""
    try:
        d = json.loads(STRAIN_CELLS_FILE.read_text())
        return {(c[0], c[1]): c[2] for c in d.get("cells", [])}
    except (OSError, json.JSONDecodeError, IndexError, TypeError):
        return None


def _plate_bands(plates):
    """Bucket plate-boundary segments into 5-degree lat/lon bands, carrying
    each segment's subduction flag (PB2002 labels only subduction)."""
    bands = {}
    for f in plates.get("features", []):
        g = f.get("geometry", {})
        sub = (f.get("properties", {}).get("Type", "") == "subduction")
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
                bands.setdefault((int(mid_la // 5), int(mid_lo // 5)), []).append((la1, lo1, la2, lo2, sub))
    return bands


def fault_bearings(events, plates, max_km=300.0):
    """Per-event (bearing, subduction) of the nearest plate-boundary segment —
    bearing in radians atan2(dy, dx) — for anisotropic aftershock kernels and
    stress-lobe weighting. None when no boundary within max_km: those events
    keep the isotropic kernel."""
    if not plates:
        return None
    bands = _plate_bands(plates)
    out = {}
    for i, ev in enumerate(events):
        lat, lon = ev[2], ev[3]
        coslat = math.cos(math.radians(lat))
        dla = max_km / DEG_KM
        dlo = max_km / max(DEG_KM * coslat, 1.0)
        best, bearing, is_sub = 1e18, None, False
        for bl in range(int((lat - dla) // 5), int((lat + dla) // 5) + 1):
            for bo in range(int((lon - dlo) // 5), int((lon + dlo) // 5) + 1):
                for la1, lo1, la2, lo2, sub in bands.get((bl, bo), ()):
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
                        is_sub = sub
        if bearing is not None and best <= max_km:
            out[i] = (bearing, is_sub)
    return out


# --------------------------------------------------------------------------- #
# cached kernel geometry (200x faster backtests)                               #
# --------------------------------------------------------------------------- #
def kernel_cache(events, cells, grid_deg, bw_bg=BG_BANDWIDTH_KM, bw_cl=CLUSTER_BANDWIDTH_KM):
    """Per-event cached kernel geometry: [(cell, dx_km, dy_km)] for every cell
    within reach of either kernel (dx/dy are km offsets from the event to the
    CELL CENTRE; the wrapped-dlon formula keeps dateline cells consistent).
    Walks a 0.5-deg lattice so refined sub-cells near plate boundaries get
    kernel mass, deduped through cell_of's adaptive rule. Computed once and
    reused across all walk-forward origins — the per-origin geometry was the
    dominant backtest cost (~2h -> ~6min)."""
    reach = 3.0 * max(bw_bg, bw_cl) / DEG_KM
    reach_km = 3.0 * max(bw_bg, bw_cl)
    minlat, maxlat, minlon, _ = BBOX
    step = grid_deg / 2 if grid_deg == 1.0 else grid_deg
    cache = []
    for ev in events:
        lat, lon = ev[2], ev[3]
        coslat = math.cos(math.radians(lat))
        dlo = reach / max(coslat, 1e-6)
        near = []
        seen = set()
        la = minlat + math.floor((lat - reach - minlat) / step) * step + step / 2
        la_stop = lat + reach + step
        while la <= la_stop:
            if minlat <= la <= maxlat:
                lo = minlon + math.floor((lon - dlo - minlon) / step) * step + step / 2
                lo_stop = lon + dlo + step
                while lo <= lo_stop:
                    dx = (((lo - lon + 180) % 360) - 180) * DEG_KM * coslat
                    dy = (la - lat) * DEG_KM
                    if dx * dx + dy * dy <= reach_km * reach_km:
                        c = cell_of(la, lo, grid_deg)
                        if c not in seen:
                            seen.add(c)
                            # weight from the cell centre, not the walk point —
                            # sub-cell centres sit up to ~14km off a 1.0-deg
                            # parent centre, material vs a 30km bandwidth
                            dx2 = (((c[1] - lon + 180) % 360) - 180) * DEG_KM * coslat
                            dy2 = (c[0] - lat) * DEG_KM
                            near.append((c, dx2, dy2))
                    lo += step
            la += step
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
    # per-event productivity weights: alpha is fixed within a likelihood call,
    # so hoist exp(alpha*(m-mc)) out of the per-pair loop (~2x the hot path)
    E = [math.exp(alpha * (m - mc)) for m in mags]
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
            lam += K * E[j] * (dt + c) ** (-p)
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
        integ += K * E[j] * h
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
    for the positive params so the simplex stays feasible. Fits on the RATE
    STRATUM (events >= mc = the complete backfill) only — the caller may load
    the wider target stratum (sub-5.5 backfill), but K/alpha must be fit on
    the stratum the rate refers to; sub-mc triggers would add unmodelled
    triggering."""
    t1 = events[-1][1] if t1 is None else t1
    # fit on the recent window only — ETAS params are ~stationary and this
    # bounds the O(N*k) likelihood cost for the box's 15-min timer. Fall back
    # to the full rate stratum if the recent window is too sparse to fit.
    fit_ev = [e for e in events if e[1] >= t1 - MLE_FIT_DAYS and e[4] >= mc]
    if len(fit_ev) < 200:
        fit_ev = [e for e in events if e[4] >= mc]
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
        try:
            val = etas_loglik(times, mags, mc, t0, t1,
                              math.exp(lmu), math.exp(lK), alpha, math.exp(lc), math.exp(lp))
        except OverflowError:
            # unbounded alpha from a bad simplex point must not kill the run
            return 1e18
        return -val if math.isfinite(val) else 1e18

    x0 = [math.log(mu0), math.log(0.01), 1.0, math.log(0.02), math.log(1.1)]
    steps = [0.5, 0.7, 0.4, 0.7, 0.15]
    xbest, fbest = _nelder_mead(neg, x0, steps, maxiter=400)
    lmu, lK, alpha, lc, lp = xbest
    return {"mu": math.exp(lmu), "K": math.exp(lK), "alpha": alpha,
            "c": math.exp(lc), "p": math.exp(lp), "loglik": -fbest,
            "t0": t0, "t1": t1, "n": len(times)}


# Live-path fit gate (stability guardrail): bounds the ETAS shape params a
# fresh MLE fit may publish. Wide envelopes around the validated backtest
# regime (p ~ 1.0-1.3, alpha ~ 1.0-1.5, c ~ 0.01-0.1 d) — tight enough to
# catch a simplex stuck in a bad local optimum right after a huge mainshock
# floods the fit window, loose enough that legitimate refits never trip it.
# K has no absolute scale (catalog-dependent) — it is gated RELATIVELY
# against the previous cycle's archived fit instead. The fitted mu is not
# gated: it is overwritten by the rate-balance background anyway.
PARAM_BOUNDS = {"p": (0.4, 2.5), "c": (1e-4, 1.0), "alpha": (0.2, 4.0)}
PARAM_K_RATIO = 100.0          # K_new / K_prev must stay inside this band


def params_gate(pr, prev=None):
    """Return None if an ETAS MLE fit is plausible to publish, else a short
    reason string (the live-path fallback trigger — run_all._gated_fit).
    Checks: required params present, finite and positive; each shape param
    inside PARAM_BOUNDS; and (when a previous fit exists) K within
    PARAM_K_RATIO of it — a sudden order-of-magnitude productivity jump is a
    fit artifact, not seismicity. Missing/corrupt prev keys skip the
    relative check (tolerant of older archive rows)."""
    if not isinstance(pr, dict):
        return "not a dict"
    for k in ("mu", "K", "alpha", "c", "p"):
        v = pr.get(k)
        if not isinstance(v, (int, float)) or isinstance(v, bool) \
                or not math.isfinite(v) or v <= 0:
            return f"{k} missing/non-positive"
    for k, (lo, hi) in PARAM_BOUNDS.items():
        if not lo <= pr[k] <= hi:
            return f"{k}={pr[k]:g} outside [{lo:g}, {hi:g}]"
    if isinstance(prev, dict):
        k0 = prev.get("K")
        if isinstance(k0, (int, float)) and not isinstance(k0, bool) \
                and math.isfinite(k0) and k0 > 0:
            ratio = pr["K"] / k0
            if not 1.0 / PARAM_K_RATIO <= ratio <= PARAM_K_RATIO:
                return f"K {ratio:.3g}x previous fit"
    return None


def fit_region_k(train, mc, params, window_days=MLE_FIT_DAYS, min_pairs=200,
                 n_passes=2, n_golden=40, fit_alpha=None):
    """Per-region ETAS productivity K_r AND magnitude-scaling alpha_r by
    coordinate ascent: with (mu, c, p) held at the global fit, the
    log-likelihood is affine in each K_r (log of an affine rate minus an
    affine penalty — concave, so golden-section is valid); alpha_r enters
    inside the exp() trigger weights, so it is searched on a bounded grid
    around the current value with a golden refine on the best bracket (1-D,
    non-concave — no closed form). A single global K/alpha cannot fit
    Tohoku-style aftershock storms and stable interiors at once. Runs on the
    same recent window as the MLE (cost: the per-region pair lists are built
    once; the region's weight column + productivity integral are recomputed
    per alpha candidate); regions with too few triggering pairs keep the
    global K/alpha. fit_alpha=None reads the REGION_ALPHA module flag (the
    --no-region-alpha ablation pins it off). Returns
    ({region_name: K_r}, {region_name: alpha_r})."""
    if fit_alpha is None:
        fit_alpha = REGION_ALPHA
    K = params["K"]
    alpha, c, p, mu = params["alpha"], params["c"], params["p"], params["mu"]
    t1 = train[-1][1]
    # rate stratum only (>= mc): consistent with the MLE — K_r/alpha_r scale
    # the same stratum the global K/alpha were fit on
    fit_ev = [e for e in train if e[1] >= t1 - window_days and e[4] >= mc]
    if len(fit_ev) < 200:
        return {}, {}
    n = len(fit_ev)
    t0 = fit_ev[0][1]
    times = [e[1] for e in fit_ev]
    mags = [e[4] for e in fit_ev]
    regs = [region_of(e[2], e[3]) for e in fit_ev]
    r_names = sorted({r for r in regs if r})
    r_idx = {r: i for i, r in enumerate(r_names)}
    nr = len(r_names)
    if nr == 0:
        return {}, {}
    r_pairs = [[] for _ in range(nr)]            # (target i, dt, trigger mag) per region
    G = [0.0] * n                                # trigger weight from unregioned events (global alpha, fixed)
    hs = [0.0] * n                               # closed-form Omori integral per event (for B)
    pairs_ct = [0] * nr
    om1 = 1.0 - p
    j_start = 0
    for i in range(n):
        ti = times[i]
        while times[j_start] < ti - TRIG_WINDOW_DAYS:
            j_start += 1
        gi = 0.0
        for j in range(j_start, i):
            dt = ti - times[j]
            if dt <= 0:
                continue
            rj = r_idx.get(regs[j])
            if rj is None:
                gi += math.exp(alpha * (mags[j] - mc)) * (dt + c) ** (-p)
            else:
                r_pairs[rj].append((i, dt, mags[j]))
                pairs_ct[rj] += 1
        G[i] = gi
    for j in range(n):
        tj = times[j]
        a = t1 - tj + c
        bnd = max(t0, tj) - tj + c
        hs[j] = math.log(a) - math.log(bnd) if p == 1.0 else (a ** om1 - bnd ** om1) / om1
    active = {r_names[i] for i in range(nr) if pairs_ct[i] >= min_pairs}
    if not active:
        return {}, {}

    def a_col_b(ri, al):
        """Region ri's trigger-weight column and productivity integral at
        alpha = al — O(pairs_r + n_r) per candidate."""
        col = [0.0] * n
        for i, dt, m in r_pairs[ri]:
            col[i] += math.exp(al * (m - mc)) * (dt + c) ** (-p)
        bb = 0.0
        for j in range(n):
            if r_idx.get(regs[j]) == ri:
                bb += math.exp(al * (mags[j] - mc)) * hs[j]
        return col, bb

    gr = (math.sqrt(5.0) - 1.0) / 2.0
    k = [K] * nr
    alpha_r = [alpha] * nr
    A = [[0.0] * nr for _ in range(n)]
    B = [0.0] * nr
    for pi in range(n_passes):
        # materialize the weight matrix with the CURRENT alpha vector
        for r in range(nr):
            col, bb = a_col_b(r, alpha_r[r])
            B[r] = bb
            for i in range(n):
                A[i][r] = col[i]
        alpha_pass = fit_alpha and pi == 0        # search alpha once; later passes re-golden K only
        for ri in range(nr):
            if r_names[ri] not in active:
                continue
            base = [mu + G[i] + sum(k[r] * A[i][r] for r in range(nr) if r != ri)
                    for i in range(n)]
            Ai = [A[i][ri] for i in range(n)]

            def f(kr):
                s = 0.0
                for i in range(n):
                    v = base[i] + kr * Ai[i]
                    s += math.log(v if v > 1e-300 else 1e-300)
                return s - kr * B[ri]

            lo, hi = 0.02 * K, 10.0 * K
            x1 = hi - gr * (hi - lo)
            x2 = lo + gr * (hi - lo)
            f1, f2 = f(x1), f(x2)
            for _ in range(n_golden):
                if f1 < f2:
                    lo, x1, f1 = x1, x2, f2
                    x2 = lo + gr * (hi - lo)
                    f2 = f(x2)
                else:
                    hi, x2, f2 = x2, x1, f1
                    x1 = hi - gr * (hi - lo)
                    f1 = f(x1)
            k[ri] = 0.5 * (lo + hi)
            if alpha_pass:
                # bounded grid around the current alpha_r, then golden refine
                # within the best bracket — the loglik is not concave in alpha
                def fa(al):
                    col, bb = a_col_b(ri, al)
                    s = 0.0
                    for i in range(n):
                        v = base[i] + k[ri] * col[i]
                        s += math.log(v if v > 1e-300 else 1e-300)
                    return s - k[ri] * bb

                g_pts = [alpha_r[ri] + d for d in (-0.3, -0.15, 0.0, 0.15, 0.3)]
                fvals = [fa(al) for al in g_pts]
                bi = max(range(len(g_pts)), key=lambda i2: fvals[i2])
                lo_a = g_pts[max(0, bi - 1)]
                hi_a = g_pts[min(len(g_pts) - 1, bi + 1)]
                x1 = hi_a - gr * (hi_a - lo_a)
                x2 = lo_a + gr * (hi_a - lo_a)
                f1, f2 = fa(x1), fa(x2)
                for _ in range(15):
                    if f1 < f2:
                        lo_a, x1, f1 = x1, x2, f2
                        x2 = lo_a + gr * (hi_a - lo_a)
                        f2 = fa(x2)
                    else:
                        hi_a, x2, f2 = x2, x1, f1
                        x1 = hi_a - gr * (hi_a - lo_a)
                        f1 = fa(x1)
                alpha_r[ri] = 0.5 * (lo_a + hi_a)
    return ({r_names[i]: k[i] for i in range(nr) if r_names[i] in active},
            {r_names[i]: alpha_r[i] for i in range(nr) if r_names[i] in active})


def background_rate_full(train, mc, params, mu_span_days=None):
    """Full-history background rate via the rate-balance identity: observed
    rate over the train span minus the mean trigger rate (per-region K,
    closed-form Omori integral — O(n), no per-pair cost). The MLE mu on a
    3-yr window is noisy; the long-term rate anchors the background
    climatology. Floored at 5% of the observed rate so a trigger-dominated
    window cannot zero the background.

    `mu_span_days` restricts the rate balance to the last N days — the
    ablation probe for the N-test hotness (z < 0): the full-history span
    mixes the backfill stratum (complete only to Mc=5.5) with the modern
    network, and the resulting mu can over-predict counts."""
    if len(train) < 2:
        return params["mu"]
    # rate stratum only (>= mc): the balance (observed rate minus trigger rate)
    # must run on the stratum K/alpha were fit on — the wider target stratum
    # (sub-5.5 backfill) exists only post-2010 and would bias the span's rate
    train = [e for e in train if e[4] >= mc]
    if not train:
        return params["mu"]
    t0, t1 = train[0][1], train[-1][1]
    obs = train
    if mu_span_days:
        cutoff = t1 - mu_span_days * 86400.0
        obs = [e for e in train if e[1] >= cutoff]
        t0 = obs[0][1] if obs else t0
    span = t1 - t0
    if span <= 0:
        return params["mu"]
    K = params["K"]
    alpha, c, p = params["alpha"], params["c"], params["p"]
    k_region = params.get("K_region") or {}
    a_region = params.get("alpha_region") or {}
    om1 = 1.0 - p
    lam_trig = 0.0
    for _, d, lat, lon, m, _, _ in train:
        rn = region_of(lat, lon)
        kr = (k_region.get(rn) if k_region else None) or K
        al = (a_region.get(rn) if a_region else None) or alpha
        a = t1 - d + c
        bnd = max(t0, d) - d + c
        h = math.log(a) - math.log(bnd) if p == 1.0 else (a ** om1 - bnd ** om1) / om1
        lam_trig += kr * math.exp(al * (m - mc)) * h
    lam_obs = len(obs) / span
    return max(0.05 * lam_obs, lam_obs - lam_trig / span)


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


def _fault_key(c):
    """fault_cells.json is built on a 1.0-deg lattice — map a (possibly
    0.5-deg refined) cell to its 1.0-deg parent so the distance table is
    found. Without this the floor silently never fired."""
    minlat, _, minlon, _ = BBOX
    clat = round((c[0] - minlat) / 1.0) * 1.0 + minlat + 0.5
    clon = round((c[1] - minlon) / 1.0) * 1.0 + minlon + 0.5
    return (round(clat, 2), round(clon, 2))


def smoothed_background(events, cells, mu_per_day, bw_km=BG_BANDWIDTH_KM, kern=None, fault_dists=None,
                        strain_cells=None):
    """Distribute the region background rate mu_per_day (events/day, all >= Mc)
    across cells by Gaussian KDE of past seismicity. Cache-accelerated when
    `kern` (per-event [(cell, dx_km, dy_km)]) is given; optional plate-boundary
    floor for near-boundary cells and GPS strain-rate floor (Kreemer GSRM) for
    high-deformation cells — both catch quiet-but-hazardous regions the M>=5.5
    backfill under-records. Returns rate/day per cell."""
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
            fd = fault_dists.get(_fault_key(c))
            if fd is not None and fd <= FAULT_DIST_KM:
                lam[c] = max(lam[c], floor)
    if strain_cells:
        floor = STRAIN_FLOOR_FRAC * mu_per_day / max(len(cells), 1)
        for c in lam:
            inv = strain_cells.get(_fault_key(c))
            if inv is not None and inv >= STRAIN_MIN_INV:
                lam[c] = max(lam[c], floor * min(1.0, inv / STRAIN_FULL_INV))
    return lam


def recent_bg(events, i0, i1, cells, rate, kern=None, bw_km=RECENT_BG_KM,
              t_now=None, tau_days=RECENT_BG_TAU):
    """Adaptive short-term background: Gaussian KDE of the seismicity in
    events[i0:i1] (the last RECENT_BG_DAYS), decay-weighted by recency
    (exp(-age/tau) — Omori-like, so the background tracks DECAYING sequences),
    normalized to `rate` (events/day) across cells. Captures swarms and
    sequences at regional scale that the 100yr climatology and the 30km ETAS
    kernel miss; blended in at a backtest-fitted recent_weight."""
    two_h2 = 2.0 * bw_km * bw_km
    w = {}
    if kern is not None:
        for i in range(i0, i1):
            aw = 1.0
            if t_now is not None and tau_days:
                aw = math.exp(-(t_now - events[i][1]) / tau_days)
            for cell, dx, dy in kern[i]:
                wi = aw * math.exp(-0.5 * (dx * dx + dy * dy) / (bw_km * bw_km))
                w[cell] = w.get(cell, 0.0) + wi
    else:
        reach = 3.0 * bw_km / DEG_KM
        for (clat, clon) in cells:
            acc = 0.0
            for ev in events[i0:i1]:
                lat, lon = ev[2], ev[3]
                if abs(lat - clat) > reach or abs(((lon - clon + 180) % 360) - 180) > reach:
                    continue
                aw = 1.0
                if t_now is not None and tau_days:
                    aw = math.exp(-(t_now - ev[1]) / tau_days)
                acc += aw * math.exp(-(_km(clat, clon, lat, lon) ** 2) / two_h2)
            w[(clat, clon)] = acc
    total = sum(w.values())
    if total <= 0:
        return {c: rate / max(len(cells), 1) for c in cells}
    return {c: rate * wc / total for c, wc in w.items()}


def omori_forward_mass(age, T, q):
    """Exact Omori forward integral ∫_0^T (u + age)^(-p) du, q = 1 - p — the
    same math as aftershock_watch's horizon integration; one source of truth
    for 'how soon inside the horizon' mass splits."""
    if T <= 0.0 or age <= 0.0:
        return 0.0
    if abs(q) < 1e-9:
        return math.log((age + T) / age)
    return ((age + T) ** q - age ** q) / q


def cluster_rate(events, cells, t_now, params, mc,
                 window_days=TRIG_WINDOW_DAYS, bw_km=CLUSTER_BANDWIDTH_KM,
                 kern=None, bearings=None, integral_horizons=None):
    """ETAS triggering rate/day per cell at t_now: each recent event contributes
    K*exp(alpha*(m-mc))*(t_now-t+c)^-p, spread by a Gaussian kernel —
    anisotropic (elongated along the nearest plate-boundary strike) when a
    bearing is known, and halved for deep (slab) mainshocks.
    `integral_horizons`: optional list of T (days). When given, ALSO returns
    per cell the exact forward-integrated trigger mass over [t_now, t_now+T]
    (the same decaying rate integrated — omori_forward_mass), so a horizon's
    probability mass can be split into how-soon shares. Returns
    (rate, {T: {cell: mass}}) in that case, plain rate otherwise."""
    K, alpha, c, p = params["K"], params["alpha"], params["c"], params["p"]
    k_region = params.get("K_region") or {}
    a_region = params.get("alpha_region") or {}
    q = 1.0 - p
    integ = {T: {} for T in integral_horizons} if integral_horizons else None
    two_h2 = 2.0 * bw_km * bw_km
    reach = 3.0 * bw_km / DEG_KM
    cell_list = list(cells)
    rate = {}
    for i, ev in enumerate(events):
        day, lat, lon, mag = ev[1], ev[2], ev[3], ev[4]
        dep = ev[6] if len(ev) > 6 else None
        if not (t_now - window_days <= day < t_now):
            continue
        if mag < mc:
            continue      # rate stratum: K/alpha were fit on >=mc triggers only —
                          # sub-mc events would add triggering the MLE never modelled
        kr = (k_region.get(region_of(lat, lon)) if k_region else None) or K
        al = (a_region.get(region_of(lat, lon)) if a_region else None) or alpha
        g = kr * math.exp(al * (mag - mc)) * (t_now - day + c) ** (-p)
        raw = kr * math.exp(al * (mag - mc))          # productivity without the
                                                      # age factor — the integ
                                                      # horizon uses its own
        fvals = ([omori_forward_mass(t_now - day + c, T, q)
                  for T in integral_horizons] if integ else None)
        if dep is not None and dep >= DEEP_DEPTH_KM:
            g *= DEEP_PRODUCTIVITY
            raw *= DEEP_PRODUCTIVITY
        if g <= 0:
            continue
        near, zw = [], 0.0
        th = None
        is_sub = False
        if bearings:
            b_info = bearings.get(i)
            if b_info is not None:
                th, is_sub = b_info
        ca, sa = (math.cos(th), math.sin(th)) if th is not None else (None, None)
        big = mag >= COULOMB_MIN_MAG
        r3bw = 3.0 * bw_km
        if kern is not None:
            for cell, dx, dy in kern[i]:
                if th is None:
                    wgt = math.exp(-0.5 * (dx * dx + dy * dy) / (bw_km * bw_km))
                else:
                    al = dx * ca + dy * sa
                    ac = -dx * sa + dy * ca
                    s_a = ANISO_RATIO * bw_km
                    wgt = math.exp(-0.5 * (al * al / (s_a * s_a) + ac * ac / (bw_km * bw_km)))
                    if big and is_sub:
                        # simplified Coulomb lobes for subduction-interface
                        # ruptures (King et al. style): enhanced along-strike
                        # (rupture continuation + down-dip interface), suppressed
                        # perpendicular (outer-rise extension) — on top of the
                        # anisotropic kernel. Transforms keep the plain kernel:
                        # their lobe phase is unknown without focal mechanisms.
                        phi = math.atan2(ac, al)
                        lobe = 1.0 + COULOMB_LOBE * math.cos(2.0 * phi) * math.exp(-math.hypot(dx, dy) / r3bw)
                        wgt *= max(0.15, lobe)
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
        if integ:
            for T, fv in zip(integral_horizons, fvals):
                d = integ[T]
                for cell, wgt in near:
                    d[cell] = d.get(cell, 0.0) + raw * fv * wgt / zw
        for cell, wgt in near:
            rate[cell] = rate.get(cell, 0.0) + g * wgt / zw
    if not integ:
        return rate
    return rate, integ


def expected_counts(lam_bg, lam_cl, b, mstar, mc, horizon_days,
                    b_region=None, mc_region=None, mc_global=None):
    """Poisson mean number of M>=mstar events per cell over the horizon.
    lam is the rate of >=mc_global (rate-stratum) events — the GR ratio's
    mc_ref must be THAT stratum (mcg), not the regional MAXC (which sits at
    the modern target stratum after the sub-5.5 backfill): p_ge(mstar, mcg)
    converts the >=5.5 rate to the target. Per-region b applies where
    available; the corner is regional."""
    mcg = mc_global if mc_global is not None else mc
    out = {}
    for c in set(lam_bg) | set(lam_cl):
        rb, rmc, rc = cell_b_mc(c, b, b_region or {}, mc_region or {}, mcg)
        frac = p_ge(mstar, mcg, rb, rc)
        out[c] = (lam_bg.get(c, 0.0) + lam_cl.get(c, 0.0)) * frac * horizon_days
    return out


def forecast_probs(expected):
    """P(at least one M>=mstar in horizon) per cell from Poisson mean."""
    return {c: 1.0 - math.exp(-mu) for c, mu in expected.items()}


def median_max_mag(lam_per_day, mc, b, horizon_days, corner=None):
    """Median of the max-magnitude distribution for a Poisson rate of >=Mc
    events with a tapered-GR tail: solve exp(-lam*T*S(M)) = 0.5 for M, where S
    is the tapered-GR survival (p_ge) — bisection on the monotone tail. Returns
    None when no >=Mc event is expected — the answer is then 'below Mc with
    high confidence'."""
    lam_T = lam_per_day * horizon_days
    if lam_T <= 0.0 or not b:
        return None
    s_target = math.log(2.0) / lam_T
    if s_target >= 1.0:
        # median max sits below Mc, where the taper is undefined — fall back
        # to the straight-GR solve (equivalent to the previous closed form)
        return mc - math.log10(s_target) / b
    lo, hi = mc, mc + 10.0 / b                   # straight-GR solution lies inside
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if p_ge(mid, mc, b, corner) > s_target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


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


def decision_eval(pairs, ratios=None):
    """Tier-2 decision quantification (the number a reviewer asks first):
    per-cell Bernoulli cost-loss. Preparing a cell costs c; an event in an
    unprepared cell costs L (normalize L=1, so c = the c/L ratio). For each
    FROZEN c/L ratio (action_thresholds.json — frozen BEFORE any outcome
    scoring): the expected cost of the break-even threshold rule (prepare a
    cell when its probability >= c/(c+L)) vs the two dumb baselines —
    'always prepare' and 'never'. If the rule doesn't beat 'always prepare',
    the forecast has zero decision value no matter how well-calibrated, and
    that is reported, not hidden. Also the ROC summary: FAR at POD 0.5.
    pairs: (prob, observed, ...) per cell-window."""
    if not pairs or len(pairs) < 100:
        return None
    if ratios is None:
        ratios = (0.01, 0.03, 0.05, 0.1)
    n = len(pairs)
    n_ev = sum(y for _, y, *_ in pairs)
    rows = []
    for ratio in ratios:
        p_star = ratio / (1.0 + ratio)
        cost_rule = cost_never = 0.0
        n_prep = n_hit = 0
        for p, y, *_ in pairs:
            prep = p >= p_star
            cost_rule += (ratio if prep else 0.0) + (1.0 if (y and not prep) else 0.0)
            cost_never += y
            n_prep += prep
            n_hit += (y and prep)
        cost_always = ratio * n
        rows.append({"c_over_l": ratio, "p_star": round(p_star, 6),
                     "cost_rule": round(cost_rule / n, 8),
                     "cost_never": round(cost_never / n, 8),
                     "cost_always": round(cost_always / n, 8),
                     "prep_frac": round(n_prep / n, 6),
                     "pod": round(n_hit / n_ev, 4) if n_ev else None,
                     "beats_never": cost_rule < cost_never,
                     "beats_always": cost_rule < cost_always})
    # ROC summary: false-alarm ratio once half the events are captured
    sp = sorted(((p, y) for p, y, *_ in pairs), key=lambda t: -t[0])
    n_ev = sum(y for _, y in sp) or 1
    pod = far = None
    hits = fa = 0
    for p, y in sp:
        hits += y
        fa += (1 - y)
        if hits / n_ev >= 0.5:
            alerts = hits + fa
            pod = round(hits / n_ev, 4)
            far = round(fa / alerts, 4) if alerts else None
            break
    return {"ratios": rows, "pod50": {"pod": pod, "far": far}}


def ig_t_test(diffs):
    """Paired one-sample T-test (CSEP-style) on per-origin IG differences
    (model vs background) against 0. Normal-approximation p-value — stdlib
    only, fine for the N >= 30 origins a walk-forward produces. Returns
    (t_stat, p_value) or (None, None)."""
    n = len(diffs)
    if n < 2:
        return None, None
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    if var <= 0.0:
        return (math.inf if mean > 0 else -math.inf), 0.0
    t = mean / math.sqrt(var / n)
    return t, math.erfc(abs(t) / math.sqrt(2.0))


def ig_bootstrap_ci(per_origin, n_boot=1000, seed=42):
    """Percentile CI of the per-quake IG (model vs background) by resampling
    origins with replacement — the origin is the independent unit, so this is
    the honest uncertainty on a walk-forward IG. per_origin:
    [(ll_model_origin, ll_bg_origin, n_observed_origin, n_fc_origin)]."""
    n_o = len(per_origin)
    if n_o < 10:
        return None
    import random
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        lm = lb = nt = 0.0
        for _ in range(n_o):
            a, g, o, _ = per_origin[rng.randrange(n_o)]
            lm += a
            lb += g
            nt += o
        vals.append((lm - lb) / nt if nt else 0.0)
    vals.sort()
    lo = max(1, int(0.025 * n_boot))
    return [vals[lo - 1], vals[n_boot - lo]]


# --------------------------------------------------------------------------- #
# probability calibration: bin-wise isotonic map + Platt top extension        #
# --------------------------------------------------------------------------- #
def _fit_platt_logit(pairs, ridge=1e-3, n_iter=100):
    """2-param Platt scaling on the logit of the raw score: S(x) = 1/(1 +
    exp(-(A*z + B))), z = logit(x). Newton/IRLS with a tiny ridge. Returns
    (A, B) or None when the fit is degenerate — A <= 0 means the top data is
    not increasing in the raw score, so there is nothing to extrapolate
    with."""
    zs = []
    for p, y in pairs:
        p = min(max(p, 1e-6), 1.0 - 1e-6)
        zs.append((math.log(p / (1.0 - p)), y))
    a, b = 0.0, 0.0
    for _ in range(n_iter):
        ga = gb = haa = hab = hbb = 0.0
        for z, y in zs:
            t = a * z + b
            s = 1.0 / (1.0 + math.exp(-t)) if t > -700 else 0.0
            ga += (s - y) * z
            gb += (s - y)
            w = s * (1.0 - s)
            haa += w * z * z
            hab += w * z
            hbb += w
        haa += ridge
        hbb += ridge
        det = haa * hbb - hab * hab
        if det <= 0.0:
            return None
        da = (ga * hbb - gb * hab) / det
        db = (gb * haa - ga * hab) / det
        a, b = a - da, b - db
        if abs(da) < 1e-10 and abs(db) < 1e-10:
            break
    return (a, b) if a > 0.0 else None


def fit_calibration(pairs, n_bins=10, top_frac=0.005, top_bins=4):
    """Bin-wise calibration map from (prob, observed) pairs, isotonic-smoothed
    (pool-adjacent-violators) so it stays monotone. Returns [[p_model, p_cal,
    n]] anchor points (n = the bin count — the empirical-Bayes shrink uses it);
    apply_calibration() interpolates between them and clamps outside. Bulk bins
    are equal-count over the bottom (1-top_frac) of forecasts; the rare,
    alert-driving high probabilities (top `top_frac`) get their own equal-count
    bins so they are corrected with the same resolution as the bulk — the
    global map under-corrected them ~4-5x.

    Above the top anchor the map is EXTENDED with a Platt curve fit to the top
    slice's own outcomes (>= 50 pairs, A > 0), anchored at the junction: PAV
    pools the top bins into flat steps and apply_calibration would otherwise
    clamp every live forecast above the top anchor to one value — the rank
    order among alert-driving cells (the product's core output) is lost. The
    extension is continuous, monotone, and data-fit instead of an arbitrary
    slope; too-few-pairs maps keep the honest clamp."""
    if not pairs or len(pairs) < 100:
        return None
    pairs = sorted(pairs)
    n_top = min(len(pairs) // 4, int(len(pairs) * top_frac)) if top_frac > 0 else 0
    groups = [(pairs[:len(pairs) - n_top], n_bins)]
    if n_top:
        groups.append((pairs[len(pairs) - n_top:], top_bins))
    blocks = []
    for grp, nb in groups:
        chunk = max(1, len(grp) // nb)
        for i in range(0, len(grp), chunk):
            b = grp[i:i + chunk]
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
    ext = []
    if n_top >= 50:
        pl = _fit_platt_logit(pairs[len(pairs) - n_top:])
        if pl:
            a, b0 = pl
            x_top, y_top = blocks[-1][0], blocks[-1][1]
            z_top = min(max(x_top, 1e-6), 1.0 - 1e-6)
            z_top = math.log(z_top / (1.0 - z_top))
            t = a * z_top + b0
            s_top = 1.0 / (1.0 + math.exp(-t)) if t > -700 else 0.0
            for dz in (0.5, 1.0, 1.5, 2.0, 3.0, 4.0):
                t = a * (z_top + dz) + b0
                y_e = y_top + ((1.0 / (1.0 + math.exp(-t)) if t > -700 else 0.0) - s_top)
                y_e = min(y_e, 0.999)
                if y_e <= y_top:
                    break
                ext.append([1.0 / (1.0 + math.exp(-(z_top + dz))), y_e, n_top])
    return [[b[0], b[1], b[2]] for b in blocks] + ext


def apply_calibration(prob, cal, region_map=None, region=None):
    """Piecewise-linear interpolation of the calibration map, clamped at ends.
    Uses the per-region map when one exists for `region`, else the global."""
    if not cal or prob is None:
        return prob
    m = cal
    if region_map and region:
        rm = region_map.get(region)
        if rm:
            m = rm
    if prob <= m[0][0]:
        return m[0][1]
    if prob >= m[-1][0]:
        return m[-1][1]
    for i in range(len(m) - 1):
        x0, y0 = m[i][0], m[i][1]
        x1, y1 = m[i + 1][0], m[i + 1][1]
        if x0 <= prob <= x1:
            return y0 + (prob - x0) * (y1 - y0) / (x1 - x0) if x1 > x0 else y1
    return prob


def to_hz(p, h, h_ref):
    """Exact Poisson horizon rescale under the model: the rate components are
    horizon-independent (only the mean x horizon differs), so a raw prob at
    horizon h maps to its h_ref-equivalent via the same lambda:
    p_ref = 1 - exp(-(-ln(1-p)/h) * h_ref)."""
    if p is None or h is None or not h_ref:
        return p
    if p <= 0.0:
        return 0.0
    one_minus = 1.0 - min(p, 1.0 - 1e-12)
    if one_minus <= 0.0:
        return 1.0
    lam = -math.log(one_minus) / h
    return 1.0 - math.exp(-lam * h_ref)


def apply_calibration_hz(prob, horizon, h_ref, cal, region_map=None, region=None):
    """Calibrate a non-reference-horizon prob consistently with the map fit at
    h_ref: rescale to the h_ref-equivalent raw prob (exact Poisson transform),
    calibrate with the h_ref map, then convert the calibrated rate back to
    `horizon`. Without this, 1d/30d probs went through the 7d-fitted map RAW —
    miscalibrated in opposite directions (30d under-reported ~2x, 1d over).
    At horizon == h_ref this must be the identity — the validated path stays
    byte-identical."""
    if not cal or prob is None:
        return prob
    p_ref = to_hz(prob, horizon, h_ref)
    p_ref_cal = apply_calibration(p_ref, cal, region_map, region)
    if p_ref_cal <= 0.0:
        return 0.0
    if p_ref_cal >= 1.0:
        return 1.0
    lam_cal = -math.log(1.0 - p_ref_cal) / h_ref
    return 1.0 - math.exp(-lam_cal * horizon)


def shrink_map_toward_global(regional_map, global_map, k=20.0):
    """Empirical-Bayes pooling: each regional bin's observed rate shrinks
    toward the global map's rate at the same x with weight n/(n+k). A sparse
    region's alert-driving high-prob bins are 1-of-2 / 1-of-3 samples — noise
    — and apply_calibration runs LIVE forecasts through them, so tiny-n bins
    must not override the global transform. MODEL.md says don't read bins with
    n<20; this makes the code honor it (k = 20 = that floor). The varying
    per-bin shrink weights can themselves create violators, so a final PAV
    pass re-pools the result into a monotone map."""
    if not regional_map or not global_map:
        return regional_map
    blocks = []
    for blk in regional_map:
        x, y = blk[0], blk[1]
        n = blk[2] if len(blk) > 2 else 0.0
        y_g = apply_calibration(x, global_map)
        blocks.append([x, (n * y + k * y_g) / (n + k) if (n + k) > 0 else y, n + k])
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


def fit_calibration_regions(pairs_region, n_bins=10, top_frac=0.005, top_bins=4, min_pairs=100):
    """Per-region calibration maps + the global fallback. pairs_region:
    [(prob, y, region)]. Regions with < min_pairs pairs keep the global map;
    every regional bin is empirical-Bayes-shrunk toward the global map with
    weight n/(n+20) — sparse regions' 1-of-2/1-of-3 high-prob bins are noise
    that otherwise transforms live probabilities."""
    global_map = fit_calibration([(p, y) for p, y, _ in pairs_region], n_bins, top_frac, top_bins)
    by_region = {}
    for p, y, r in pairs_region:
        if r:
            by_region.setdefault(r, []).append((p, y))
    regions = {}
    for r, pairs in by_region.items():
        if len(pairs) >= min_pairs:
            m = fit_calibration(pairs, n_bins, top_frac, top_bins)
            if m:
                regions[r] = shrink_map_toward_global(m, global_map)
    return global_map, regions


STACK_FEAT_NAMES = ("clim", "rec", "cl", "fault", "swarm")
# Tier-A #3 opt-in cross-domain features (OFF by default — the gate decides)
X_FEAT_NAMES = ("bpt", "strain")
BPT_CAP_DAYS = 3650.0                         # renewal feature: 10-yr elapsed cap


def stack_features(p_pois, clim, rec, cl, fault_dist,
                   p_scale=STACK_P_SCALE, p_clip=STACK_P_CLIP, keep=None,
                   extra=(), bpt=None, strain_inv=None):
    """Feature vector for the ML stacking layer (logistic regression):
    [logit(clip(p_pois)), log10 rates at 3 scales, fault distance (0 = near
    boundary, 1 = far), swarm ratio]. All bounded so training stays sane.
    keep: subset of STACK_FEAT_NAMES to include (None = all) — the ablation
    flag drops near-zero-weight terms and re-scores on holdout. The
    b-anomaly multiplier is deliberately NOT a feature: it already scales
    `cl` in both the backtest and the live path, and as a standalone feature
    it was structurally zero (both training and inference passed None) — its
    fitted weight was exactly 0.0 in every run.

    `swarm` = min(rec/(clim+eps), 100)/100 — a scale-free recency-vs-
    climatology ratio the linear stack cannot form from the log-rate levels
    alone: a cell running 20x its background rate is a different beast from
    one merely high in both, and the ratio is computed from the same
    (clim, rec) arguments both sites already pass (no extra inputs).

    Tier-A #3 cross-domain features — OPT-IN via `extra`, shipped OFF (the
    published weight vector must match the live feature vector; the gate
    decides whether they ever publish):
      "bpt"    — normalized time since the cell's last M>=mcg mainshock
                 (raw days in, capped at BPT_CAP_DAYS; None = no recorded
                 event -> the cap = max renewal hazard under a BPT-shaped
                 time-dependence the background Poisson lacks)
      "strain" — bounded log10 of the cell's GSRM second invariant
                 (nanostrain/yr): tectonic loading as a static covariate

    TRAIN/SERVE CONTRACT: `clim` is the smoothed background ALONE at both
    sites — the live caller must pass lam_clim, not lam_bg_m (which already
    folds in w_rec*rec and would double-count the recent signal: once here,
    once in `rec`)."""
    p = min(max(p_pois if p_pois else 0.0, p_clip), 1.0 - p_clip)
    vals = {"logit": math.log(p / (1.0 - p)),
            "clim": math.log10(1.0 + clim * p_scale),
            "rec": math.log10(1.0 + rec * p_scale),
            "cl": math.log10(1.0 + cl * p_scale),
            "fault": min(fault_dist if fault_dist is not None else 9999.0, 500.0) / 500.0,
            "swarm": min(rec / (clim + 1e-6), 100.0) / 100.0}
    if "bpt" in extra:
        vals["bpt"] = min(max(bpt if bpt is not None else BPT_CAP_DAYS, 0.0),
                          BPT_CAP_DAYS) / BPT_CAP_DAYS
    if "strain" in extra:
        vals["strain"] = min(math.log10(1.0 + max(strain_inv or 0.0, 0.0)), 3.0) / 3.0
    keep = set(keep) if keep else None
    return tuple(v for name, v in vals.items()
                 if name == "logit" or name in extra
                 or keep is None or name in keep)


def _solve(A, b):
    """Gaussian elimination with partial pivoting for a small dense system.
    Returns None when singular."""
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            return None
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        for r in range(col + 1, n):
            f = M[r][col] / pv
            if f:
                for c in range(col, n + 1):
                    M[r][c] -= f * M[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = M[r][n] - sum(M[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / M[r][r]
    return x


def fit_logit_stack(rows, n_iter=8, ridge=1e-3, max_rows=800_000, min_n=500):
    """Logistic regression by IRLS (Newton-Raphson): the Hessian is only
    (nf+1)^2 so each iteration costs O(n*nf^2) and converges in a handful of
    steps where gradient descent needs hundreds (dependency-free). rows: list
    of (y, features-tuple). Returns the weight vector [w0..wnf], or None.
    ridge*1e-3 (10x the original 1e-4): the 7-weight stack overfit a weak
    signal — full-walk-forward IG went negative while the holdout stayed
    positive; the stronger L2 plus dropping the dead b-anomaly feature close
    that gap."""
    if len(rows) > max_rows:
        stride = len(rows) // max_rows + 1
        rows = rows[::stride]
    n = len(rows)
    if n < min_n:
        return None
    nf = len(rows[0][1])
    K = nf + 1
    w = [0.0] * K
    for _ in range(n_iter):
        g = [0.0] * K
        H = [[0.0] * K for _ in range(K)]
        for y, f in rows:
            z = w[0]
            for k in range(nf):
                z += w[k + 1] * f[k]
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            wgt = max(p * (1.0 - p), 1e-10)
            e = y - p
            xf = (1.0,) + f
            for i in range(K):
                xfi = xf[i] * e
                g[i] += xfi
                Hi = H[i]
                for j in range(i, K):
                    Hi[j] += wgt * xf[i] * xf[j]
        for i in range(K):
            for j in range(i):
                H[i][j] = H[j][i]
            H[i][i] += ridge * n
        dw = _solve(H, g)
        if dw is None:
            break
        for k in range(K):
            w[k] += dw[k]
    return w


def apply_logit_stack(w, feats):
    """P(event) from the fitted stack weights + a feature vector. A
    weight/feature mismatch (older artifact, newer code) truncates LOUDLY
    rather than crash the snapshot — safe only because new features are
    appended at the END of the vector, so the leading feats keep their
    trained positions."""
    if not w:
        return None
    if len(feats) > len(w) - 1:
        print(f"WARN: stack has {len(w) - 1} weights for {len(feats)} features"
              " — truncating (stale artifact?)", file=sys.stderr)
        feats = feats[:len(w) - 1]
    z = w[0]
    for k, f in enumerate(feats):
        z += w[k + 1] * f
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def backtest(events, mc, b, grid_deg, mstar, horizon_days, params=None, step_days=30.0,
             refit_days=90.0, bw_km=BG_BANDWIDTH_KM, mu_span_days=None, stack_keep=None,
             mstar2=0.0, b_span_days=None, shuffle_n=0, fine_grid=False, nbreakdown=False,
             s_fix=None, bt_start_days=None, x_features=(), b_anom_homog=False):
    """Walk-forward: at each origin, fit/refit background + triggering on the
    past, forecast the next horizon, score by Poisson LL (model vs smoothed
    background) and accumulate a reliability table.

    mstar may sit BELOW mc (the two-stratum design): rates are inferred on the
    >=mc backfill stratum, the target extrapolates below it via the GR ratio —
    no clamp (the old max(mstar, mc) is gone).

    bt_start_days: restrict origins to the modern era (days in event-day
    coords) — origins before the sub-mc backfill score against INCOMPLETE
    observations (M4.5-5.5 missing pre-2010), so a below-mc target's
    walk-forward must start after backfill_start + MLE_FIT_DAYS.

    Speed: kernel geometry is cached per event (computed once for all origins)
    and the temporal ETAS is refit every `refit_days` of origin time, blended
    50/50 with the previous fit (exponential smoothing — the MLE on a 3yr
    window is noisy; blending halves the refit-to-refit jump).

    Stacking: per-origin rate components are stored, the ETAS weight `s` is
    grid-searched on the first half of origins (max Poisson IG), then all
    metrics are scored at the fitted weight. It is published in
    calibration.json as `etas_weight` for the live forecast. The calibration
    map is published fit on ALL pairs; the first-half-only fit exists solely
    to evaluate the holdout honestly. Per-region (b, Mc) are refit on TRAIN
    ONLY — the earlier full-catalog fit leaked post-origin events into every
    forecast (look-ahead bias).

    Returns dict with information gain per earthquake, Brier scores (incl.
    holdout calibration), N-test, reliability, origins, total observed."""
    times = [d for _, d, *_ in events]
    start, end = times[0], times[-1]
    cells = candidate_cells(events, grid_deg)
    kern = kernel_cache(events, cells, grid_deg)
    plates = load_plates()
    bearings = fault_bearings(events, plates) if plates else None
    fault_dists = load_fault_dists()
    strain_cells = load_strain_cells()
    origins = []
    t = start + 365.0
    while t + horizon_days <= end:
        origins.append(t)
        t += step_days
    if bt_start_days is not None:
        origins = [t for t in origins if t >= bt_start_days]

    # pass 1: per-origin background components + triggering rate + observed
    frames = []            # (lam_clim, lam_rec, lam_cl, observed, b_region, mc_region)
    frame_bpts = []        # parallel: per-origin {cell: days since last M>=mc}
                           # (x_features only; None entries keep indices aligned)
    band_factors = []      # per-origin #4 level correction, applied at metric time
    origin_times = []      # parallel to frames — the shuffle null re-scores by origin window
    pr = None
    last_fit = None
    b_region = mc_region = None
    idx = 0                                      # events[:idx] = train (times sorted)
    r_idx = 0                                    # events[r_idx:idx] = last RECENT_BG_DAYS
    for t in origins:
        origin_times.append(t)
        while idx < len(times) and times[idx] < t:
            idx += 1
        if idx < 50:
            continue
        train = events[:idx]
        if params is not None:
            pr = params
            if b_region is None:
                b_region, mc_region = bspan_regions(train, t, b, mc, b_span_days)
                CELL_PARAMS.clear()
        elif pr is None or last_fit is None or t - last_fit >= refit_days:
            new = fit_etas_mle(train, mc, t0=start, t1=t)
            if new is None:
                continue
            if pr is not None:
                pr = {k: 0.5 * (new[k] + pr[k]) for k in ("mu", "K", "alpha", "c", "p")}
                pr["loglik"], pr["n"] = new["loglik"], new["n"]
            else:
                pr = new
            # per-region productivity (coordinate ascent) then full-history mu
            # (rate-balance) — both on TRAIN ONLY (no look-ahead); the mu
            # overwrite means the 50/50 blend applies to the shape params only
            pr["K_region"], pr["alpha_region"] = fit_region_k(train, mc, pr)
            mu_new = background_rate_full(train, mc, pr, mu_span_days=mu_span_days)
            # floor-pinning guard: the 0.05*lam_obs floor silently replaces the
            # balance when a short span can't form mu — surface it so the sweep
            # can eyeball which rows are pinned (not apples-to-apples)
            mu_floor = 0.05 * len(train) / max(train[-1][1] - train[0][1], 1e-9)
            pr["mu"], pr["mu_at_floor"] = mu_new, mu_new <= mu_floor * 1.001
            last_fit = t
            # regional (b, Mc) refit on TRAIN ONLY (no look-ahead), at the same
            # cadence — they drift slowly and CELL_PARAMS must match them;
            # with b_span_days they fit on the modern window (bspan_regions)
            b_region, mc_region = bspan_regions(train, t, b, mc, b_span_days)
            CELL_PARAMS.clear()
        while r_idx < idx and events[r_idx][1] < t - RECENT_BG_DAYS:
            r_idx += 1
        bg_window = [e for e in train if e[1] >= t - BG_WINDOW_DAYS]
        lam_clim = smoothed_background(bg_window, cells, pr["mu"], bw_km=bw_km,
                                       kern=kern, fault_dists=fault_dists,
                                       strain_cells=strain_cells)
        lam_rec = recent_bg(events, r_idx, idx, cells, pr["mu"], kern=kern, t_now=t)
        lam_cl = cluster_rate(train, cells, t, pr, mc, kern=kern, bearings=bearings)
        # foreshock covariate: boost the clustering rate in cells whose recent
        # local b has dropped well below the regional b (b falls before mains)
        b_anom = b_anomaly(events, r_idx, idx, grid_deg, t, b_region, mc_region, b, mc,
                           homog=b_anom_homog)
        if b_anom:
            lam_cl = {c: v * b_anom.get(c, 1.0) for c, v in lam_cl.items()}
        observed, observed2 = {}, {}
        for _, day, lat, lon, mag, _, _ in events:
            if t <= day < t + horizon_days and mag >= mstar:
                cc = cell_of(lat, lon, grid_deg)
                observed[cc] = observed.get(cc, 0) + 1
                if mstar2 > 0 and mag >= mstar2:
                    observed2[cc] = observed2.get(cc, 0) + 1
        # memory-lean frames: cells whose total expected contribution is
        # below ~1e-5 events per window contribute ~0 to every metric — the
        # IG cancels exactly between model and background (both drop the same
        # cells), the N-test reads the full observed dicts, and the S-test /
        # reliability are observed-driven (cells with observed counts are
        # always kept). Dropping the far-field kernel tails keeps the frames
        # to the meaningful cells — the difference between a 752-origin run
        # fitting and a 1500-origin run OOMing on the 11GB box.
        keep_cells = {c for c in set(lam_clim) | set(lam_rec) | set(lam_cl)
                      if observed.get(c, 0) > 0
                      or (lam_clim.get(c, 0.0) + lam_rec.get(c, 0.0)
                          + lam_cl.get(c, 0.0)) * horizon_days >= 1e-5}
        lam_clim = {c: v for c, v in lam_clim.items() if c in keep_cells}
        lam_rec = {c: v for c, v in lam_rec.items() if c in keep_cells}
        lam_cl = {c: v for c, v in lam_cl.items() if c in keep_cells}
        if x_features:
            # per-cell elapsed time since the last M>=mcg event (later events
            # overwrite earlier -> the map ends at the most recent). One pass
            # over the train slice per origin; only when the opt-in features
            # are on so the validated baseline stays bit-identical.
            bpt_map = {}
            for _, day, lat, lon, mag, _, _ in train:
                if mag >= mc:
                    bpt_map[cell_of(lat, lon, grid_deg)] = t - day
            frame_bpts.append(bpt_map)
        else:
            frame_bpts.append(None)
        frames.append((lam_clim, lam_rec, lam_cl, observed, b_region, mc_region, observed2))
        # #4: the band factor from TRAIN only (no look-ahead) — stored per
        # origin; the metric loops re-apply it via the module global
        band_factors.append(set_band_factor(train, mstar, mc, b, t_now=t))

    if not frames:
        return {"ig_per_quake": None, "origins": 0, "n_target": 0}

    # ensemble stacking: the ETAS weight `s` AND the recent-background weight
    # `w_rec` are grid-searched together on the first half of origins, against
    # a PURE-CLIMATOLOGY null — so the fitted IG measures the TOTAL skill the
    # added components bring (the earlier design hid the recent component
    # inside the null and read zero by construction).
    half = len(frames) // 2
    # three-way split (train / select / final-test): the weight grid-search
    # fits on the first third, the bw/hyperparameter SELECTION reads the
    # middle third, and the FINAL reported number comes from the last third —
    # untouched by any selection. Reporting a holdout statistic that also
    # selected the hyperparameter is optimistically biased (the max over 6
    # bandwidths is a selection statistic).
    t1 = len(frames) // 3
    t2 = 2 * len(frames) // 3

    def ig_proxy(s, w_rec, subset):
        """IG (model vs pure climatology) over the cells where the added
        components are active — cells with no recent or triggering rate cancel
        exactly in the model-minus-null difference, so this is exact."""
        ll_m = ll_bg = 0.0
        n_t = 0
        for fi, (lam_clim, lam_rec, lam_cl, observed, b_region, mc_region, observed2) in enumerate(subset):
            _apply_band_factor(band_factors[fi])
            for c in set(lam_rec) | set(lam_cl):
                rb, rmc, rc = cell_b_mc(c, b, b_region, mc_region, mc)
                frac = p_ge(mstar, mc, rb, rc)
                clim = lam_clim.get(c, 0.0)
                mu_m = max(clim + w_rec * lam_rec.get(c, 0.0) + s * lam_cl.get(c, 0.0),
                           1e-12) * frac * horizon_days
                mu_b = max(clim, 1e-12) * frac * horizon_days
                n = observed.get(c, 0)
                ll_m += -mu_m + n * math.log(mu_m)
                ll_bg += -mu_b + n * math.log(mu_b)
            n_t += sum(observed.values())
        return (ll_m - ll_bg) / n_t if n_t else -1e18

    w_grid = (0.0, 0.15, 0.25, 0.4, 0.6)
    # --fine-grid: the s=0.25 optimum sat at the second coarse grid point —
    # the finer grid resolves the region below it (the ensemble may want less)
    s_grid = ((0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.45, 0.5, 0.75, 1.0, 1.25, 1.5)
              if fine_grid else (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5))
    s_best, w_best = 1.0, RECENT_BG_WEIGHT
    if s_fix is not None:
        # --s: fixed ETAS weight (skip the grid search; 0 = background-only
        # diagnostic). The recent-weight grid still runs honestly at the
        # fixed s, so the attribution isolates the trigger term alone.
        if half >= 10:
            s_best, w_best = s_fix, max(w_grid, key=lambda w: ig_proxy(s_fix, w, frames))
        else:
            s_best, w_best = s_fix, RECENT_BG_WEIGHT
    elif params is None and half >= 10:
        # published weights: fitted on ALL origins (the live forecast uses them)
        s_best, w_best = max(((s, w) for s in s_grid for w in w_grid),
                             key=lambda sw: ig_proxy(sw[0], sw[1], frames))
    s_honest, w_honest = s_best, w_best
    if params is None and half >= 10:
        # honest evaluation: fit on the first half only, score the second half
        s_honest, w_honest = max(((s, w) for s in s_grid for w in w_grid),
                                 key=lambda sw: ig_proxy(sw[0], sw[1], frames[:t1]))

    # pass 2: final metrics at the fitted weights
    ll_model = ll_bg = 0.0
    n_target = 0
    model_pairs, pairs_region = [], []
    exp_m_cache, exp_bg_cache = [], []           # the shuffle null re-scores these, no p_ge recompute
    rel = {lb: [0, 0] for lb in REL_BINS[:-1]}
    zs, zs2, s_deltas, m_resids = [], [], [], []
    nb_z = {}                                    # region -> per-origin z list (the nbreakdown)
    per_origin = []                              # (ll_model, ll_bg, n_observed, n_fc) per origin
    n_target2 = 0
    n_fc2_total = 0.0
    per_origin2 = []                             # (n_observed, n_fc) at mstar2 — per-threshold phi
    s_pos = m_under = m_n = 0
    for fi, (lam_clim, lam_rec, lam_cl, observed, b_region, mc_region, observed2) in enumerate(frames):
        _apply_band_factor(band_factors[fi])
        exp_m, exp_bg, exp_m2 = {}, {}, {}
        for c in set(lam_clim) | set(lam_rec) | set(lam_cl):
            rn = region_of(c[0], c[1])
            rb = (rn and b_region.get(rn)) or b
            frac = p_ge(mstar, mc, rb, region_corner(rn))
            frac2 = p_ge(mstar2, mc, rb, region_corner(rn)) if mstar2 > 0 else 0.0
            clim = lam_clim.get(c, 0.0)
            tot = clim + w_best * lam_rec.get(c, 0.0) + s_best * lam_cl.get(c, 0.0)
            if tot > 0:
                exp_m[c] = tot * frac * horizon_days
                if mstar2 > 0:
                    exp_m2[c] = tot * frac2 * horizon_days
            if clim > 0:
                exp_bg[c] = clim * frac * horizon_days
        ll_m = poisson_loglik(exp_m, observed)
        ll_bg_f = poisson_loglik(exp_bg, observed)
        ll_model += ll_m
        ll_bg += ll_bg_f
        if shuffle_n > 0:                            # the caches only exist for the shuffle null
            exp_m_cache.append(dict(exp_m))
            exp_bg_cache.append(dict(exp_bg))
        n_target += sum(observed.values())
        n_target2 += sum(observed2.values())
        per_origin.append((ll_m, ll_bg_f, sum(observed.values()), sum(exp_m.values())))
        if nbreakdown:
            acc = {}
            for c, mu in exp_m.items():
                rn = region_of(c[0], c[1]) or "other"
                a = acc.setdefault(rn, [0.0, 0.0])
                a[0] += observed.get(c, 0)
                a[1] += mu
            for rn, (n_r, f_r) in acc.items():
                nb_z.setdefault(rn, []).append((n_r - f_r) / math.sqrt(max(f_r, 1e-9)))
        # N-test (Poisson z-score on total counts): detects count
        # over/under-prediction that information gain can miss.
        n_fc = sum(exp_m.values())
        zs.append((sum(observed.values()) - n_fc) / math.sqrt(max(n_fc, 1e-9)))
        if mstar2 > 0:
            n_fc2 = sum(exp_m2.values())
            n_fc2_total += n_fc2
            per_origin2.append((sum(observed2.values()), sum(exp_m2.values())))
            zs2.append((sum(observed2.values()) - n_fc2) / math.sqrt(max(n_fc2, 1e-9)))
        probs = forecast_probs(exp_m)
        # S-test: multinomial LL of the observed counts under the model's
        # normalized spatial rates vs the background's — isolates the spatial
        # allocation skill (the IG mixes spatial + temporal).
        tot_m = sum(exp_m.values())
        tot_b = sum(exp_bg.values())
        if tot_m > 0 and tot_b > 0 and observed:
            ll_s_m = ll_s_b = 0.0
            for c, n in observed.items():
                pm = max(exp_m.get(c, 0.0) / tot_m, 1e-12)
                pb = max(exp_bg.get(c, 0.0) / tot_b, 1e-12)
                ll_s_m += n * math.log(pm)
                ll_s_b += n * math.log(pb)
            s_deltas.append(ll_s_m - ll_s_b)
            s_pos += 1 if ll_s_m > ll_s_b else 0
        # M-test: total-rate median max magnitude vs the observed max — detects
        # magnitude-distribution (E[Mmax]) under-prediction.
        obs_max = None
        for _, day, lat, lon, mag, _, _ in events:
            if t <= day < t + horizon_days and mag >= mstar and (obs_max is None or mag > obs_max):
                obs_max = mag
        med_max = median_max_mag(tot_m / horizon_days, mc, b, horizon_days)
        if obs_max is not None and med_max is not None:
            m_resids.append(obs_max - med_max)
            m_n += 1
            m_under += 1 if obs_max > med_max else 0
        for c, prob in probs.items():
            y = 1 if observed.get(c, 0) > 0 else 0
            model_pairs.append((prob, y))
            pairs_region.append((prob, y, region_of(c[0], c[1])))
            for k, lb in enumerate(REL_BINS[:-1]):
                if lb <= prob < REL_BINS[k + 1]:
                    rel[lb][0] += 1
                    rel[lb][1] += y
                    break
    ig = (ll_model - ll_bg) / n_target if n_target else None
    # ig_holdout = the SELECTION slice (middle third): the bw/hyperparameter
    # sweep reads THIS — it is a selection statistic, not the reported number.
    # ig_final_test = the untouched final third: THE reported number.
    ig_holdout = ig_proxy(s_honest, w_honest, frames[t1:t2]) if params is None and t1 >= 10 else None
    ig_final_test = ig_proxy(s_honest, w_honest, frames[t2:]) if params is None and t2 >= 10 else None
    # significance of the IG (CSEP-style): paired per-origin diffs -> T-test,
    # plus a bootstrap CI resampling origins (the independent unit). A gain
    # with a CI straddling 0 is not a decision.
    ig_t, ig_p = ig_t_test([m - g for m, g, _, _ in per_origin]) if per_origin else (None, None)
    ig_ci = ig_bootstrap_ci(per_origin) if per_origin else None
    # holdout-split N-test: the mu span is a tuned hyperparameter, so the span
    # sweep selects on the HELD-OUT second half of origins (the same discipline
    # as the weight grid-search) — choosing it on the full walk-forward inflates.
    # n_fail_frac is the primary miscalibration readout: mean-z can sit near 0
    # while the tails still fail (0.142 today vs ~0.05 nominal).
    n_z_hold_od = n_fail_hold_od = None
    phi_train = None
    if params is None and t1 >= 10 and per_origin:
        zs_h = [(n - f) / math.sqrt(max(f, 1e-9)) for _, _, n, f in per_origin[t1:t2]]
        n_z_hold = sum(zs_h) / len(zs_h)
        n_fail_hold = sum(1 for z in zs_h if abs(z) > 2) / len(zs_h)
        # phi for the SELECTION slice comes from the TRAINING origins (the
        # first third) — the selection slice is too thin to pin the
        # dispersion, and estimating phi on the slice it corrects is circular.
        devs_t = [n - f for _, _, n, f in per_origin[:t1]]
        mean_fc_t = sum(f for _, _, _, f in per_origin[:t1]) / len(per_origin[:t1])
        if mean_fc_t > 0:
            phi_train = sum(d * d for d in devs_t) / len(devs_t) / mean_fc_t
            sq_t = math.sqrt(phi_train)
            n_z_hold_od = n_z_hold / sq_t
            n_fail_hold_od = sum(1 for z in zs_h if abs(z) / sq_t > 2) / len(zs_h)
    else:
        n_z_hold = n_fail_hold = None
    # final-third N-test: THE reported number's calibration check — same
    # train-phi correction, applied to the untouched slice.
    n_z_final = n_fail_final = None
    if params is None and t2 >= 10 and per_origin:
        zs_f = [(n - f) / math.sqrt(max(f, 1e-9)) for _, _, n, f in per_origin[t2:]]
        n_z_final = sum(zs_f) / len(zs_f)
        n_fail_final = sum(1 for z in zs_f if abs(z) > 2) / len(zs_f)
        if n_z_hold_od is not None:
            sq_t = math.sqrt(phi_train)
            n_z_final = n_z_final / sq_t
            n_fail_final = sum(1 for z in zs_f if abs(z) / sq_t > 2) / len(zs_f)

    # overdispersion check (the ruler, part 2): Poisson z-scores assume
    # Var(n) = E[n]; ETAS clustering makes counts overdispersed, which
    # inflates |z| — a high fail fraction can be a measurement artifact
    # rather than model hotness. phi = Var_emp(n - n_fc) / mean(n_fc);
    # corrected z = z / sqrt(phi).
    #
    # CAVEAT (v6.4a, 2026-11-27): the msq statistic E[(n-f)^2]/E[f] CONFLATES
    # squared level bias with variance. When the forecast is unbiased
    # (M5.8-era: mean z ~ -0.97) it is a genuine dispersion estimate (phi ~ 2.2);
    # at M>=4.5 the documented 0.40x level gap dominates (bias^2 ~ 81% of msq)
    # and the "corrected" z is structurally mean_dev/RMS_dev ~ <1 — a
    # bias-to-RMS ratio with near-zero power against the stable level bias.
    # n_decomp below logs the split so the artifact carries the evidence.
    n_var_ratio = n_z_mean_od = n_fail_od = None
    n_decomp = None
    if per_origin:
        devs = [n - f for _, _, n, f in per_origin]
        mean_fc = sum(f for _, _, _, f in per_origin) / len(per_origin)
        if mean_fc > 0:
            msq = sum(d * d for d in devs) / len(devs)
            n_var_ratio = msq / mean_fc
            mean_dev_g = sum(devs) / len(devs)
            var_dev_g = msq - mean_dev_g * mean_dev_g
            n_z_mean_od = sum(zs) / len(zs) / math.sqrt(n_var_ratio) if zs else None
            n_fail_od = sum(1 for z in zs if abs(z) / math.sqrt(n_var_ratio) > 2) / len(zs) if zs else None
            decomp_g = {"n_origins": len(devs), "mean_fc": mean_fc,
                        "mean_dev": mean_dev_g, "msq": msq,
                        "var_dev": var_dev_g, "phi_msq": n_var_ratio,
                        "phi_disp": var_dev_g / mean_fc}
            decomp_t = None
            if phi_train is not None:
                msq_t = phi_train * mean_fc_t
                mean_dev_t = sum(devs_t) / len(devs_t)
                var_dev_t = msq_t - mean_dev_t * mean_dev_t
                decomp_t = {"n_origins": len(devs_t), "mean_fc": mean_fc_t,
                            "mean_dev": mean_dev_t, "msq": msq_t,
                            "var_dev": var_dev_t, "phi_msq": phi_train,
                            "phi_disp": var_dev_t / mean_fc_t}
            n_decomp = {"train": decomp_t, "global": decomp_g}

    # per-threshold phi: overdispersion is magnitude-dependent — M>=6.5 counts
    # are far less inflated by within-catalog aftershock bursts (sparser, less
    # clustered in count terms), so phi at 6.5 is almost certainly closer to 1.
    # Reusing phi_5.8 over-shrinks z_6.5 and misreads the fingerprint. Each
    # threshold gets its own phi.
    n_var_ratio2 = n_z_mean_od2 = n_fail_od2 = None
    if per_origin2:
        devs2 = [n - f for n, f in per_origin2]
        mean_fc2 = sum(f for _, f in per_origin2) / len(per_origin2)
        if mean_fc2 > 0:
            n_var_ratio2 = sum(d * d for d in devs2) / len(devs2) / mean_fc2
            sq2 = math.sqrt(n_var_ratio2)
            n_z_mean_od2 = sum(zs2) / len(zs2) / sq2 if zs2 else None
            n_fail_od2 = sum(1 for z in zs2 if abs(z) / sq2 > 2) / len(zs2) if zs2 else None

    # spatially-shuffled null: permute the epicenters' cells across the catalog
    # (keeping each event's time) — destroys the space-time association. The
    # model's expected counts are FIXED (fitted on the real data); the shuffled
    # observed re-scores the IG from the caches (no p_ge recompute, so this is
    # cheap). If the real IG sits above the shuffled distribution, the spatial
    # allocation is real — this is what separates "better spatial forecast"
    # from "gave up and predicted the base rate" on a wide-bandwidth field.
    ig_shuffle_p = None
    if shuffle_n > 0 and len(frames) >= 20 and ig is not None:
        import random
        rng = random.Random(12345)
        cells_pre = [cell_of(ev[2], ev[3], grid_deg) for ev in events]
        igs_shuf = []
        for _ in range(shuffle_n):
            perm = cells_pre[:]
            rng.shuffle(perm)
            ll_m_s = ll_bg_s = 0.0
            n_t_s = 0
            j0 = 0
            for fi, t in enumerate(origin_times):
                while j0 < len(events) and events[j0][1] < t:
                    j0 += 1
                j1 = j0
                obs_s = {}
                while j1 < len(events) and events[j1][1] < t + horizon_days:
                    if events[j1][4] >= mstar:
                        cc = perm[j1]
                        obs_s[cc] = obs_s.get(cc, 0) + 1
                    j1 += 1
                ll_m_s += poisson_loglik(exp_m_cache[fi], obs_s)
                ll_bg_s += poisson_loglik(exp_bg_cache[fi], obs_s)
                n_t_s += sum(obs_s.values())
            if n_t_s:
                igs_shuf.append((ll_m_s - ll_bg_s) / n_t_s)
        igs_shuf.sort()
        ig_shuffle_p = (sum(1 for v in igs_shuf if v >= ig) / len(igs_shuf)
                        if igs_shuf else None)

    # paired permutation test (CSEP-style T-test): per-origin IG difference
    # between model and climatology; null = random sign flips across origins.
    ig_paired_p_holdout = ig_paired_p_final = None
    ig_paired_p_holdout_h = ig_paired_p_final_h = ig_paired_diff_h = None
    if params is None and per_origin:
        def paired_perm_test(origin_slice, n_perm=10000):
            # local import: `random` is otherwise only bound when the
            # shuffle-null block ran (shuffle_n > 0) — a --shuffle-null 0 run
            # would hit NameError here and kill the backtest at the finish line
            import random
            diffs = []
            for ll_m, ll_bg, n_obs, _ in origin_slice:
                if n_obs > 0:
                    diffs.append((ll_m - ll_bg) / n_obs)
            if not diffs:
                return None
            obs_mean = sum(diffs) / len(diffs)
            rng = random.Random(12345)
            null_ge = 0
            for _ in range(n_perm):
                perm_mean = sum(d * (1 if rng.random() < 0.5 else -1) for d in diffs) / len(diffs)
                if perm_mean >= obs_mean:
                    null_ge += 1
            return null_ge / n_perm

        if t1 >= 10:
            ig_paired_p_holdout = paired_perm_test(per_origin[t1:t2])
        if t2 >= 10:
            ig_paired_p_final = paired_perm_test(per_origin[t2:])

        # HONEST-weights variant (selection-safe; closes the published-
        # weights caveat): the p-values above are computed on per-origin
        # LLs at the PUBLISHED ensemble weights (s_best/w_best, fitted on
        # ALL origins). This variant recomputes the paired diffs at the
        # honest weights (s_honest/w_honest, fitted on the TRAINING third
        # only) over the selection + final slices, using exactly the
        # ig_proxy formulation (active cells only, same normalization as
        # the honest IG headline) so the two are directly comparable.
        # Inactive cells (clim-only) contribute zero to the LL diff by
        # construction, so the diff is identical to the published variant's
        # per-origin diff up to the weight change; the permutation is
        # therefore a genuine weight-sensitivity check, not a new null.
        ig_paired_p_holdout_h = ig_paired_p_final_h = None
        ig_paired_diff_h = None
        if t1 >= 10 and t2 >= 10:
            per_origin_h = []
            for fi in range(t1, len(frames)):
                lam_clim, lam_rec, lam_cl, observed, b_region, mc_region, _o2 = frames[fi]
                _apply_band_factor(band_factors[fi])
                ll_m_h = ll_bg_h = 0.0
                n_act = 0
                for c in set(lam_rec) | set(lam_cl):
                    rb, _rmc, rc = cell_b_mc(c, b, b_region, mc_region, mc)
                    frac = p_ge(mstar, mc, rb, rc)
                    clim = lam_clim.get(c, 0.0)
                    mu_m = max(clim + w_honest * lam_rec.get(c, 0.0)
                               + s_honest * lam_cl.get(c, 0.0),
                               1e-12) * frac * horizon_days
                    mu_b = max(clim, 1e-12) * frac * horizon_days
                    n = observed.get(c, 0)
                    ll_m_h += -mu_m + n * math.log(mu_m)
                    ll_bg_h += -mu_b + n * math.log(mu_b)
                    n_act += n
                per_origin_h.append((ll_m_h, ll_bg_h, n_act, 0.0))
            ig_paired_p_holdout_h = paired_perm_test(per_origin_h[:t2 - t1])
            ig_paired_p_final_h = paired_perm_test(per_origin_h[t2 - t1:])
            diffs_h = [(m - g) / n for m, g, n, _ in per_origin_h if n > 0]
            ig_paired_diff_h = (sum(diffs_h) / len(diffs_h) if diffs_h else None)

    # per-stratum N-test breakdown: which REGION drives the residual one-signed
    # bias (the corrected mean z -0.654)? The per-region z's locate the bias —
    # measure first, then target the fix (per-region alpha / K_r / depth).
    n_breakdown = None
    if nbreakdown and nb_z:
        n_breakdown = {}
        for rn, zs_r in sorted(nb_z.items()):
            n_r = len(zs_r)
            n_breakdown[rn] = {
                "origins": n_r,
                "z_mean": sum(zs_r) / n_r,
                "fail_frac": sum(1 for z in zs_r if abs(z) > 2) / n_r,
                "z_mean_corr": (sum(zs_r) / n_r / math.sqrt(phi_train)) if phi_train else None}

    # ML stacking layer: features per cell from the rate components, logistic
    # trained on the first half of origins, Brier-evaluated on the held-out
    # second half against the raw Poisson on the same rows — honest comparison.
    stack_w = brier_stack = brier_poiss = None
    stack_w_region = brier_stack_region = None
    if params is None and half >= 10:

        def stack_rows(subset):
            rows = []
            for fi, (lam_clim, lam_rec, lam_cl, observed, b_region, mc_region, observed2) in enumerate(subset):
                _apply_band_factor(band_factors[fi])
                exp = {}
                for c in set(lam_clim) | set(lam_rec) | set(lam_cl):
                    rn = region_of(c[0], c[1])
                    rb = (rn and b_region.get(rn)) or b
                    frac = p_ge(mstar, mc, rb, region_corner(rn))
                    tot = (lam_clim.get(c, 0.0) + w_best * lam_rec.get(c, 0.0)
                           + s_best * lam_cl.get(c, 0.0))
                    if tot > 0:
                        exp[c] = 1.0 - math.exp(-tot * frac * horizon_days)
                for c, p_pois in exp.items():
                    y = 1 if observed.get(c, 0) > 0 else 0
                    fd = fault_dists.get(_fault_key(c)) if fault_dists else None
                    bpt = (frame_bpts[fi].get(c) if (x_features and frame_bpts[fi]
                                                     is not None) else None)
                    rows.append((y, stack_features(p_pois, lam_clim.get(c, 0.0),
                                                   lam_rec.get(c, 0.0),
                                                   lam_cl.get(c, 0.0), fd,
                                                   keep=stack_keep, extra=x_features,
                                                   bpt=bpt,
                                                   strain_inv=((strain_cells or {}).get(_fault_key(c))
                                                               if "strain" in x_features else None)),
                                 region_of(c[0], c[1])))
            return rows

        all_rows = stack_rows(frames[:half])
        stack_w = fit_logit_stack([(y, f) for y, f, _ in all_rows])
        if stack_w:
            eval_rows = stack_rows(frames[half:])
            brier_stack = brier([(apply_logit_stack(stack_w, f), y) for y, f, _ in eval_rows])
            brier_poiss = brier([(1.0 / (1.0 + math.exp(-f[0])), y) for y, f, _ in eval_rows])
            # per-region stacks: the ETAS signal varies by region and a global
            # logit averages it away. Regions with too few training rows fall
            # back to the global weights at eval time.
            eval_by_region = {}
            for y, f, rn in eval_rows:
                if rn:
                    eval_by_region.setdefault(rn, []).append((y, f))
            w_region = {}
            for rn in eval_by_region:
                tr = [(y, f) for y, f, r in all_rows if r == rn]
                wr = fit_logit_stack(tr, min_n=300) if len(tr) >= 300 else None
                if wr:
                    w_region[rn] = wr
            if w_region:
                rows = []
                for y, f, rn in eval_rows:
                    wr = w_region.get(rn)
                    rows.append((apply_logit_stack(wr, f) if wr
                                 else apply_logit_stack(stack_w, f), y))
                brier_stack_region = brier(rows)
            stack_w_region = w_region or None

    # calibration: the PUBLISHED maps are fit on ALL pairs (the most recent
    # data matters most live); the first-half-only fit evaluates the holdout
    # honestly. Per-region maps sharpen where the alert-driving probs live.
    cal_full, regions_full = fit_calibration_regions(pairs_region)
    half_pairs = len(pairs_region) // 2
    cal_hold, regions_hold = fit_calibration_regions(pairs_region[:half_pairs])
    brier_raw = brier([(p, y) for p, y, _ in pairs_region[half_pairs:]])
    brier_cal = brier([(apply_calibration(p, cal_hold, regions_hold, r), y)
                       for p, y, r in pairs_region[half_pairs:]])
    # Tier-2 decision quantification on the untouched final-test slice, at the
    # FROZEN ratios (action_thresholds.json) — the decision layer's evidence
    decision = decision_eval([(apply_calibration(p, cal_hold, regions_hold, r), y)
                              for p, y, r in pairs_region[half_pairs:]])
    return {"ig_per_quake": ig, "ig_holdout": ig_holdout, "ll_model": ll_model, "ll_bg": ll_bg,
            "ig_final_test": ig_final_test,
            "n_z_final": n_z_final, "n_fail_final_frac": n_fail_final,
            "ig_t_stat": ig_t, "ig_p_value": ig_p, "ig_ci": ig_ci,
            "brier": brier(model_pairs), "brier_holdout_raw": brier_raw,
            "brier_holdout_cal": brier_cal, "calibration": cal_full, "regions": regions_full,
            "etas_weight": s_best, "recent_weight": w_best,
            "stack_weights": stack_w, "brier_stack_holdout": brier_stack,
            "brier_poiss_holdout": brier_poiss,
            "stack_weights_region": stack_w_region,
            "brier_stack_holdout_region": brier_stack_region,
            "s_test_mean": sum(s_deltas) / len(s_deltas) if s_deltas else None,
            "s_test_pos_frac": s_pos / len(s_deltas) if s_deltas else None,
            "m_test_mean": sum(m_resids) / len(m_resids) if m_resids else None,
            "m_test_under_frac": m_under / m_n if m_n else None,
            "n_z_mean": sum(zs) / len(zs) if zs else None,
            "n_fail_frac": sum(1 for z in zs if abs(z) > 2) / len(zs) if zs else None,
            "reliability": rel,
            "origins": len(origins), "n_target": n_target,
            "mu_span_days": mu_span_days,
            "n_z_holdout_mean": n_z_hold, "n_fail_holdout_frac": n_fail_hold,
            "n_var_ratio": n_var_ratio, "n_z_mean_od": n_z_mean_od,
            "n_fail_frac_od": n_fail_od,
            "n_decomp": n_decomp,
            "n_var_ratio2": n_var_ratio2, "n_z_mean_od2": n_z_mean_od2,
            "n_fail_frac_od2": n_fail_od2,
            "n_z_holdout_od": n_z_hold_od, "n_fail_holdout_od": n_fail_hold_od,
            "n_z2_mean": (sum(zs2) / len(zs2) if zs2 else None),
            "n_fail2_frac": (sum(1 for z in zs2 if abs(z) > 2) / len(zs2) if zs2 else None),
            "n_fc_mean": (sum(f for _, _, _, f in per_origin) / len(per_origin)
                          if per_origin else None),
            "n_fc2_mean": (n_fc2_total / len(zs2) if zs2 else None),
            "n_target2": n_target2 if mstar2 > 0 else None,
            "b_span_days": b_span_days,
            "stack_keep": list(stack_keep) if stack_keep else None,
            "x_features": list(x_features) if x_features else None,
            "b_anom_homog": bool(b_anom_homog),
            "bg_bandwidth_km": bw_km, "mstar2": mstar2 if mstar2 > 0 else None,
            "ig_shuffle_p": ig_shuffle_p, "shuffle_n": shuffle_n if shuffle_n > 0 else None,
            "ig_paired_p_holdout": ig_paired_p_holdout,
            "ig_paired_p_final": ig_paired_p_final,
            "ig_paired_p_holdout_honest": ig_paired_p_holdout_h,
            "ig_paired_p_final_honest": ig_paired_p_final_h,
            "ig_paired_diff_honest": ig_paired_diff_h,
            "n_breakdown": n_breakdown,
            "mu_final": pr.get("mu"), "mu_at_floor": pr.get("mu_at_floor"),
            "band_factor": (band_factors[-1] if band_factors else None),
            "band_factor_mean": (sum(band_factors) / len(band_factors)
                                 if band_factors else None),
            "decision": decision}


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
        integ = omori_forward_mass(d_ago + c, horizon_days, q)
        rn = region_of(lat, lon)
        kr = (rn and (params.get("K_region") or {}).get(rn)) or K
        al = (rn and (params.get("alpha_region") or {}).get(rn)) or alpha
        n_aft = kr * math.exp(al * (mag - mc)) * integ
        if dep is not None and dep >= DEEP_DEPTH_KM:
            n_aft *= DEEP_PRODUCTIVITY
        rb = (rn and (b_region or {}).get(rn)) or b
        frac = p_ge(mag - 1.0, mc, rb, region_corner(rn))
        prob = 1.0 - math.exp(-n_aft * frac)
        out.append({"lat": round(lat, 1), "lon": round(lon, 1), "mag": mag,
                    "days_ago": round(d_ago, 1), "p_aft": round(prob, 4)})
    return sorted(out, key=lambda x: -x["p_aft"])[:top_n]


def forecast_snapshot(events, mc, b, grid_deg, mstar, horizons, params=None, cal=None,
                      etas_weight=None, recent_weight=None, mu_span_days=None,
                      b_span_days=None, kern=None):
    """One MLE fit + one background/trigger build, forecasts at every horizon
    in `horizons` (they share the rate components — only the Poisson mean ×
    horizon differs). Returns (params, {horizon: [top cells]}) with calibrated
    probabilities, per-region (b, Mc), and the median max magnitude per cell.
    `etas_weight`/`recent_weight` are the backtest-fitted ensemble weights
    (calibration.json); defaults fall back to the module constants. mstar may
    sit below mc (the two-stratum design — the GR ratio extrapolates). `kern`:
    a prebuilt kernel cache (run_all builds it once for the dynamic + hazard
    views) — None builds it here."""
    pr = params or fit_etas_mle(events, mc)
    if pr is None:
        raise SystemExit("ETAS MLE failed — need more events")
    if "K_region" not in pr:
        pr["K_region"], pr["alpha_region"] = fit_region_k(events, mc, pr)
    # mu span: explicit arg wins; otherwise the value persisted in
    # calibration.json — so live and backtest measure with the same mu
    ms_span = mu_span_days if mu_span_days is not None else (
        cal.get("mu_span_days") if isinstance(cal, dict) else None)
    pr["mu"] = background_rate_full(events, mc, pr, mu_span_days=ms_span)
    # b span: same pattern as mu — explicit arg wins, else calibration.json.
    # The GLOBAL b/Mc recompute needs the DB (the caller's job: main does it
    # via --b-span, run_all must read calibration.json); here the regional
    # b/Mc are refit on the modern window so the per-region structure follows
    # the span the backtest validated.
    bs_span = b_span_days if b_span_days is not None else (
        cal.get("b_span_days") if isinstance(cal, dict) else None)
    # stack keep: the live feature vector must match the PUBLISHED weight
    # vector (an ablated 3-feature stack needs a 3-feature vector at inference)
    live_keep = tuple(cal["stack_keep"]) if isinstance(cal, dict) and cal.get("stack_keep") else None
    cells = candidate_cells(events, grid_deg)
    t_now = events[-1][1]
    b_region, mc_region = bspan_regions(events, t_now, b, mc, bs_span)
    CELL_PARAMS.clear()
    # #4: the band-factor level correction, recomputed per serve cycle (same
    # cadence as K_region/alpha_region) — the below-mc GR extrapolation then
    # matches the deconvolved observed band rate
    set_band_factor(events, mstar, mc, b, t_now=t_now)
    kern = kern or kernel_cache(events, cells, grid_deg)
    plates = load_plates()
    bearings = fault_bearings(events, plates) if plates else None
    fault_dists = load_fault_dists()
    if not cal:
        # ships uncalibrated probabilities — must be loud (the snapshot dict
        # also carries "calibrated": false for the API to surface)
        print("WARN: no calibration map — shipping UNCALIBRATED probabilities", file=sys.stderr)
    cal_map = cal.get("map") if isinstance(cal, dict) else cal
    regions_map = cal.get("regions") if isinstance(cal, dict) else None
    stack_w = cal.get("stack_weights") if isinstance(cal, dict) else None
    s_w = etas_weight if etas_weight is not None else (
        cal.get("etas_weight") if isinstance(cal, dict) else None)
    s_w = 1.0 if s_w is None else s_w
    w_rec = recent_weight if recent_weight is not None else (
        cal.get("recent_weight") if isinstance(cal, dict) else None)
    w_rec = RECENT_BG_WEIGHT if w_rec is None else w_rec
    bg_window = [e for e in events if e[1] >= t_now - BG_WINDOW_DAYS]
    live_bw = (cal or {}).get("bg_bandwidth_km") if isinstance(cal, dict) else None
    strain_cells = load_strain_cells()
    lam_clim = smoothed_background(bg_window, cells, pr["mu"], bw_km=live_bw or BG_BANDWIDTH_KM,
                                   kern=kern,
                                   fault_dists=fault_dists, strain_cells=strain_cells)
    i0 = len(events)
    while i0 > 0 and events[i0 - 1][1] >= t_now - RECENT_BG_DAYS:
        i0 -= 1
    lam_rec = recent_bg(events, i0, len(events), cells, pr["mu"], kern=kern, t_now=t_now)
    # integral_horizons: every integer day up to the widest horizon (the
    # "how soon" split — per-day shares of each horizon's mass under the
    # fitted Omori decay, a display diagnostic that never touches the
    # published probabilities) plus the horizons themselves
    max_h = max(horizons)
    integ_hs = sorted(set([float(d) for d in range(1, int(max_h) + 1)] + list(horizons)))
    lam_cl, cl_integ = cluster_rate(events, cells, t_now, pr, mc, kern=kern,
                                    bearings=bearings, integral_horizons=integ_hs)
    # foreshock covariate homogenization — opt-in via the PUBLISHED artifact
    # (cal["b_anom_homog"]), never active in code alone (same pattern as
    # cal["x_features"])
    b_anom = b_anomaly(events, i0, len(events), grid_deg, t_now, b_region, mc_region, b, mc,
                       homog=bool((cal or {}).get("b_anom_homog")
                                  if isinstance(cal, dict) else False))
    if b_anom:
        lam_cl = {c: v * b_anom.get(c, 1.0) for c, v in lam_cl.items()}
        cl_integ = {T: {c: v * b_anom.get(c, 1.0) for c, v in d.items()}
                    for T, d in cl_integ.items()}
    lam_bg_m = dict(lam_clim)
    for c, v in lam_rec.items():
        lam_bg_m[c] = lam_bg_m.get(c, 0.0) + w_rec * v
    lam_cl_s = {c: s_w * v for c, v in lam_cl.items()}
    # Tier-A #3 cross-domain stack features — opt-in via the PUBLISHED
    # calibration artifact (cal["x_features"]); never active in code alone.
    x_feats = tuple(cal.get("x_features") or ()) if isinstance(cal, dict) else ()
    bpt_live = None
    if x_feats:
        bpt_live = {}
        for _, day, lat, lon, mag, _, _ in events:
            if mag >= mc:
                bpt_live[cell_of(lat, lon, grid_deg)] = t_now - day
    # horizon the calibration map was FIT at — non-reference horizons must be
    # rescaled through it (exact Poisson transform), not mapped raw
    h_ref = cal.get("horizon_days") if isinstance(cal, dict) else None
    out = {}
    for h in horizons:
        exp = expected_counts(lam_bg_m, lam_cl_s, b, mstar, mc, h, b_region, mc_region, mc)
        probs = forecast_probs(exp)
        top = sorted(probs.items(), key=lambda kv: -kv[1])[:10]
        # per-region top-ups: the global top-10 concentrates on the currently
        # hottest sequences (one active swarm can claim every slot), so a
        # zoomed regional view (himalaya etc.) would render empty even though
        # the model has a ranked forecast there. Publish each region's own
        # best cells (deduped against the global picks) so every region's map
        # shows its actual local top. Same calibration path as global cells;
        # they join the archived record and accrue per-region verification
        # evidence via coverage_from_archive (honest, not display-only).
        chosen = {c for c, _ in top}
        by_rn = {}
        for c, p in probs.items():
            rn = region_of(c[0], c[1])
            if rn is not None:
                by_rn.setdefault(rn, []).append((p, c))
        regional_top = []
        for rn, lst in by_rn.items():
            for p, c in sorted(lst, key=lambda kv: -kv[0])[:REGIONAL_TOP_N]:
                if c not in chosen:
                    chosen.add(c)
                    regional_top.append((c, p))
        top = top + sorted(regional_top, key=lambda kv: -kv[1])
        cells_out = []
        for c, p in top:
            fd = fault_dists.get(_fault_key(c)) if fault_dists else None
            # clim = smoothed background ALONE — lam_bg_m folds in w_rec*rec,
            # which would double-count the recent signal (once here, once in
            # the `rec` feature) and skew inference vs the trained weights
            feats = stack_features(p, lam_clim.get(c, 0.0), lam_rec.get(c, 0.0),
                                   lam_cl.get(c, 0.0), fd, keep=live_keep,
                                   extra=x_feats,
                                   bpt=(bpt_live.get(c) if bpt_live else None),
                                   strain_inv=((strain_cells or {}).get(_fault_key(c))
                                               if "strain" in x_feats else None))
            p_ml = apply_logit_stack(stack_w, feats) if stack_w else None
            rn = region_of(c[0], c[1])
            if h_ref and abs(h - h_ref) > 1e-9:
                p_cal = apply_calibration_hz(p, h, h_ref, cal_map, regions_map, rn)
            else:
                p_cal = apply_calibration(p, cal_map, regions_map, rn)
            cells_out.append({"lat": c[0], "lon": c[1],
                              "prob": round(p_cal, 6),
                              "prob_ml": round(p_ml, 6) if p_ml is not None else None,
                              "mmed": (round(median_max_mag(lam_bg_m.get(c, 0.0) + lam_cl_s.get(c, 0.0),
                                                            mc, b, h, region_corner(rn)), 2) or None)})
            if h > 1.0:
                # timing diagnostics (display-only): share of this horizon's
                # expected counts falling in the FIRST 24h (`p24`) and the
                # per-day shares (`hazard_days`) the dashboard renders as a
                # daily hazard bar. Background is flat (uniform share 1/h);
                # the trigger mass decays per Omori, so swarm cells front-load.
                # The GR frac and any scalar weight cancel or enter both sides
                # identically — this ratio never alters the published prob.
                i1 = s_w * cl_integ.get(1.0, {}).get(c, 0.0)
                ih = s_w * cl_integ.get(h, {}).get(c, 0.0)
                bg = lam_bg_m.get(c, 0.0)
                tot = bg * h + ih
                if tot > 0:
                    p24 = round(min(1.0, max(0.0, (bg + i1) / tot)), 4)
                    prev, shares = 0.0, []
                    for d_ in range(1, int(h) + 1):
                        cur = s_w * cl_integ.get(float(d_), {}).get(c, 0.0)
                        # mass in (d_-1, d_]: background day + Omori increment
                        shares.append(round(min(1.0, max(0.0, (bg + cur - prev) / tot)), 3))
                        prev = cur
                else:
                    p24, shares = None, None
                cells_out[-1]["p24"] = p24
                cells_out[-1]["hazard_days"] = shares
            else:
                cells_out[-1]["p24"] = None
        out[h] = cells_out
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
    ap.add_argument("--mstar2", type=float, default=0.0, metavar="M",
                    help="second N-test threshold, e.g. 6.5 (0 = off)")
    ap.add_argument("--stack-keep", default="", metavar="NAMES",
                    help="comma list of stack features to keep, e.g. clim,fault"
                         " (default: all of clim,rec,cl,fault)")
    ap.add_argument("--x-features", default="", metavar="NAMES",
                    help="opt-in cross-domain stack features (Tier-A #3), e.g."
                         " bpt,strain — OFF by default; a candidate set only"
                         " publishes after the gate (held-out IG) passes")
    ap.add_argument("--b-anom-homog", action="store_true",
                    help="foreshock b-anomaly covariate fits its local b on"
                         " Mw-homogenized moment-tensor magnitudes only (the"
                         " mixed-scale window can fake a b-drop) — OFF by"
                         " default; publishes only after the gate passes")
    ap.add_argument("--mu-span", type=float, default=None, metavar="DAYS",
                    help="restrict the background rate-balance span to the last N days "
                         "(ablation probe for the N-test hotness: 1095 = 3-yr)")
    ap.add_argument("--shuffle-null", type=int, default=0, metavar="N",
                    help="spatially-shuffled null: permute epicenters N times, re-score"
                         " the IG — if the real IG survives above the shuffled"
                         " distribution, the spatial allocation is real")
    ap.add_argument("--fine-grid", action="store_true",
                    help="finer ensemble s-grid (0.05 steps to 0.45) — the s=0.25"
                         " optimum sat at the second coarse grid point")
    ap.add_argument("--nbreakdown", action="store_true",
                    help="per-stratum N-test z's by region — locates the residual"
                         " one-signed bias before any targeted fix")
    ap.add_argument("--s-fix", type=float, default=None, metavar="S",
                    help="fix the ETAS cluster weight, skipping the grid search "
                         "(e.g. 0 = background-only diagnostic for the over-prediction fork)")
    ap.add_argument("--out", default=None, metavar="DIR",
                    help="scratch output dir for calibration/skill artifacts — diagnostics "
                         "write here so live artifacts are never touched by construction")
    ap.add_argument("--bg-bandwidth", type=float, default=None, metavar="KM",
                    help="background KDE bandwidth (default 75; the bw-sweep found "
                         "IG rises monotonically to 150 — extend before adopting)")
    ap.add_argument("--b-span", type=float, default=None, metavar="DAYS",
                    help="fit b (and its own MAXC Mc) on the modern-network window "
                         "(post-2010, capped at N days) — bias-correction for the "
                         "backfill-era b-drift; pick the window from the completeness "
                         "audit, do not sweep it for IG")
    ap.add_argument("--step-days", type=float, default=30.0, metavar="DAYS",
                    help="walk-forward origin spacing (smaller = more origins, slower)")
    ap.add_argument("--bt-start-year", type=float, default=None, metavar="YEAR",
                    help="restrict walk-forward origins to years >= YEAR (event-day "
                         "coords) — a below-mc target must start after the sub-mc "
                         "backfill + MLE fit window (pre-backfill origins score "
                         "against incomplete observations)")
    ap.add_argument("--region-alpha", action="store_true",
                    help="enable the per-region ETAS alpha_r search (default off: the "
                         "#3 gate showed it reduces held-out IG; K_region always fits)")
    ap.add_argument("--band-factor", action="store_true",
                    help="enable the deconvolved below-mc GR level correction "
                         "(default off: it raises the raw N-test (z 11.3->9.05) but "
                         "reduces held-out IG — #4 gate)")
    args = ap.parse_args()

    global REGION_ALPHA, BAND_CORRECTION
    REGION_ALPHA = args.region_alpha
    BAND_CORRECTION = args.band_factor

    conn = sqlite3.connect(args.db)
    mc = args.mc or homogenized_mc(conn)
    if args.mstar is None:
        args.mstar = MW_POLICY        # target BELOW the rate stratum (5.5): the GR
                                      # ratio p_ge extrapolates the >=5.5 rate down;
                                      # sub-5.5 events enter via the spatial layer
    events = load_events(conn, min(mc, args.mstar))
    if len(events) < 50:
        print("fewer than 50 events >= the target stratum — backfill more first",
              file=sys.stderr)
        raise SystemExit(1)
    # global b on the RATE STRATUM (>= mc) only: complete since 1964 — the wider
    # target stratum exists only post-2010 and would mix eras
    mags_mc = [(ev[4], ev[5]) for ev in events if ev[4] >= mc]
    b = fit_b([m for m, _ in mags_mc], [t for _, t in mags_mc]) or 1.0
    if args.b_span:
        # guard 1 (b-fit threshold): the window carries its OWN MAXC — the b is
        # fit at >= mc_span (its completeness), else a modern b is fit on a
        # truncated catalog and the removed bias returns.
        # guard 2 (per-region): the regional b's are refit on the same window
        # inside backtest/serve (bspan_regions), not one global modern b.
        # guard 4 (no sweep): the window is the MODERN era (the completeness
        # audit: post-2010 = uncontaminated), capped at --b-span.
        # two-stratum: only the global b is adopted — the rate stratum mc (5.5)
        # is unchanged (rates refer to it) and the events stay at the target
        # stratum (the GR ratio extrapolates from mc).
        cutoff = max(events[-1][1] - args.b_span * 86400.0, MODERN_ERA_DAY)
        cutoff_ms = (cutoff + EPOCH_OFFSET_DAYS) * 86400000.0
        wt = [(to_mw(m, mt), mt) for m, mt in conn.execute(
            "SELECT mag, mag_type FROM events WHERE mag IS NOT NULL "
            "AND event_type = 'earthquake' AND epoch_ms >= ?", (cutoff_ms,))]
        mc_span = estimate_mc_maxc([x for x, _ in wt])
        b_span = fit_b([x for x, _ in wt if x >= mc_span],
                       [mt for x, mt in wt if x >= mc_span]) or b
        print(f"  b-span window: {len(wt)} events since {MODERN_ERA_YEAR:.0f}, "
              f"Mc={mc_span:.2f} (own MAXC), b={b_span:.3f} (was {b:.3f} @ Mc={mc:.2f})")
        b = b_span

    print("== model setup ==\n")
    print(f"  catalog: {len(events)} events >= Mc={mc:.2f}, b={b:.3f}")
    # depth covariate check (#6): b varies with depth — if the strata differ
    # materially a depth-split b belongs in cell_b_mc (the dominant tail
    # sensitivity: P(M>=mstar) moves exponentially with b)
    shallow = [ev for ev in events if ev[6] is None or ev[6] < DEEP_DEPTH_KM]
    deep = [ev for ev in events if ev[6] is not None and ev[6] >= DEEP_DEPTH_KM]
    if len(deep) >= 200:
        b_sh = fit_b([e[4] for e in shallow], [e[5] for e in shallow])
        b_dp = fit_b([e[4] for e in deep], [e[5] for e in deep])
        if b_sh and b_dp:
            print(f"  depth split: shallow(<{DEEP_DEPTH_KM:g}km) n={len(shallow)} b={b_sh:.3f} | "
                  f"deep n={len(deep)} b={b_dp:.3f}  (delta_b={b_sh - b_dp:+.3f})")
    b_region, mc_region = bspan_regions(events, events[-1][1], b, mc, args.b_span)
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
        bt_start_days = None
        if args.bt_start_year is not None:
            bt_start_days = (args.bt_start_year - 1970.0) * 365.25 - EPOCH_OFFSET_DAYS
        bt = backtest(events, mc, b, args.grid, args.mstar, args.horizon,
                      mu_span_days=args.mu_span, step_days=args.step_days,
                      stack_keep=(tuple(n.strip() for n in args.stack_keep.split(",")
                                        if n.strip() in STACK_FEAT_NAMES) or None),
                      mstar2=args.mstar2, b_span_days=args.b_span,
                      bw_km=args.bg_bandwidth or BG_BANDWIDTH_KM,
                      shuffle_n=args.shuffle_null, fine_grid=args.fine_grid,
                      nbreakdown=args.nbreakdown, s_fix=args.s_fix,
                      bt_start_days=bt_start_days,
                      x_features=tuple(n.strip() for n in args.x_features.split(",")
                                       if n.strip()),
                      b_anom_homog=args.b_anom_homog)
        print(f"\n== backtest ({bt['origins']} origins, {bt['n_target']} target events"
              + (f", mu-span {args.mu_span:g}d" if args.mu_span else "")
              + (f", step {args.step_days:g}d" if args.step_days != 30.0 else "")
              + ") ==\n")
        if bt["ig_per_quake"] is not None:
            print(f"  information gain / earthquake vs smoothed background : {bt['ig_per_quake']:+.4f} nats")
            if bt.get("ig_ci"):
                lo, hi = bt["ig_ci"]
                print(f"    95% CI (bootstrap over origins)                    : [{lo:+.4f}, {hi:+.4f}]")
            if bt.get("ig_t_stat") is not None:
                print(f"    paired T-test (CSEP-style) t={bt['ig_t_stat']:+.2f}  p={bt['ig_p_value']:.4g}")
            def _fmt_perm(p):
                return ("0/10,000 -> p<1e-4" if p == 0 else f"p={p:.4g}")

            if bt.get("ig_paired_p_final") is not None:
                ph, pf = bt["ig_paired_p_holdout"], bt["ig_paired_p_final"]
                print(f"    paired permutation (published wts) hold/final        : "
                      f"{_fmt_perm(ph)} / {_fmt_perm(pf)}")
            if bt.get("ig_paired_p_final_honest") is not None:
                phh, pfh = bt["ig_paired_p_holdout_honest"], bt["ig_paired_p_final_honest"]
                print(f"    paired permutation (HONEST wts)    hold/final        : "
                      f"{_fmt_perm(phh)} / {_fmt_perm(pfh)}")
                if bt.get("ig_paired_diff_honest") is not None:
                    print(f"    honest per-origin paired IG diff (mean, act. cells)  : "
                          f"{bt['ig_paired_diff_honest']:+.4f} nats/quake")
            if bt.get("ig_holdout") is not None:
                print(f"  information gain (SELECTION slice, middle third)     : {bt['ig_holdout']:+.4f} nats"
                      "  <- selection statistic, NOT the reported number")
            if bt.get("ig_final_test") is not None:
                print(f"  information gain (FINAL TEST, untouched third)       : {bt['ig_final_test']:+.4f} nats"
                      "  <- THE reported number")
            print("    (> 0 means the ETAS clustering term adds real skill)")
        if bt.get("etas_weight") is not None:
            print(f"  ETAS stacking weight s           : {bt['etas_weight']:.2f}"
                  f"  · recent-bg weight w : {bt.get('recent_weight', 0.0):.2f}"
                  f"  (grid-searched, published for live)")
        print(f"  Poisson logL  model / background : {bt['ll_model']:.1f} / {bt['ll_bg']:.1f}")
        print(f"  Brier (calibration)              : {bt['brier']}")
        if bt.get("brier_holdout_raw") is not None:
            print(f"  Brier  holdout raw / calibrated  : {bt['brier_holdout_raw']:.6f} / {bt['brier_holdout_cal']:.6f}"
                  f"  (holdout map; live map fit on all pairs)")
        if bt.get("n_z_mean") is not None:
            print(f"  N-test  mean z / |z|>2 fraction  : {bt['n_z_mean']:+.3f} / {bt['n_fail_frac'] * 100:.1f}%")
        if bt.get("band_factor") is not None:
            print(f"  band factor (deconvolved level)  : {bt['band_factor']:.3f}"
                  f"  mean {bt.get('band_factor_mean') or 0:.3f}"
                  f"  (observed/implied M>={bt.get('mstar', 0):g} — #4 below-mc correction)")
        dec = bt.get("decision")
        if dec:
            print("== decision layer (Tier 2, frozen ratios, final-test slice) ==\n")
            for r in dec["ratios"]:
                verdict = "beats both" if (r["beats_never"] and r["beats_always"]) else (
                    "beats never" if r["beats_never"] else (
                        "beats always" if r["beats_always"] else "BEATS NEITHER"))
                print(f"  c/L {r['c_over_l']:.2f}  p*={r['p_star']:.4f}"
                      f"  cost rule/never/always: {r['cost_rule']:.5f}/{r['cost_never']:.5f}/{r['cost_always']:.5f}"
                      f"  prep {r['prep_frac'] * 100:.1f}%"
                      f"  POD {r['pod'] if r['pod'] is not None else float('nan'):.2f}"
                      f"  -> {verdict}")
            p50 = dec.get("pod50") or {}
            if p50.get("pod") is not None:
                print(f"  ROC: POD {p50['pod']:.2f} at FAR {p50['far'] if p50['far'] is not None else float('nan'):.2f}"
                      "  (false-alarm ratio once half the events are captured)")
            print()
        if bt.get("n_z_holdout_mean") is not None:
            print(f"  N-test  holdout z / fail fraction: {bt['n_z_holdout_mean']:+.3f}"
                  f" / {bt['n_fail_holdout_frac'] * 100:.1f}%")
        if bt.get("n_var_ratio") is not None:
            print(f"  N-test  overdispersion ratio   : {bt['n_var_ratio']:.2f}"
                  f"  -> z/sqrt(phi) mean {bt['n_z_mean_od']:+.3f}"
                  f" / fail {bt['n_fail_frac_od'] * 100:.1f}%")
        if bt.get("n_decomp"):
            dc = bt["n_decomp"]
            for lbl in ("train", "global"):
                d_ = dc.get(lbl)
                if not d_:
                    continue
                bias2 = d_["mean_dev"] ** 2
                print(f"    phi decomp [{lbl:6s}] n={d_['n_origins']:3d}"
                      f"  mean_fc={d_['mean_fc']:7.1f}  mean_dev={d_['mean_dev']:+7.1f}"
                      f"  E[(n-f)^2]={d_['msq']:8.0f} = bias^2 {bias2:7.0f}"
                      f" ({100 * bias2 / d_['msq']:4.1f}%) + var {d_['var_dev']:7.0f}"
                      f"  -> dispersion-only phi {d_['phi_disp']:.1f}")
        if bt.get("n_var_ratio2") is not None:
            print(f"  N-test  overdispersion M{bt['mstar2']:g}+  : {bt['n_var_ratio2']:.2f}"
                  f"  -> z/sqrt(phi) mean {bt['n_z_mean_od2']:+.3f}"
                  f" / fail {bt['n_fail_frac_od2'] * 100:.1f}%")
        if bt.get("n_fc_mean") and bt.get("n_target"):
            n_orig = bt.get("origins") or 1
            line = (f"  N-test  over-prediction ratio  :"
                    f" {bt['n_fc_mean'] / (bt['n_target'] / n_orig):.2f}")
            if bt.get("n_target2") and bt.get("n_fc2_mean"):
                line += f"  | M{bt['mstar2']:g}+: {bt['n_fc2_mean'] / (bt['n_target2'] / n_orig):.2f}"
            print(line + "  (per-origin n_fc/n_obs — phi-independent, the mechanism fingerprint)")
        if bt.get("n_z_holdout_od") is not None:
            print(f"  N-test  holdout z (train-phi)  : {bt['n_z_holdout_od']:+.3f}"
                  f" / fail {bt['n_fail_holdout_od'] * 100:.1f}%")
        if bt.get("n_z2_mean") is not None:
            print(f"  N-test  M{bt['mstar2']:g}+ mean z / fail   : {bt['n_z2_mean']:+.3f}"
                  f" / {bt['n_fail2_frac'] * 100:.1f}%")
        if bt.get("m_test_mean") is not None:
            print(f"  M-test  mean resid / under-frac  : {bt['m_test_mean']:+.3f}"
                  f" / {bt['m_test_under_frac'] * 100:.1f}%")
        if bt.get("ig_shuffle_p") is not None:
            print(f"  spatial shuffle null            : p={bt['ig_shuffle_p']:.3f}"
                  f"  ({bt['shuffle_n']} permuted catalogs — the real IG's percentile)")
        if bt.get("n_breakdown"):
            print("  per-stratum N-test (the residual bias's location):")
            for rn, st in bt["n_breakdown"].items():
                zc = st.get("z_mean_corr")
                print(f"    {rn:18s} n={st['origins']:4d}  z={st['z_mean']:+.2f}"
                      + (f" (corr {zc:+.2f})" if zc is not None else "")
                      + f"  fail={st['fail_frac'] * 100:.1f}%")
        if bt.get("mu_final") is not None:
            print(f"  final background mu              : {bt['mu_final']:.4f}/day"
                  + ("  (AT FLOOR — span cannot balance)" if bt.get("mu_at_floor") else ""))
        print("\n  reliability (forecast bin -> observed frequency):\n")
        print(f"    {'bin':>12}  {'n':>7}  {'observed':>9}")
        for k, lb in enumerate(REL_BINS[:-1]):
            n, hits = bt["reliability"][lb]
            hi = REL_BINS[k + 1]
            obs = hits / n if n else float("nan")
            print(f"    {lb:.2f}-{hi:.2f}  {n:7d}  {obs:9.3f}")
        print()

        if args.out:
            # the whole run is wasted if the final write fails on a missing
            # dir (this bit us once — 4h of compute lost to a typo'd path)
            Path(args.out).mkdir(parents=True, exist_ok=True)
        if bt.get("calibration"):
            cal_out = Path(args.out) / CAL_FILE.name if args.out else CAL_FILE
            atomic_write_text(cal_out, json.dumps(
                {"fitted_at": now_iso(), "mstar": args.mstar, "horizon_days": args.horizon,
                 "n_pairs": bt["n_target"],
                 "etas_weight": bt.get("etas_weight", 1.0),
                 "recent_weight": bt.get("recent_weight", RECENT_BG_WEIGHT),
                 "mu_span_days": args.mu_span,
                 "stack_keep": list(bt.get("stack_keep") or []),
                 "stack_weights": bt.get("stack_weights"),
                 "b_anom_homog": bool(args.b_anom_homog),
                 "bg_bandwidth_km": bt.get("bg_bandwidth_km"),
                 "map": [[round(x, 6), round(y, 6)] for x, y, *_ in bt["calibration"]],
                 "regions": {r: [[round(x, 6), round(y, 6)] for x, y, *_ in m]
                             for r, m in (bt.get("regions") or {}).items()}},
                indent=2))
            n_regions = len(bt.get("regions") or {})
            print(f"  calibration map -> {cal_out.name} ({len(bt['calibration'])} anchors"
                  f" + {n_regions} regional, fit on all pairs)\n")
        # skill.json: the walk-forward numbers the dashboard shows so users can
        # judge how much to trust a forecast (regenerated with the calibration map).
        skill_out = Path(args.out) / SKILL_FILE.name if args.out else SKILL_FILE
        atomic_write_text(skill_out, json.dumps(_sanitize(
            {"fitted_at": now_iso(), "mstar": args.mstar, "horizon_days": args.horizon,
             "grid_deg": args.grid, "origins": bt["origins"], "n_target": bt["n_target"],
             "ig_per_quake": bt["ig_per_quake"], "ig_holdout": bt.get("ig_holdout"),
             "ig_final_test": bt.get("ig_final_test"),
             "n_z_final": bt.get("n_z_final"), "n_fail_final_frac": bt.get("n_fail_final_frac"),
             "ig_shuffle_p": bt.get("ig_shuffle_p"), "shuffle_n": bt.get("shuffle_n"),
             "n_breakdown": bt.get("n_breakdown"),
             "ig_t_stat": bt.get("ig_t_stat"), "ig_p_value": bt.get("ig_p_value"),
             "ig_ci": bt.get("ig_ci"),
             "etas_weight": bt.get("etas_weight"), "recent_weight": bt.get("recent_weight"),
             "mu_span_days": args.mu_span,
             "bg_bandwidth_km": bt.get("bg_bandwidth_km"),
             "stack_weights": bt.get("stack_weights"),
             "stack_keep": bt.get("stack_keep"),
             "brier_stack_holdout": bt.get("brier_stack_holdout"),
             "brier_poiss_holdout": bt.get("brier_poiss_holdout"),
             "s_test_mean": bt.get("s_test_mean"), "s_test_pos_frac": bt.get("s_test_pos_frac"),
             "m_test_mean": bt.get("m_test_mean"), "m_test_under_frac": bt.get("m_test_under_frac"),
             "n_z_mean": bt["n_z_mean"],
             "n_fail_frac": bt["n_fail_frac"], "brier_holdout_raw": bt.get("brier_holdout_raw"),
             "brier_holdout_cal": bt.get("brier_holdout_cal"),
             "n_z_holdout_mean": bt.get("n_z_holdout_mean"),
             "n_fail_holdout_frac": bt.get("n_fail_holdout_frac"),
             "n_var_ratio": bt.get("n_var_ratio"), "n_z_mean_od": bt.get("n_z_mean_od"),
             "n_fail_frac_od": bt.get("n_fail_frac_od"),
             "n_decomp": bt.get("n_decomp"),
             "n_var_ratio2": bt.get("n_var_ratio2"), "n_z_mean_od2": bt.get("n_z_mean_od2"),
             "n_fail_frac_od2": bt.get("n_fail_frac_od2"),
             "n_z_holdout_od": bt.get("n_z_holdout_od"),
             "n_fail_holdout_od": bt.get("n_fail_holdout_od"),
             "n_z2_mean": bt.get("n_z2_mean"), "n_fail2_frac": bt.get("n_fail2_frac"),
             "n_fc_mean": bt.get("n_fc_mean"), "n_fc2_mean": bt.get("n_fc2_mean"),
             "n_target2": bt.get("n_target2"), "b_span_days": args.b_span,
             "mu_final": bt.get("mu_final"), "mu_at_floor": bt.get("mu_at_floor"),
             "band_factor": bt.get("band_factor"), "band_factor_mean": bt.get("band_factor_mean"),
             "ig_paired_p_holdout": bt.get("ig_paired_p_holdout"),
             "ig_paired_p_final": bt.get("ig_paired_p_final"),
             "ig_paired_p_holdout_honest": bt.get("ig_paired_p_holdout_honest"),
             "ig_paired_p_final_honest": bt.get("ig_paired_p_final_honest"),
             "ig_paired_diff_honest": bt.get("ig_paired_diff_honest"),
             "decision": bt.get("decision")}), indent=2))
        print(f"  skill summary -> {skill_out.name}\n")

    if args.bw_sweep:
        print("  background bandwidth sweep (IG = the gap to the bw-MATCHED"
              " climatology null — if the gap shrinks as bw grows, the skill is"
              " base-rate convergence; a real correlation-length plateau lands"
              " at the tectonic scale, not the domain boundary):")
        for bw in (50.0, 75.0, 100.0, 150.0):
            bt_bw = backtest(events, mc, b, args.grid, args.mstar, args.horizon, bw_km=bw)
            ig_bw = bt_bw["ig_per_quake"]
            ig_h = bt_bw.get("ig_holdout")
            s_m = bt_bw.get("s_test_mean")
            print(f"    bw={bw:6.1f} km : IG {ig_bw if ig_bw is not None else float('nan'):+.4f}"
                  f" (holdout {ig_h if ig_h is not None else float('nan'):+.4f})"
                  f"  S {s_m if s_m is not None else float('nan'):+.3f}"
                  f"  N {bt_bw.get('n_z_mean') if bt_bw.get('n_z_mean') is not None else float('nan'):+.3f}"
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
            cal = json.loads(CAL_FILE.read_text())   # map + regions + ensemble weights
        except (json.JSONDecodeError, OSError):
            cal = None
    pr, by_hz = forecast_snapshot(events, mc, b, args.grid, args.mstar, horizons,
                                  params=pr, cal=cal)
    watch = aftershock_watch(events, mc, b, pr, b_region)
    nowc = nowcast(events, days=365.0, b_region=b_region, mc_global=mc, b_global=b, mstar=5.5)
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
        print(f"  M{a['mag']:.1f} · {a['days_ago']:5.1f}d ago · ({a['lat']:6.1f}, {a['lon']:7.1f}):"
              f"  {a['p_aft'] * 100:5.1f}%")
    print("\n== nowcast: earthquake deficit by region (last 365d, M>=5.5 -> M>=6.0) ==\n")
    if not nowc:
        print("  (no region with >=20 events)")
    for n in nowc[:8]:
        print(f"  {n['region']:16s} obs {n['n_obs']:4d}  expected M6+ {n['n_expected']:6.1f}"
              f"  got {n['n_one_up']:3d}  ratio {n['ratio'] if n['ratio'] is not None else float('nan'):.2f}")


if __name__ == "__main__":
    main()
