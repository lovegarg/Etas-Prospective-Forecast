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

## Verified results (global-extent catalog: Mw>=5.5, 1964-2026, bbox -90..90/-180..180)

```
catalog: 28858 events >= 5.5 (Mw-homogenized), 4112 1-deg cells (9% fill)
target: P(M>=5.8 within 7d), grid=1.0 deg (0.5-deg refined near boundaries)

ensemble: smoothed background (mu from rate balance, window-invariant)
          + ETAS trigger (s=0.25, grid-searched) + 4-feature ML stack
          + isotonic calibration (regional maps EB-pooled, n/(n+20))

backtest (752 origins, 30d step, three-way split):
  information gain (FINAL TEST, untouched third) : +0.0068 nats/quake
  spatial shuffle null (20 permuted catalogs)    : p=0.000  <- spatial skill is real
  N-test raw: z=-0.970, fail 14.2%
  N-test overdispersion-corrected (phi=2.20): z=-0.654, fail 0.7%
  M-test: mean resid -0.101, under-frac 3.2%
  over-prediction ratio: r5.8=1.59, r6.5=1.85 (b-drift signature present)

bandwidth sweep (the absolute-LL peak is the real optimum):
  bw=75km:  IG +0.0061 (final-test +0.0068)  LL -13847
  bw=150km: IG +0.0116 (final-test +0.0122, shuffle p=0.0)  LL -13812 <- PEAK
  bw=200km: IG +0.0085  LL -13844   (the IG rise past 150 is the
  bw=300km: IG +0.0116  LL -13877    NULL degrading, not model skill)

memory: 752-origin run ~1.5GB (sparsified frames); 1500-origin run fits
        with the 4GB swapfile on the 11GB box
```

## v6: M≥4.5 two-stratum (validated 2026-10-07, live)

The forecast target moved from M≥5.8 to **M≥4.5** — the motivating case was
an M5.1 Himalaya quake that sat below the old target. Two-stratum design,
because M≥4.5 is NOT a complete stratum globally (mb-conversion pile-up +
patchy 4.5–5.0 coverage in oceanic regions):

- **Rate inference pinned to the complete M≥5.5 stratum** (`BACKFILL_MC=5.5`
  unchanged): ETAS MLE (`fit_etas_mle`, replacing the grid-searched trigger —
  the v5 clustering term added zero skill, this one adds real skill),
  `fit_region_k`, `background_rate_full`, `cluster_rate`.
- **p_ge below-mc branch extrapolates** `10^(−b·dm)` (no corner taper);
  `expected_counts` mc_ref = the rate stratum (`mcg`), not regional MAXC.
- **b from the modern window only** (`--b-span 99999` = adopt the ≥2013 b):
  the old M≥5.5-only b was 0.8-ish; the modern M≥4.5-observing network gives
  b=0.983 (canonical).
- **Backtest origins ≥2013** (`--bt-start-year`) — M4.5-observing network era.
- Decluster floored at BACKFILL_MC (GK at M4.5 would blow the 15-min cycle).

Verified (167 origins, 23,754 target events, three-way split):
```
IG (final test)          : +0.1051 nats/quake  (v5: +0.0068 — ~15x)
IG full walk-forward     : +0.1186, CI [+0.0925, +0.1476], t=+7.34
shuffle null (20 perms)  : p=0.000
reliability              : monotone (0.02–0.05 → 0.026; 0.20–0.50 → 0.166)
N-test raw               : z=+11.3, fail 100%  <- see caveat below
N-test corrected (train-phi): z=+0.902, fail 3.0%  <- the acceptance ruler
M5.5+ stratum N-test     : z=−0.60, phi=2.80, ratio 1.21  <- rate balance ✓
```

**v6.1 — calibration top extension (validated 2026-10-08, live):** the
step-isotonic map clamped every live forecast above the top anchor
(x=0.194) to one value — all 10 radar cells tied at 11.264% and rank order
among alert-driving cells was lost. `fit_calibration` now EXTENDS the map
above the top anchor with a 2-param Platt curve fit to the top slice's own
outcomes (`_fit_platt_logit`, ≥ 50 pairs, A > 0; honest clamp fallback
otherwise). Gate re-passed (all 5 corrected-ruler gates + the new
`extension_engaged` gate: 15 anchors, map reaches x=0.929 → y=0.489).
Live top cells now resolve: 48.9 / 48.9 / 26.0 / 18.1 / 16.3 / 13.5%.

**v6.2 — #3/#4 gate (2026-10-08): REJECTED from publication; code kept
behind flags.** The per-region alpha (#3, full per-origin refit) + the
band-factor level correction (#4, deconvolved Scordilis scatter) were built
and gated: all 5 corrected-ruler gates passed and the raw N-test improved
(z 11.3 → 9.05, fail 100% → 89.8%; band factor 1.876 final, mean 1.42 — the
deconvolution works mechanically), **BUT held-out IG fell 34%** (0.0697 vs
0.1051 #2-state). The gate's IG pick published the #2-state artifacts; the
code ships with both OFF (defaults = the validated state;
`--region-alpha`/`--band-factor` enable explicitly). Honest finding: the
band factor's level correction does NOT translate to skill (it inflates
probabilities in the wrong places), and the per-region alpha overfits the
recent window. Revisit only with more validation data.

**Caveat (quantified 2026-10-07 — the level error is an apples-to-oranges
comparison, not a data-quality bug):** the model forecasts ~0.40× the
observed M≥4.5 count, fully decomposed:

1. **Base mismatch (2.33×):** the model's rate inference runs on the
   **declustered mainshock** series (≥5.5, 245/yr — the ETAS renewal
   framework excludes aftershocks by design), but the N-test's observed
   counts include **all events** ≥4.5 (7,575/yr modern).
2. **b choice (1.31×):** p_ge extrapolates 5.5→4.5 with the declustered
   b=0.983; the all-events band rate implies b≈1.13 (Aki on the all-types
   ≥5.5 stratum, n=9577).
   2.33 × 1.31 = 3.05 ≈ the 3.1× gap. Not fixed: switching the base to
   all-events would double-count the aftershocks the framework excludes,
   and the corrected ruler already passes.

**Conversion pile-up (quantified 2026-10-07; mmed caveat resolved):** the
4.5–5.5 band carries ~52k conv-mb events (~3,100/yr); the Scordilis window
(mb 4.5–5.0 → Mw 4.855–5.28) is **89% conv-mb**; regional share 60–94%
(cascadia 16%, the rest 60–94%). But the pile-up distorts the band's FMD
**shape**, not its **count**: only ~75 events enter the band via conversion
from below 4.5 (mb < 4.4 barely exists in the catalog) — the conv-mb events
are real quakes with Mw-equivalent ≥ 4.5. The earlier "inflated band"
hypothesis is refuted: the observed 7,575/yr is not artifact-inflated, and
it balances the all-events ≥5.5 rate (571/yr) at b≈1.13 — **1.02×**. That
b is itself conv-mb-contaminated (mb 5.28–6.2 crossing up inflates the low
end of the ≥5.5 stratum); the model's b=0.983 is the right choice — fit on
the clean moment-only ≥5.5 stratum (CMT-grade completeness). The moment-only
band is severely incomplete below 5.0 (1,334/yr = 0.31× of the moment-world
implied rate; its FMD *rises* 4.7→5.2) — never filter the target stratum to
moment-types. mmed is clean: it is the median of the cell's max-magnitude
distribution via GR extrapolation from the ≥5.5 rate (`median_max_mag`), not
a band-FMD statistic; values below mc report "below the target with high
confidence" (dashboard mmed 3.55–4.41).

**Regional N-test breakdown** (167 origins/region, phi from training origins):
the raw z is elevated in exactly the swarm-heavy regions (indonesia-phil
+2.63, mexico-centam +1.61, south-america +1.48, himalaya +1.42,
tonga-kermadec-e +1.23) — the same overdispersion artifact as the global raw
number, not regional bias. Corrected, **every region is inside |z| <= 0.21**
(gate ±1): indonesia-phil +0.20, mexico +0.12, south-america +0.11, himalaya
+0.11; the quiet regions (med-turkey, caribbean, cascadia) sit at z_corr
~−0.02 with 2% fail. The raw regional fail rates (46% indonesia-phil) are
meaningless for the same reason the global raw 100% is.

## What it would take to call this life-saving (the three tiers)

Honest framing (external review, 2026-10-08): this project is credible as a
**probabilistic aftershock / seismicity-preparedness tool** and should be
marketed as exactly that. "Life-saving" is earned only after tier 2 exists.
Today: strong tier-1 scaffolding, nothing in tier 2, partial tier 3.

### Tier 1 — scientific validity: can it forecast?

**Exists:**
- N-test (counts, corrected ruler), **S-test** (spatial allocation:
  multinomial LL of the observed counts under the model's normalized spatial
  rates vs the background's — `s_test_mean`/`s_test_pos_frac`), **M-test**
  (E[Mmax] vs observed max), L-test-ish (Poisson logL model vs background),
  spatial shuffle-null, **IG vs the smoothed-seismicity baseline** (the
  background IS smoothed seismicity — the IG measures the gain over it),
  Mc per region (MAXC per region, refit per origin/serve), prospective
  archive (`archive_snapshot`: timestamped snapshots + frozen params into
  `forecast_history`, INSERT-only — the hindsight defense).

**Named tensions (stated, not hidden — a reviewer will find these):**
- **The corrected ruler is a measurement correction, not the model's native
  output.** The raw N-test fails 100%; the model passes only after the
  train-phi + overdispersion correction. That correction is (a) non-circular
  (phi from training origins, applied to untouched slices), (b)
  mechanism-explained (ETAS overdispersion, phi=2.2 — REVISITED 2026-11-27,
  see v6.4a below: at the M>=4.5 target this phi is bias-dominated and the
  corrected statistic is RETRACTED as a consistency claim; phi=2.2 is the
  M5.8-era value where the model was level-fair), and (c) prospectively
  checkable via the archive — but it must also be validated PROSPECTIVELY:
  the archived forecasts' outcomes, scored exactly as published, are the
  real bar. "Raw model fails, so we built a ruler that makes it pass" is the
  accusation to answer every time the corrected number is quoted; the raw
  and corrected are always shown together, never the corrected alone.
- **Decompose ≠ excuse.** The 2.33x (mains-vs-all) + 1.31x (b-choice)
  decomposition explains where the raw gap comes from; both are still live
  errors. The #4 band factor now corrects the b-choice part MECHANICALLY
  (the deconvolved band rate implies b_eff = b + log10(factor), fitted per
  train window) — but it is a level calibration fitted to the observed band:
  it must be validated prospectively like every other correction, and the
  gate publishes the ablated model whenever the correction does not improve
  held-out skill.
- **Mc per region/era is a completeness problem, not a design choice.** The
  5.5 floor exists because sub-5.5 coverage is patchy; regional MAXC drifts
  with the live polls. Inferring rates below local Mc would be fabrication —
  the two-stratum design is the mitigation, not a virtue.
- **Scope of applicability / equity honesty.** The model only works where the
  catalog can verify it — which excludes many high-risk, low-instrumentation
  regions where lives are most at stake. The long-term bar: **refuse to
  forecast below local Mc rather than extrapolate, and say so**; the UI must
  not imply coverage it doesn't have. LIVE MITIGATION (2026-10-09): the
  snapshot carries `coverage` — per-region resolved-prediction counts from
  `forecast_history` (closed windows only, each an independent sample);
  regions below the floor (20, the same k=20 as the bin floor) have their
  cells **dimmed + marked "unverified" on the dashboard, never hidden**; the
  counts grow as the archive accrues, so the flag doubles as a progress
  display for the prospective record.

**Missing (tier-1 gaps):**
- CSEP-style paired T/W-tests vs explicit named baselines (the IG vs
  climatology covers "beat smoothed seismicity"; the paired-permutation
  upgrade is on the roadmap).
- Formal CSEP-consistent L/CL-test reporting (the Poisson logL exists; the
  presentation does not).

**v6.3 — timing diagnostics (2026-10-10, display-only; NOT a recalibration):**
the snapshot's top cells now carry `p24` — the share of the horizon's
probability mass expected in the FIRST 24h, computed from the exact forward
Omori integral of the same fitted trigger rate (`cluster_rate` with
`integral_horizons`; `omori_forward_mass` is the one source of truth, also
refactored into `aftershock_watch`). The dashboard shows a live
**window countdown** ("7-day window closes in 6d 23h — then this snapshot
joins the verified record") and a per-cell chip ("~62% in next 24h" when the
cell front-loads ≥1.5× the even split 1/hd; "roughly even" otherwise), each
tooltipped as a timing tendency, never a strike time — occurrence time is
not deterministic. No published probability changes: `p24` is a ratio of
expected counts under the model's own decay, the GR frac and scalar weights
cancel or enter both sides identically, so the calibration gate does not
apply; the discipline that DOES apply is the phrasing discipline (no
countdown-to-strike anywhere).

**v6.4 — paired permutation test (2026-11-27, VALIDATED and live in the
artifact):** the paired-permutation significance test flagged as the tier-1
gap (see the missing list above) is implemented in `backtest()`
(`paired_perm_test`, forecast.py) and exported to `skill.json`. For each
walk-forward origin the per-quake paired IG difference
d_i = (ll_model − ll_bg) / n_obs is computed; the null (no systematic model
advantage over climatology) is built by random sign-flips across origins
(10,000 permutations, seed 12345); the p-value is the fraction of permuted
means ≥ the observed mean. Unlike the train-φ N-test, the permutation never
touches φ — it is an independent line of evidence against the "built a ruler
to pass" objection — and unlike the spatial shuffle (which permutes event
LOCATIONS within an origin), it permutes WHICH forecast wins each origin.

Validated run (single run, one artifact — skill.json `fitted_at`
```
config: --bt-start-year 2013 --b-span 99999 --mstar 4.5 --horizon 7 --shuffle-null 20
origins: 169 · target events: 24,146
ig_final_test           : +0.1040 nats/quake  (CI [+0.0912, +0.1481], t=+7.45)
ig_paired_p_holdout     : 0/10,000 permutations exceeded  ->  p < 1e-4
ig_paired_p_final       : 0/10,000 permutations exceeded  ->  p < 1e-4
ig_shuffle_p            : 0.000 (20 permuted catalogs)
n_z_final (train-phi)   : +0.866, fail 0%   (raw z=+11.43, fail 100% — unchanged)
n_z_mean_od             : +0.902, fail 3.0%
```
Honest reading: p = 0.0 means ZERO of 10,000 sign-flip permutations produced
a mean ≥ the observed paired difference — report as **p < 10⁻⁴** (bounded by
the permutation count), never as "p = 0". All three lines of evidence
(permutation superiority, spatial allocation, overdispersion-corrected count
consistency) agree, and all numbers in the block above come from the SAME
run/artifact (skill.json + calibration.json regenerated together). The
IG/N-test values shifted only in the third decimal vs the 2026-10-08 run
(0.1051 → 0.1040; the catalog grew), confirming the validated state is
stable. `--shuffle-null 0` safety: `paired_perm_test` imports `random`
locally so the paired test cannot NameError when the shuffle block is
skipped.

**v6.4a — φ decomposition: the "corrected N-test passes" claim is
RETRACTED (2026-11-27, found during paper drafting).** Cross-checking the
artifact against this file's prose exposed a ~60-70x inconsistency: this
file says phi=2.2 (lines 39/175/566) while the 2026-11-27 artifact
implies phi_train=168.6 and phi_global=160.5. Both are real — they measure
different eras — and the resolution invalidates the consistency claim:

- **The msq statistic conflates bias² with variance.** `phi =
  E[(n-f)²]/E[f]` decomposes as `Var(n-f) + mean_dev²`. From the logged
  artifact alone (overdetermined; reproduces three fields to 4 decimals):
  mean n = 142.9/origin, mean fc = 56.7 (the documented 0.40x level gap)
  → mean_dev = 86.1; E[(n-f)²] = 9110 = **bias² 7418 (81.4%)** + var 1692
  (18.6%). Raw z = 86.1/√56.7 = 11.434 — the raw N-test failure at M≥4.5
  is the LEVEL GAP, one-signed, not dispersion (which would inflate |z|
  symmetrically).
- **phi=2.2 is the M≥5.8-era value** (lines 39, 566), where mean z ≈ −0.97
  ≈ 0 (level-fair model) so the same statistic measured genuine dispersion.
  The v6 prose carried it forward as the mechanism explanation
  (line 175) — stale, now flagged inline.
- **The corrected statistic is a bias/RMS ratio.** z_corr =
  mean_dev/√E[(n-f)²] = 86.1/95.4 = 0.9024 (logged: 0.9023). For any
  forecast with a STABLE level bias this is pinned just below 1
  regardless of calibration quality — near-zero power against the actual
  failure mode. "z=+0.87, fail 0%" is structural, not evidential.
  RETRACTED as a consistency claim; the statistic remains meaningful only
  for level-fair models (the M5.8 case).
- **What survives:** dispersion-only phi = Var/mean_fc ≈ 30 (≈12x the
  Poisson floor at the observed rate) — genuine clustering overdispersion,
  reported as a measured quantity. The SKILL claims (paired permutation
  p<1e-4, shuffle p=0.000, t=+7.45) are untouched: model and background
  share the level bias, which cancels in the paired diffs, and the
  shuffle holds expected counts fixed.
- **Instrumentation:** `backtest()` now logs `n_decomp` (train + global:
  n, mean_fc, mean_dev, msq, var_dev, phi_msq, phi_disp) into skill.json
  and prints the split, so the artifact carries the evidence directly.
  Direct-print run launched 2026-11-27 (validated config); paper
  (paper/methods_validation.tex) rewritten to the honest framing same day.
- **v6.5 — honest-weight permutation recomputation (2026-11-28, CAVEAT #1 CLOSED):** the selection-safe honest-weight paired permutation,
  recomputed at `s_honest/w_honest` (fit on the training third only) over
  the selection + final slices using the `ig_proxy` formulation (active
  cells, same normalization as the honest IG headline), also yields
  $0/10{,}000$ permutations exceeding the observed mean on both the
  holdout and final-test slices ($p < 10^{-4}$ on both slices). The
  honest per-origin paired IG difference (active-cell normalization) is
  $+0.2072$ nats/quake. The honest-weight permutation is now exported
  to skill.json (`ig_paired_p_holdout_honest`, `ig_paired_p_final_honest`,
  `ig_paired_diff_honest`) and printed alongside the published-weight
  results. The caveat flagged in the paper (caveat #1 in
  methods_validation.tex) is closed: the honest-weight permutation
  corroborates the *significance* of the published-weight result ($p < 10^{-4}$
  on both slices under both weight choices); the magnitude differs
  ($+0.2072$ vs $+0.1040$) because of the normalization change
  (active-cell vs all-cell), not weight provenance.

## Tier A (2026-10-10): speed + early-onset visibility

1. **M5+ fast path (#1).** `ingest/fastpath.py` + a 1-min systemd timer: the
   USGS 4.5-day summary feed is checked for NEW M≥5 events; on detection it
   runs `run_all.py --snapshot-only` (seismic poll → decluster → snapshot,
   ~2-3 min) instead of waiting for the 15-min cycle. Reaction to a new big
   event: ~25 min → ~2-4 min (USGS's own feed latency excluded). Shared run
   lock (flock: main cycle blocking, fast path non-blocking) + a 10-min
   cooldown keep swarm storms from stampeding the box. Detection is NOT
   prediction — the snapshot merely folds the event into the ETAS rate
   immediately.
2. **Swarm-initiation watch (#2).** `swarm_watch()` in run_all, surfaced as
   `snapshot["swarm_watch"]` + a dashboard card: per 1-deg cell, the M2.5+
   count in the last 6h vs the cell's own 5-yr Jeffreys-smoothed Poisson
   baseline; flags z ≥ 3 AND n ≥ 4. DISPLAY-ONLY — it never touches forecast
   probabilities (governance). It watches the small-event stratum where
   sequences begin; foreshock productivity is modest, so most flags stay
   quiet. Attention, not prediction.
3. **Cross-domain stack features (#3) — built, gated, REJECTED (2026-10-11).**
   Two opt-in stack features behind `--x-features bpt,strain`: `bpt`
   (normalized days since the cell's last M≥mcg mainshock — BPT-shaped
   renewal signal the Poisson background lacks; None → max) and `strain`
   (bounded log10 GSRM second invariant — static tectonic loading). The live
   path activates them ONLY from the published artifact
   (`cal["x_features"]`), so the validated state is bit-identical with the
   flag off (test-pinned). GATE RESULT (validated config:
   `--bt-start-year 2013 --b-span 99999 --mstar2 5.5 --shuffle-null 20`,
   167 origins): base `ig_final_test` = +0.10517 — reproducing the published
   0.10512 (DB grew by 189 events since Oct 8; the artifact stays current) —
   and the x run **bit-identical**: +0.10517379279921128. The sweep's extra
   bpt/strain weights (-1.79, +0.72) reshuffle the other stack weights but
   contribute exactly nothing on the untouched final third. VERDICT: REJECT
   — `x_features` stays out of the published `calibration.json`; flags OFF
   in production. Same lesson as the #3/#4 region gate: physically plausible
   ≠ measurably skillful at this data volume. Code stays opt-in for
   re-gating as the catalog grows.
   Gate-ops lesson (2026-10-11): a gate script must reproduce the validated
   config verbatim — the first attempt silently dropped `--bt-start-year
   2013`, origins spanned 1964→now (752, incomplete pre-2013 M4.5 catalog),
   and base IG read exactly 0.0. The base run matching the published
   artifact is the correctness check that catches this. Also: `--out` dirs
   are now mkdir'd before the final artifact write (a typo'd path used to
   waste the whole run at the last step).

### Phase 2 — b-anomaly homogenization: built, gated, REJECTED (2026-10-11)

The foreshock covariate's per-cell local b fit ran on RAW mixed magnitudes
(the one place the MOMENT_TYPES discipline didn't reach — a saturating-mb
window can distort the local-vs-regional b comparison in either direction).
The homogenized variant (`--b-anom-homog`: Mw moment-type magnitudes only;
cells lacking enough moment events get no boost; live activation only via
`cal["b_anom_homog"]`) went through the gate on the validated config (167
origins; base again reproduced the artifact at +0.10518):

- base `ig_final_test` = +0.10518, x = +0.10516, delta = **−0.00003**
- N-test identical (`n_fail_frac_od` 0.0299 both)
- VERDICT: **REJECT** — the raw mixed-scale fit stays the validated state;
  the flag remains OFF and unpublished. The mixed-scale concern is real in
  principle but immaterial in measured effect: within-cell 90-day windows
  rarely mix scales enough to move the boost. DATA_QUALITY.md's mixed-
  magnitude artifact is fully retired: every fit that feeds the published
  model is now verified to run on one scale discipline, and the one
  exception was tested and measured as noise.

## Tier B (2026-10-10): SPOF reduction + the public record

1. **EMSC failover feed (#6).** When the USGS poll fails OR serves nothing,
   the cycle falls back to EMSC's FDSN endpoint (`seismic.poll_emsc`,
   `format=json` adapted to the USGS schema: magtype/flynn_region/evtype
   mapping, 'ke'-only, negative depths flipped, ISO-time parsing tolerant of
   `.0Z` fractional seconds). EMSC is a FAILOVER, not a parallel primary —
   parallel feeds would double-count quakes both networks report and corrupt
   the rate inference; the near-dup check (±0.5°, ±60s) plus `EMSC:`-prefixed
   ids keep the feeds from colliding even across a USGS recovery. Per-feed
   health (ok/source/age-min) is persisted to `ingest_state`, surfaced as
   `snapshot["feed_health"]`, and displayed in the dashboard header.
2. **Public prospective record (#4).** `/v1/quakes` now carries `record`:
   every archived top-cell prediction whose window has CLOSED, scored exactly
   as published — one snapshot per cell per UTC-hour (the 15-min cadence
   re-publishes each window ~672x; hourly subsampling keeps samples
   ~independent), SEGMENTED BY TARGET ERA (the archive spans M≥6.0/5.6/5.1
   and the current M≥4.5 eras — a Brier over the mix would be
   apples-to-oranges). Headline: n, hits, hit rate, Brier, reliability bins,
   span. The current M≥4.5 era's first windows resolve 2026-10-14 — the
   record shows the accrual honestly ("first_resolves") instead of silently
   presenting an older era. Dashboard: a record strip atop the skill panel.
3. **Not code:** CSEP submission + peer-reviewed methods paper (#5) are the
   remaining Tier-B items — process work, not implementation.

### Tier 2 — decision utility: can anyone act on it? (NOTHING EXISTS)

- **No threshold→action layer.** A probability number must change a decision
  to save a life; "1.2% chance of M≥5 in 7 days" with no recommended action
  saves no one regardless of calibration. Needed: probability → recommended
  action, with the false-alarm vs missed-event tradeoff quantified (ROC
  curve, cost-loss model, FAR at a useful POD). Operational aftershock
  systems (USGS) live or die on this.
- **Category discipline (ruthless):** the thing that saves seconds-to-minutes
  is EEW (ShakeAlert/JMA) — detection of a rupture already underway. A 7-day
  probabilistic forecast is **preparedness, not warning**. The dashboard's
  EEW overlay already carries this discipline (comparison-only, defers to
  official systems); every "life-saving" claim must carry it too.
- Conflating preparedness with warning is the single biggest way this
  project could mislead.

### Tier 3 — operational & communication integrity (partial)

**Exists:**
- EEW/tsunami overlays defer visibly to ShakeAlert/JMA/PTWC/NOAA
  ("comparison only — we do not connect to these systems"; "the quake IS the
  warning ... official arrival/inundation forecasts come from
  PTWC/JMA/NOAA").
- HTML-escaping of all API-derived strings; staleness surfaced
  ("calibrated": false flag); ingest failures tracked, exit non-zero; a mini
  live scoreboard (hit rate over the last N of resolved predictions).

**Missing:**
- **Risk communication is itself safety-critical.** Probabilities that read
  like predictions can cause panic, complacency, or economic harm
  (L'Aquila precedent: scientists convicted over mis-communicated
  reassurance). Phrasing is part of the safety system, not decoration.
  architecture: no uptime target, no failover; feed-death behavior is
  log-and-exit. "Life-saving" implies an SLA.
- **Continuous public verification** — a live scoreboard showing the
  forecast AND the outcome every window (the mini scoreboard is a start,
  not the bar).
- **Authority & deferral** — every published surface must visibly defer to
  USGS/PTWC/local civil protection, or it fragments trust in the real
  warners.
- **Governance & change control.** Frozen, versioned model releases with NO
  silent recalibration — the v6.1 top-extension is exactly the risk (a quiet
  change invalidates the prospective record). Formalize: model card,
  immutable version tags, a documented recalibration policy, an incident
  runbook. The SLA/SPOF items above are the infrastructure half; this is the
  missing governance half.
- **Coverage honesty in the UI** — no surface may imply uniform reliability;
  regions below the verification bar must be visibly marked (or refused).

## The three true blockers (nothing else matters until these exist)

1. **Build Tier 2 — the decision layer. This is the whole ballgame.** Not
   more model tuning. Convert probability → action and prove the conversion
   has value:
   - **Declare protective actions matched to the forecast's real power.** Be
     honest about what a 7-day, low-absolute-probability forecast can
     justify: preparedness-grade actions only (secure contents, verify evac
     routes, check supplies; for agencies: pre-position responders, inspect
     critical infrastructure/lifelines). **Never evacuation** — the
     probabilities don't support it, and implying they do is the dangerous
     failure mode. Model the ladder on an existing advisory-level system
     (USGS/GNS Operational Earthquake Forecasting, INGV post-L'Aquila);
     don't invent one.
   - **Quantify the decision, not just the forecast.** Cost-loss model →
     expected-cost reduction vs the two dumb baselines ("always do baseline
     prep" and "never"). ROC / FAR-at-a-useful-POD. If the forecast doesn't
     beat "always prepare," it has zero decision value no matter how
     well-calibrated. This is the number a government asks for first.
   - **Freeze the thresholds in advance.** A probability→action threshold
     chosen after seeing outcomes is worthless.
2. **Accrue a prospective track record — there is no code shortcut, only
   calendar time.** The `forecast_history` archive is the mechanism; it has
   to run for months/years and be scored publicly, exactly as published. No
   agency adopts a forecast without a prospective skill record. Start the
   clock and publish the running scoreboard AS the record (not the
   retrospective backtests). Longest-lead item — treat elapsed time as the
   critical path.
3. **Independent validation + an accreditation path** — this is what "govt
   release" actually means. Governments don't adopt de novo models; they
   adopt through recognized channels:
   - CSEP submission (closes the named T/W-test gap with genuinely external,
     prospective testing).
   - Peer-reviewed methods paper — the currency of scientific trust; it also
     forces the corrected-ruler justification into the open.
   - Alignment with an operational authority — USGS OEF, GNS Science (NZ),
     INGV, JMA. The realistic model is decision support to an official
     agency, never direct-to-public warning.

## Legal & authority posture (decide and document now — it changes the product)

You cannot be an issuing warning authority — that is a government function,
and issuing anything that competes with official warnings fragments public
trust (and carries L'Aquila-grade liability). The only viable "govt
life-saving" shape: **this project is a validated decision-support input;
the agency issues.** Document this posture on every published surface.

## Governance & change control

**Recalibration policy (no silent tweaks):** every recalibration →
1. passes the gate (the corrected-ruler ruler + rank resolution + the
   IG pick — a change that does not improve held-out skill is not
   published),
2. gets a version tag (v6, v6.1, v6.2, … — recorded in this file),
3. is RECORDED (the artifacts + the gate log retained; `forecast_history`
   keeps every published snapshot so the prospective record shows exactly
   what was live when),
4. then deployed.
The frozen decision layer (`models/action_thresholds.json`,
`frozen_before_scoring: true`) is never tuned after outcomes exist; its
thresholds are committed before any scoring window.

**Decision layer (Tier 2, v1 frozen 2026-10-09):** the ladder has exactly
ONE rung the forecast's real power justifies:
`Normal │ baseline rate │ "Know your plan. Secure heavy items."` —
probabilities convey how much attention to pay, not escalation. This system
makes no official warnings and takes none. The decision is QUANTIFIED, not
just declared: `decision_eval` (per-cell Bernoulli cost-loss at frozen c/L
ratios, vs the "always prepare" and "never" baselines; ROC FAR-at-POD-0.5)
runs in every backtest on the untouched final-test slice — if the threshold
rule doesn't beat "always prepare", that is reported, not hidden.

**Incident runbook:**
- **Feed death**: ingest steps log OK/FAIL per step; failures exit non-zero
  quakes-ingest.service`; check the USGS feed status; the DB keeps the last
  good state (stale data is surfaced, never silently mixed).
- **Staleness**: the snapshot carries `computed_at`; the API surfaces it
  (`calibrated: false` when the map is missing); a stale snapshot is
  preferable to a fabricated one — never backfill forecasts for lapsed
  windows from current params.
- **Rollback**: the gate keeps rejected artifacts in `/tmp/bt*_` for review;
  the previous release's `models/*.json` are in git — rollback = restore the
  previous version tag + restart `quakes-api.service`.
- **Model mismatch guard**: `apply_logit_stack` truncates loudly (never
  crashes the snapshot) when the artifact and code disagree.
- **Bad MLE fit (live path)**: every cycle's fresh ETAS fit passes a
  plausibility gate (`forecast.params_gate`: shape-param envelopes
  `PARAM_BOUNDS` + K within 100x of the previous cycle's archived fit). A
  gate failure — e.g. the simplex stuck in a bad local optimum right after a
  huge mainshock floods the 3-yr fit window — falls back to the previous
  cycle's archived shape params from `forecast_history` (mu is recomputed
  from the current catalog either way) and the snapshot is flagged
  (`fit_gate: {mode: fallback, reason}`, also in `/health` via
  `ingest_state('fit_gate_last')`). Gate envelopes validated on simulated
  ETAS catalogs: legitimate fits (α≈1.1, p≈1.6) pass untouched.

## Record review cadence (pre-registered 2026-10-11, first review 2026-10-14)

The public record (`/v1/quakes` → `record`) starts resolving for the M≥4.5
era on 2026-10-14 — the first archived top-cell windows close. This cadence
is committed BEFORE any of those resolutions exist, so no rule below was
chosen with knowledge of the outcomes. Pre-registering is the point:
post-hoc review rules are how self-deception happens.

**Cadence:** weekly, every Tuesday (first: 2026-10-14), ~15 minutes. Pull
`record` + `forecast_history` and check the four triggers. Every check is a
READ — nothing in the model or the published artifacts changes without the
full recalibration policy above (gate → version tag → record → deploy).

**Pre-registered triggers (and only these trigger action):**

1. **Reliability breakdown** — any reliability bin with n ≥ 30 whose
   observed hit rate exceeds 2× its mean predicted probability (or falls
   below ½ of it) for TWO consecutive weekly reviews → run a recalibration
   gate; publish only if held-out IG improves. One week alone = watch, not
   act (n is small; noise dominates single weeks).
2. **Brier drift** — the record's 28-day rolling Brier degrades > 20%
   relative to the backtest's final-test Brier for two consecutive weeks →
   investigate data first (feed mix, magtype drift — see the EMSC offset
   report), then consider a recalibration gate.
3. **Hit-rate sanity** — overall hit rate stays within the backtest's
   implied range (top cells at M≥4.5: ~6-8% of resolved windows hit).
   Outside 2× that band for two weeks → investigate before believing it.
4. **Coverage honesty** — resolved-sample counts keep accruing in every
   region the dashboard's coverage flag marks verifiable. A region whose
   count freezes while its windows resolve → feed/investigate.

**Never:** judge the model on any single week; add/remove triggers after
seeing outcomes; act on the record's early weeks as if n were large
(≈1200 resolved samples is ~25 hit/no-hit events — months before tight
confidence). The record accrues calendar time; its value is that it cannot
be re-run, not that it converges fast.

**What each review produces:** a dated one-line entry in this section
(metrics + trigger status + action or "no trigger"), so drift across weeks
is visible in one place. Entries below, newest last:

- 2026-10-14 (planned): first review — expect n_resolved ≈ 1.2k M4.5-era
  samples accruing from Oct 14 onward; all four triggers expected to read
  "insufficient n" in early weeks.


## What works, what doesn't

**Works (verified):**
- **Calibration is real and monotonic** — forecast bins track observed
  frequencies (0–2% → 0.5% observed; 2–5% → 3.1%). This is the harness
  every future model must pass; it exists now.
- **Walk-forward protocol works** — strictly time-based origins, no
  leakage across the horizon.
- Background rates are sane (Tohoku region tops at ~1.9%/30d for M≥6).

**Doesn't work (honest finding):**
- **The mu-span ablation is structurally null** — every span (3/5/10/15/20-yr)
  produced bit-identical metrics (IG, z, weights, AND mu = 0.8898/day exactly,
  mu_at_floor false). The mechanism (background_rate_full's rate balance): mu
  = (observed − triggered)/span = the non-triggered event density, which is
  window-invariant for a stationary catalog — and the era audit confirms the
  M≥5.5 rate IS stationary. The premise (span → mu) was wrong from the start;
  the backfill stratum is not the hotness source. Do not re-run this probe.
- **The N-test fail rate was a measurement artifact** — Poisson z-scores
  assume Var(n) = E[n]; ETAS clustering makes counts overdispersed (phi=2.20
  at M5.8), which inflates |z| ~1.48x. The raw 14.2% fail rate collapses to
  0.7% under the overdispersion-corrected ruler. Per-threshold phi is now
  estimated (phi at M6.5 computed separately — overdispersion is
  magnitude-dependent); the holdout's phi comes from the training origins.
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
python3 models/forecast.py                          # M>=5.5, 7d, full backtest
python3 models/forecast.py --mstar 5.8 --horizon 7  # short horizon
python3 models/forecast.py --grid 1.0 --no-backtest # fixed params, fit + forecast only
python3 models/forecast.py --bootstrap 50           # bootstrapped param uncertainty
```

## Caveats
- The old **2024→2026 catalog gap is closed**: the DB now holds 336/498/441
  events for 2024/25/26 — comparable to other years — so walk-forward origins
  spanning it no longer need to route around it.
- Sub-5.5 coverage is still **patchy** (33-103/yr from rolling live polls,
  zero in 2024-25), so rate inference is floored at the backfill stratum:
  `homogenized_mc` clamps Mc at BACKFILL_MC=5.5 even when MAXC (pulled by
  live M2.5+ polls) suggests lower — a stationary b/rate over an era with a
  hole in it would bias everything.
- Rare-event Brier is dominated by the many-zero cells — reliability
  bins with n<20 are noise; do not read them.
- Cell-level forecasts assume within-cell homogeneity — 2° cells mix
  onshore/offshore sources; finer grids need denser catalogs.

## mu-span ablation: acceptance rule (committed BEFORE the sweep ran)
The `--mu-span DAYS` flag restricts the background rate-balance span (a
*rolling* window back from each origin). The full span reaches back into the
1964+ M5.5 backfill stratum, which is the suspected source of the N-test
hotness (n_z_mean -0.970, n_fail_frac 14.2% vs ~5% nominal at D14). The rule
below was fixed before any sweep numbers were seen — do not retro-fit it.

1. **Full re-calibration per span.** Each span runs a complete `backtest()`:
   frames built under the span's mu, then the ensemble weight grid-search,
   the ML stack fit, and the calibration maps all re-fit on those frames.
   Never swap the scalar under stale weights — that measures "new mu with
   stale weights," not "new mu".
2. **Selection is out-of-sample.** Pick on the **holdout** metrics —
   `n_z_holdout_mean` / `n_fail_holdout_frac` (the second half of origins)
   and `ig_holdout` — then confirm in-sample. Choosing the span on the same
   walk-forward you report inflates it (the span is a tuned hyperparameter).
3. **Acceptance (largest-that-passes):** among spans where
   `n_fail_holdout_frac <= 0.08` (nominal 5% + sampling noise) and
   `|n_z_holdout_mean| <= 1`, and `ig_holdout >= ` the D14 baseline
   (+0.0053 nats/quake, no regression) — pick the **largest** span. A span
   that overshoots to z=+1.3 is NOT better than z=-0.3. Largest-that-passes
   keeps the mu estimate as stable as possible. Track `n_fail_frac` (not
   just mean-z) as the primary miscalibration readout — mean-z can sit near
   0 while the tails still fail.
4. **Origin set identical across spans.** Compare on the origin intersection
   (`origins`/`n_target` must match the baseline), and eyeball `mu_final` +
   `mu_at_floor` — a short span that cannot balance pins mu to the
   0.05*lam_obs floor and its row is not apples-to-apples.
5. **S-test/M-test are invariance checks.** Rescaling mu moves only the
   rate-sensitive tests (N-test, Brier/IG); the spatial (S-test) and
   magnitude (M-test) tests are rate-normalized and should be ~invariant.
   If they move materially across spans, something leaks beyond the scalar —
   stop and investigate.
6. **The probes are tests, not the result.** Ten probes (mu-span x5, mstar2,
   stack-keep variants, bw-sweep, b-span) touch the SAME frozen holdout slice
   (frames[half:]) — the eventual "X passes the N-test" claim is evaluated
   exactly ONCE, at the end, on the single chosen configuration, and that
   number is what skill.json records. In-flight runs' holdout numbers are
   selection diagnostics; never let the chosen-on metric become the
   reported-as metric. **Enforced in code (three-way split):** the weight
   grid-search fits on the first third, hyperparameter selection (the bw
   sweep) reads the MIDDLE third (`ig_holdout` — a selection statistic, not
   the reported number), and `ig_final_test` (the untouched final third) is
   THE reported number.
7. **Regional calibration bins are empirical-Bayes pooled** (weight n/(n+20)
   toward the global map): sparse regions' alert-driving high-prob bins were
   1-of-2 / 1-of-3 samples that transformed LIVE probabilities — a bug, not a
   tuning knob. MODEL.md's "don't read bins with n<20" is now enforced in
   code, not just in prose.
8. **The bw-sweep is suspicious until the shuffled null passes.** A smoothing
   parameter whose IG rises monotonically to the edge of the tested range is
   the classic base-rate-convergence signature: a flatter field stops getting
   punished for confidently-wrong zeros. The IG is climatology-relative (the
   gap to the bw-MATCHED null), so a RISING gap is reassuring — but the
   deciding evidence is the spatially-shuffled null (--shuffle-null): permute
   epicenters, re-score; the real IG must survive above the shuffled
   distribution. And the plateau's physical meaning: a real correlation
   length lands at the tectonic scale (fault-segment / aftershock-zone), not
   the study-domain boundary — if IG still climbs at 300 km, that is the
   tell, not a reason to go wider.
6. **Era audit finding (era_audit.py, 2026-10-02):** the M>=5.5 rate IS
   stationary across eras (rolling-year rate 449/yr at 3-10yr, 483-486/yr at
   20-40yr — the ~8% excess is the 2011-2015 Tohoku sequence), so a mu-span
   change moves mu by at most ~8% and the ablation largely nulls by
   construction (run 1 confirmed: every metric identical to full history).
   BUT the Gutenberg-Richter b DIFFERS by era: backfill 1.06 vs modern
   1.12-1.17 — the global b (fitted on the full catalog, dominated by the
   backfill's 21k events) is pulled low, making p_ge too fat for the modern
   era. That is a TEMPORAL b-effect the per-region b refit cannot see; the
   candidate fix is fitting b on a modern-network window (post-2010), not a
   mu-span change.
