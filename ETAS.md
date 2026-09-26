# ETAS — Epidemic-Type Aftershock Sequence (deep-dive)

Doc-only deep-dive (implementation deferred to Phase 2 notebooks). ETAS is
the standard model for **cascading seismicity**: each earthquake triggers
offspring, which trigger more — the epidemic metaphor.

## The model

Conditional intensity (rate at time t, given history H_t):

```
λ(t | H_t) = μ + Σ_{i: t_i < t}  K · exp(α·(M_i − M_c)) / (t − t_i + c)^p

μ  = background rate (events/yr, tectonic loading)
K  = productivity per unit magnitude
α  = magnitude efficiency of triggering (how strongly bigger parents trigger)
c  = temporal offset (fixes the 1/0 singularity; ~0.01 days)
p  = Omori decay exponent (~1.1–1.5; higher = faster decay)
```

Each term is an **Omori-law aftershock decay** scaled by parent magnitude —
COLLISION_TIME.md's Omori residual feature and this model are two views of
the same physics.

## Branching ratio (the number that decides everything)

```
n_branch = Σ offspring per parent = K·exp(α·(M − M_c))·(integrated Omori kernel)
```

- `n_branch < 1` — subcritical: every swarm dies out; catalog is mostly
  background (safe to decluster + model mainshocks separately)
- `n_branch ≥ 1` — critical/supercritical: cascades sustain themselves;
  **declustering is the wrong move** — the sequence IS the signal

This is why ETAS and declustering are dual views of the same catalog, not
rivals: estimate n_branch first, then choose the pipeline.

## Fitting (why it's deferred)

MLE over the full likelihood requires summing the kernel over all event
pairs at every optimization step — O(n²) per iteration, plus numerical
integration of the Omori tail (time-varying observation window correction).
Practical routes:
- **obspy** + custom MLE, or the `pyetas` / `etas` Python packages
- grid-search μ, α, p on binned rates (crude but zero-dep) — good enough
  for a baseline comparison in Phase 2
- log-likelihood residuals vs a plain Poisson model = the "ETAS helps?"
  metric; if it doesn't beat Poisson on held-out data, don't ship it

## Simulation (zero-dep, phase-2 notebook sketch)

```
thin a nonhomogeneous Poisson process:
  start with background events ~ Poisson(μ)
  for each event i: offspring intensity = K·exp(α(M_i−M_c))/(t−t_i+c)^p
  sample offspring times by rejection sampling, magnitudes ~ GR(b)
  recurse until no offspring
verify: simulated catalog recovers GR b + has realistic Omori decay
```

Simulated catalogs with known μ, α, p are the calibration harness: fit the
grid-search estimator to simulations where the truth is known before
trusting it on real data.

## Feature integration (feeds Phase 2)
- **n_branch per region**: decides declustered-vs-full pipeline per region
- **μ map**: background rate = the renewal/BPT input (see IMPACT_FREQUENCY.md)
- **ETAS residuals**: observed minus predicted rate — persistent positive
  residuals flag regions under stress (cross-check with MOMENT_BUDGET.md)
- **short-term forecast**: λ(t) forward-projected 24h–7d = the operational
  scoring API's core output format

## Caveats
- ETAS is **descriptive** (it fits clustering) — it does not forecast
  tectonic loading; pair it with BPT/renewal for time-dependent hazard.
- α and p trade off against each other in fits on short catalogs; fit per
  region with ≥ several hundred events, never globally.
- The 1/(t−t_i)^p kernel assumes triggering decays universally — swarms
  (fluid-driven) often have p < 1 (slow decay) vs tectonic p ~ 1.3; a
  two-population model is the honest upgrade if residuals show it.
