# ETAS Prospective Forecast

Code, validation artifacts, and paper source for a calibrated, prospective ETAS
forecast of M≥4.5 earthquakes at a 7-day horizon.

**Preprint (Zenodo, citable DOI):** https://doi.org/10.5281/zenodo.24646767

**Prospective forecast archive dataset (Zenodo, citable DOI):** https://doi.org/10.5281/zenodo.24732358

## Contents

- `models/forecast.py` — ETAS-MLE model, backtest, and validation protocol
- `models/skill.json` — validated artifact backing all numbers in the paper
- `models/MODEL.md` — model version history and narrative
- `models/calibration.json` — live calibration/probability mapping
- `scripts/check_phi_decomp.py` — verifies the overdispersion bias/variance decomposition
- `scripts/verify_citations.py` — checks every bibliography DOI against Crossref
- `overleaf-project/` — full LaTeX paper source
- `paper/` — standalone copies of Methods/Results sections
- `ETAS.md`, `EARTHQUAKE_RESEARCH.md`, `EARTHQUAKE_README.md`, `EARTHQUAKE_SETUP.md` — supporting notes

## Validation summary

- Information gain: +0.104 nats/quake (p ≈ 9.4×10⁻¹⁴) over a smoothed-seismicity
  climatology baseline
- Paired permutation test (CSEP-style): p < 10⁻⁴ under both published and
  selection-safe honest ensemble weights
- Spatial shuffle test: p = 0.000
- A documented 0.40× systematic under-prediction in absolute event counts is
  disclosed; the raw N-test fails one-sidedly, and a previously reported
  "corrected" pass was retracted after it was found to be a bias/RMS
  construction artifact, not evidence of count consistency (see `models/MODEL.md`
  §v6.4a and the Discussion section of the paper)

This is a forecast, not an earthquake-prediction system — see the paper's
Discussion for an explicit statement of what it is and is not.

## License

Code and supporting materials in this repo: CC BY-NC-SA 4.0 (see `LICENSE`).
The preprint itself (Zenodo DOI above) is separately licensed CC BY 4.0.
