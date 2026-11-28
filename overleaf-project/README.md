# Overleaf Project — ETAS Forecast Paper

## Upload to Overleaf
1. Create new project on Overleaf: "New Project" → "Upload Project" → select this folder (or zip it first)
2. Main file: `main.tex`
3. Compile: `latexmk -pdf main.tex` (Overleaf does this automatically)

## Structure
```
main.tex              # Entry point, inputs all sections
introduction.tex      # Introduction (placeholder)
methods_validation.tex# Methods: three-test validation protocol
results.tex           # Results (all numbers from skill.json a840fd3)
discussion.tex        # Discussion (placeholder with structure)
conclusion.tex        # Conclusion
appendix_model.tex    # Model specification
appendix_validation.tex # Validation protocol details
appendix_prospective.tex # Prospective record schema
references.bib        # Bibliography (22 entries)
```

## Key Files (synced from repo)
- `methods_validation.tex` — from repo `paper/methods_validation.tex` (commit b1bd421)
- `results.tex` — from repo `paper/results.tex` (commit a6e38f2)
- `references.bib` — 22 entries covering ETAS, CSEP, validation, etc.

## Compile
Overleaf auto-compiles with `latexmk -pdf`. If you need shell-escape for minted:
- Overleaf Menu → Settings → Compiler → "LaTeX" + "Shell Escape"

## Verified Numbers (from skill.json @ a840fd3)
All numbers in results.tex trace to `models/skill.json` (fitted_at 2026-11-28T16:40Z):
- IG final: +0.1040 [CI 0.091, 0.148]
- Paired perm (pub/honest): 0/10,000 both slices
- N-test raw: z=+11.43 (fail 100%) — level gap
- N-test corrected: z=+0.87 (retracted)
- φ_disp ≈ 30 (12× Poisson)
- S-test: 81.1% positive
- M-test: -1.15 mag (conservative)
- Brier cal: 0.002883
- Decision: beats baselines at all c/L

## Provenance
Artifact chain: `main.tex` → inputs `methods_validation.tex` + `results.tex` → numbers from `models/skill.json` (a840fd3) → MODEL.md v6/v6.4a/v6.5 → code commits (175c655, 5668c85, 5f735c7, a840fd3, b1bd421, a6e38f2).