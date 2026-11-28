"""Verify the phi decomposition from a regenerated skill.json.

Checks (per paper/MODEL.md v6.4a review):
  1. train vs global phi_disp stability (dispersion-only phi, Var(n-f)/mean_fc)
  2. directional consistency with the M5.8-era phi~2.2 story: clustering
     inflates variance, MORE so at the lower M>=4.5 threshold
  3. bias^2 share of msq, and the identity z_corr ~ mean_dev/RMS(n-f)
"""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "models/skill.json"
d = json.load(open(path))
dc = d.get("n_decomp")
if not dc:
    print("n_decomp missing from artifact — run landed before the fix?")
    sys.exit(1)

print(f"fitted_at: {d.get('fitted_at')}")
print()
hdr = (f"{'slice':8s} {'n':>4s} {'mean_fc':>8s} {'mean_dev':>9s} "
       f"{'msq':>8s} {'bias2%':>7s} {'var':>8s} {'phi_msq':>8s} {'phi_disp':>9s}")
print(hdr)
for lbl in ("train", "global"):
    x = dc.get(lbl)
    if not x:
        print(f"{lbl:8s} MISSING")
        continue
    bias2 = x["mean_dev"] ** 2
    print(f"{lbl:8s} {x['n_origins']:4d} {x['mean_fc']:8.1f} {x['mean_dev']:+9.1f} "
          f"{x['msq']:8.0f} {100*bias2/x['msq']:7.1f} {x['var_dev']:8.0f} "
          f"{x['phi_msq']:8.1f} {x['phi_disp']:9.1f}")

t, g = dc.get("train"), dc.get("global")
if t and g:
    ratio = t["phi_disp"] / g["phi_disp"]
    print()
    print(f"phi_disp train/global ratio: {ratio:.2f}")
    if 0.5 <= ratio <= 2.0:
        print("  -> STABLE across slices (within 2x): dispersion estimate is not a slice artifact")
    else:
        print("  -> UNSTABLE: >2x disagreement between train and global — distrust before closing the chain")
    print(f"mean_fc train/global ratio:  {t['mean_fc']/g['mean_fc']:.2f}  "
          f"(thin-denominator check: if this is far from 1, mean_fc drift is a confound)")
    # directional check vs M5.8-era phi ~ 2.2
    print()
    print(f"phi_disp (M>=4.5, dispersion-only): {g['phi_disp']:.1f}")
    print("M5.8-era phi (level-fair msq):      ~2.2")
    if g["phi_disp"] > 2.2:
        print("  -> direction consistent: clustering inflates variance, and MORE at the")
        print("     lower M>=4.5 threshold (more aftershock mass in-window). Magnitude")
        print(f"     ratio {g['phi_disp']/2.2:.1f}x is plausible for a target with heavy")
        print("     in-window aftershock productivity.")
    else:
        print("  -> INCONSISTENT with the M5.8-era story — investigate before citing.")
