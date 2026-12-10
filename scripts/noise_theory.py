"""Exploratory (post hoc, after V4): eta under embedding noise over a wide range, and the
dimension scaling predicted by the large-noise limit (paper, Proposition 4).

Proposition 4: with i.i.d. isotropic noise of per-coordinate sd sigma, one ABX comparison keeps an
advantage P - 1/2 = Delta * c_D / sigma^2 + o(sigma^-2), c_D ~ 1/sqrt(24 pi D) for large D. V4 sets
sigma = sd * s / sqrt(D) (s = RMS spread), so at fixed sd the advantage scales as sqrt(D) / sd^2,
and noise that removes a fixed fraction of eta needs sd proportional to D^(1/4).

Checks: (1) eta -> 0 as sd grows, for every functional encoder; (2) the rank correlation of D with
the fraction of eta kept at sd = 1 (V4's setting); (3) the spread of the kept fraction across
encoders, with sd rescaled as sd * (D / 256)^(1/4) versus unscaled.
Output: results/eta/noise_theory.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eegness import abx, embeddings  # noqa: E402

SDS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
OUT = ROOT / "results" / "eta" / "noise_theory.json"


def main():
    S = json.loads((ROOT / "results" / "eta" / "scores.json").read_text())["encoders"]
    R = json.loads(OUT.read_text()) if OUT.exists() else {}
    for e, v in S.items():
        if not v["functional"] or e in R:
            continue
        inp = embeddings.inputs(e, "AB")
        if inp is None:
            continue
        Zs, Ms = inp
        D = int(next(iter(Zs["event"].values())).shape[1])
        R[e] = {"D": D, "eta0": v["eta"],
                "eta": {str(sd): abx.score({b: abx.add_noise(Z, sd, seed=7) for b, Z in Zs.items()}, Ms, n_boot=0).eta
                        for sd in SDS}}
        print(f"{e:24s} D={D:5d} " + " ".join(f"{R[e]['eta'][str(sd)]:+.3f}" for sd in SDS), flush=True)
        OUT.write_text(json.dumps(R, indent=1))
    # analysis over encoders with eta0 > 0.05
    es = [e for e in R if R[e]["eta0"] > 0.05]
    D = np.array([R[e]["D"] for e in es], float)
    kept = lambda e, sd: R[e]["eta"][str(sd)] / R[e]["eta0"]
    k1 = np.array([kept(e, 1.0) for e in es])
    rho = spearmanr(D, k1)

    def interp(e, sd):   # kept fraction at any sd (linear in log sd)
        xs = np.log(SDS)
        return float(np.interp(np.log(sd), xs, [kept(e, s) for s in SDS]))
    spread = {}
    for target in (1.0, 2.0, 4.0):
        raw = np.array([interp(e, target) for e in es])
        sc = np.array([interp(e, target * (R[e]["D"] / 256) ** 0.25) for e in es])
        spread[str(target)] = {"sd_raw_kept_iqr": float(np.subtract(*np.percentile(raw, [75, 25]))),
                               "sd_scaled_kept_iqr": float(np.subtract(*np.percentile(sc, [75, 25]))),
                               "rho_D_kept_raw": float(spearmanr(D, raw)[0]), "rho_D_kept_scaled": float(spearmanr(D, sc)[0])}
    out = {"encoders": R, "sds": SDS,
           "summary": {"n": len(es), "rho_D_kept_at_sd1": float(rho[0]), "p": float(rho[1]),
                       "max_eta_at_sd32": float(max(abs(R[e]["eta"]["32.0"]) for e in R)),
                       "all_below_0.03_at_sd": next((sd for sd in SDS if all(abs(R[e]["eta"][str(sd)]) < 0.03 for e in R)), None),
                       "rescaled": spread}}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
