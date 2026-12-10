"""Robustness analysis R1 (Study 2 registration): random-init twins with seeds 1 and 2.

The Study 1 primary results stay as frozen (seed-0 twin). This reports:
  - the seed SD of twin eta (and of each family) per model;
  - M1 with Delta eta = pretrained - mean of the three twins (sign test over functional models);
  - M2-within with Delta (eta and criteria) against the three-twin mean, per half, cross-fitted.
Writes results/eta/twin_seeds.json; never touches scores.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from stats_util import holm  # noqa: E402
from analyse import cf_perm  # noqa: E402
from eegness import natural_criteria, abx, embeddings  # noqa: E402

OUT = ROOT / "results" / "eta" / "twin_seeds.json"
FAM_CRIT = {"state": "R_state", "event": "R_IED", "where": "R_region"}


def score_enc(enc):
    r = {}
    for h in ("A", "B", "AB"):
        inp = embeddings.inputs(enc, h)
        if inp is None:
            return None
        s = abx.score(*inp, n_boot=0)
        c = natural_criteria.criteria(enc, h, info=False)
        if c is None:
            return None
        r[h] = {"eta": s.eta, **s.families, **{k: v for k, v in c.items() if k in FAM_CRIT.values()}}
    return r


def main():
    S1 = json.loads((ROOT / "results" / "eta" / "scores.json").read_text())["encoders"]
    C1 = json.loads((ROOT / "results" / "eta" / "criteria.json").read_text())
    R = json.loads(OUT.read_text()) if OUT.exists() else {"encoders": {}}
    fms = sorted(e for e in S1 if e.startswith("fm_") and "_ri" not in e)
    for e in fms:
        for sd in (1, 2):
            name = f"{e}_ri{sd}"
            if name in R["encoders"]:
                continue
            r = score_enc(name)
            if r is None:
                print(f"  {name}: missing embeddings", flush=True)
                continue
            R["encoders"][name] = r
            print(f"  {name:24s} eta {r['AB']['eta']:+.3f}", flush=True)
            OUT.write_text(json.dumps(R, indent=1, default=float))

    def twin(e, h, k):        # seed 0 from the frozen Study 1 files, seeds 1-2 from this run
        return [pre(f"{e}_ri0", h, k)] + [R["encoders"][f"{e}_ri{s}"][h][k] for s in (1, 2)]

    def pre(e, h, k):
        if k in FAM_CRIT.values():
            return C1[e][h][k]
        d = S1[e] if h == "AB" else S1[e][f"half_{h}"]
        return d["eta"] if k == "eta" else d["families"][k]

    func = [e for e in fms if S1[e]["functional"] and all(f"{e}_ri{s}" in R["encoders"] for s in (1, 2))]
    out = {"n": len(func), "per_model": {}}
    for e in func:
        tw = {k: twin(e, "AB", k) for k in ("eta",) + abx.FAMILIES}
        out["per_model"][e] = {"twin_eta_seeds": tw["eta"], "twin_eta_sd": float(np.std(tw["eta"], ddof=1)),
                               "family_sd": {f: float(np.std(tw[f], ddof=1)) for f in abx.FAMILIES},
                               "delta_eta_seed0": pre(e, "AB", "eta") - tw["eta"][0],
                               "delta_eta_mean3": pre(e, "AB", "eta") - float(np.mean(tw["eta"]))}
    d0 = np.array([out["per_model"][e]["delta_eta_seed0"] for e in func])
    d3 = np.array([out["per_model"][e]["delta_eta_mean3"] for e in func])
    out["M1"] = {"seed0_up": int((d0 > 0).sum()), "mean3_up": int((d3 > 0).sum()),
                 "mean3_sign_p": float(binomtest(int((d3 > 0).sum()), len(d3), 0.5, alternative="greater").pvalue),
                 "median_twin_eta_sd": float(np.median([out["per_model"][e]["twin_eta_sd"] for e in func])),
                 "max_twin_eta_sd": float(np.max([out["per_model"][e]["twin_eta_sd"] for e in func]))}
    m2 = {}
    for fam, crit in FAM_CRIT.items():
        dA = [pre(e, "A", fam) - np.mean(twin(e, "A", fam)) for e in func]
        dB = [pre(e, "B", fam) - np.mean(twin(e, "B", fam)) for e in func]
        cA = [pre(e, "A", crit) - np.mean(twin(e, "A", crit)) for e in func]
        cB = [pre(e, "B", crit) - np.mean(twin(e, "B", crit)) for e in func]
        m2[fam] = cf_perm(dA, dB, cA, cB)
    ph = holm({k: v["p"] for k, v in m2.items()})
    for k in m2:
        m2[k]["p_holm_within3"] = ph[k]
    out["M2_within_mean3"] = m2
    R["analysis"] = out
    OUT.write_text(json.dumps(R, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "per_model"}, indent=1, default=float))


if __name__ == "__main__":
    main()
