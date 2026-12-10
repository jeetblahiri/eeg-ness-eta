"""Score every encoder with eta v3 (ETA_V3_SPEC.md): pooled halves (with patient bootstrap), each
half separately, the gate, the robustness metrics, the noise check (V4) and the information curves.

    python scripts/score_v3.py            -> results/eta_v3/scores.json, results/eta_v3/boot.npz
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eegness import eta3, io3  # noqa: E402
from eegness import metrics as M  # noqa: E402

OUT = io3.OUT
N_BOOT = 2000


def gate(Zs: dict, Ms: dict) -> dict:
    """Subject-grouped 5-fold probe of state on the state banks' natural windows, per contrast."""
    out = {}
    for b in ("vig", "rea"):
        Z, m = Zs[b], Ms[b]
        X = np.concatenate([Z["x1"], Z["x2"], Z["x3"], Z["xr"]], 0).astype(np.float64)
        st = np.asarray(m["state"])
        y = np.concatenate([st, st, st, 1 - st])
        g = np.tile(np.asarray(m["subject"]), 4)
        if np.allclose(X.std(0), 0):
            out[b] = 0.5
            continue
        if X.shape[1] > 256:                              # PCA for speed; fitted on all windows (unsupervised)
            Xc = X - X.mean(0)
            _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
            X = Xc @ Vt[:256].T
        out[b] = float(M.probe_auroc(X, y, groups=g))
    out["mean"] = float(np.mean([out["vig"], out["rea"]]))
    return out


def summary(s: eta3.Scored, boot: bool = True) -> dict:
    d = {"eta": s.eta, "families": s.families, "contrasts": s.contrasts, "P": s.P,
         "threshold": s.threshold, "endpoint": s.endpoint}
    if boot and s.boot:
        d["ci"] = {k: eta3.ci(v) for k, v in s.boot.items()}
    return d


def main():
    # extra twin seeds (_ri1, _ri2) are scored by scripts/twin_seeds_v3.py, not here
    encs = [e for e in io3.encoders("event_A") if io3.inputs(e, "AB") is not None
            and not re.search(r"_ri[1-9]\d*$", e)]
    Ms_ab = io3.inputs(encs[0], "AB")[1]
    W = eta3.boot_weights(Ms_ab, N_BOOT, seed=0)          # identical draws for every encoder: paired
    res, boots = {}, {}
    old = json.loads((OUT / "scores.json").read_text())["encoders"] if (OUT / "scores.json").exists() else {}
    for e in encs:
        Zs, Ms = io3.inputs(e, "AB")
        s = eta3.score(Zs, Ms, n_boot=N_BOOT, W=W)
        r = {"kind": "reference" if e.startswith("ref_") else "fm",
             "arm": "twin" if e.endswith("_ri0") else "pre", **summary(s)}
        boots[e] = np.stack([s.boot[k] for k in ("eta", "state", "event", "where", "vig", "rea")])
        for h in ("A", "B"):
            sh = eta3.score(*io3.inputs(e, h), n_boot=0)
            r[f"half_{h}"] = summary(sh, boot=False)
        r["robust"] = {m: eta3.score(Zs, Ms, n_boot=0, metric=m).families | {"eta": eta3.score(Zs, Ms, n_boot=0, metric=m).eta}
                       for m in ("std_euclid", "cosine")}
        r["gate"] = old.get(e, {}).get("gate") or gate(Zs, Ms)
        r["functional"] = bool(r["gate"]["mean"] >= 0.70)
        r["noise"] = {str(sd): eta3.score({b: eta3.add_noise(Z, sd, seed=7) for b, Z in Zs.items()}, Ms, n_boot=0).eta
                      for sd in (0.1, 0.3, 1.0)}
        r["raw_null"] = {f: float(np.mean([eta3.raw_outcomes(Zs[b], f, len(eta3.LADDERS[f]))[0].mean()
                                           for b in eta3.FAMILY_BANKS[f]])) for f in eta3.FAMILIES}
        if r["kind"] == "reference" or r["arm"] == "pre":
            r["information"] = old.get(e, {}).get("information") or {
                f: eta3.information_curve(Zs[eta3.FAMILY_BANKS[f][0]], Ms[eta3.FAMILY_BANKS[f][0]], f)
                for f in eta3.FAMILIES}
            r["info_threshold"] = {f: eta3.threshold(eta3.LADDERS[f], v) for f, v in r["information"].items()}
        res[e] = r
        print(f"{e:24s} eta {s.eta:+.3f} [{r['ci']['eta'][0]:+.3f},{r['ci']['eta'][1]:+.3f}] "
              f"st {s.families['state']:+.3f} ev {s.families['event']:+.3f} wh {s.families['where']:+.3f} "
              f"| A {r['half_A']['eta']:+.3f} B {r['half_B']['eta']:+.3f} | gate {r['gate']['mean']:.2f}", flush=True)
    (OUT / "scores.json").write_text(json.dumps({"encoders": res, "ladders": {k: list(v) for k, v in eta3.LADDERS.items()},
                                                 "n_boot": N_BOOT}, indent=1, default=float))
    np.savez_compressed(OUT / "boot.npz", **boots)
    print(f"scored {len(res)} encoders", flush=True)


if __name__ == "__main__":
    main()
