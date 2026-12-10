"""Score every encoder with eta: pooled halves (with patient bootstrap), each
half separately, the gate, the robustness metrics, the noise check (V4) and the information curves.

    python scripts/score.py            -> results/eta/scores.json, results/eta/boot.npz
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
from eegness import abx, embeddings  # noqa: E402
from eegness import metrics as M  # noqa: E402

OUT = embeddings.OUT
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


def summary(s: abx.Scored, boot: bool = True) -> dict:
    d = {"eta": s.eta, "families": s.families, "contrasts": s.contrasts, "P": s.P,
         "threshold": s.threshold, "endpoint": s.endpoint}
    if boot and s.boot:
        d["ci"] = {k: abx.ci(v) for k, v in s.boot.items()}
    return d


def main():
    # extra twin seeds (_ri1, _ri2) are scored by scripts/twin_seeds.py, not here
    encs = [e for e in embeddings.encoders("event_A") if embeddings.inputs(e, "AB") is not None
            and not re.search(r"_ri[1-9]\d*$", e)]
    Ms_ab = embeddings.inputs(encs[0], "AB")[1]
    W = abx.boot_weights(Ms_ab, N_BOOT, seed=0)          # identical draws for every encoder: paired
    res, boots = {}, {}
    old = json.loads((OUT / "scores.json").read_text())["encoders"] if (OUT / "scores.json").exists() else {}
    for e in encs:
        Zs, Ms = embeddings.inputs(e, "AB")
        s = abx.score(Zs, Ms, n_boot=N_BOOT, W=W)
        r = {"kind": "reference" if e.startswith("ref_") else "fm",
             "arm": "twin" if e.endswith("_ri0") else "pre", **summary(s)}
        boots[e] = np.stack([s.boot[k] for k in ("eta", "state", "event", "where", "vig", "rea")])
        for h in ("A", "B"):
            sh = abx.score(*embeddings.inputs(e, h), n_boot=0)
            r[f"half_{h}"] = summary(sh, boot=False)
        r["robust"] = {m: abx.score(Zs, Ms, n_boot=0, metric=m).families | {"eta": abx.score(Zs, Ms, n_boot=0, metric=m).eta}
                       for m in ("std_euclid", "cosine")}
        r["gate"] = old.get(e, {}).get("gate") or gate(Zs, Ms)
        r["functional"] = bool(r["gate"]["mean"] >= 0.70)
        r["noise"] = {str(sd): abx.score({b: abx.add_noise(Z, sd, seed=7) for b, Z in Zs.items()}, Ms, n_boot=0).eta
                      for sd in (0.1, 0.3, 1.0)}
        r["raw_null"] = {f: float(np.mean([abx.raw_outcomes(Zs[b], f, len(abx.LADDERS[f]))[0].mean()
                                           for b in abx.FAMILY_BANKS[f]])) for f in abx.FAMILIES}
        if r["kind"] == "reference" or r["arm"] == "pre":
            r["information"] = old.get(e, {}).get("information") or {
                f: abx.information_curve(Zs[abx.FAMILY_BANKS[f][0]], Ms[abx.FAMILY_BANKS[f][0]], f)
                for f in abx.FAMILIES}
            r["info_threshold"] = {f: abx.threshold(abx.LADDERS[f], v) for f, v in r["information"].items()}
        res[e] = r
        print(f"{e:24s} eta {s.eta:+.3f} [{r['ci']['eta'][0]:+.3f},{r['ci']['eta'][1]:+.3f}] "
              f"st {s.families['state']:+.3f} ev {s.families['event']:+.3f} wh {s.families['where']:+.3f} "
              f"| A {r['half_A']['eta']:+.3f} B {r['half_B']['eta']:+.3f} | gate {r['gate']['mean']:.2f}", flush=True)
    (OUT / "scores.json").write_text(json.dumps({"encoders": res, "ladders": {k: list(v) for k, v in abx.LADDERS.items()},
                                                 "n_boot": N_BOOT}, indent=1, default=float))
    np.savez_compressed(OUT / "boot.npz", **boots)
    print(f"scored {len(res)} encoders", flush=True)


if __name__ == "__main__":
    main()
