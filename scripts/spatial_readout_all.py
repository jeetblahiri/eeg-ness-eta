"""Robustness analysis R2 (exploratory; Study 2 registration): the channel-preserving read-out of
spatial_readout.py, extended to all three families and to the natural criteria.

For the 7 models with a channel x time token grid (pretrained and seed-0 twin): tokens are averaged
over time only and concatenated over channels. Every Study 1 bank and the natural vepiset and
EEGMMIDB windows are embedded with this read-out. Then:
  - full eta (state, event, where) per half and pooled;
  - R_state, R_IED and R_region per half (natural_criteria, Euclidean, unchanged);
  - M2 recomputed among these models with this read-out, and a "best available read-out" M2 over
    all 14 functional models (the 7 channel-token models with the spatial read-out, the rest with
    their standard read-out).
Output: results/eta/spatial_readout_all.json
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np  # noqa: E402

from analyse import cf_perm  # noqa: E402
from eegness import abxbanks, natural_criteria, abx, embeddings  # noqa: E402
from embed import ref_maxabs  # noqa: E402
from spatial_readout import DIR, MODELS, SpatialFM  # noqa: E402

BANKS = ("state_A", "state_B", "event_A", "event_B", "mmi_state", "mmi_nat", "ieds")
OUT = ROOT / "results" / "eta" / "spatial_readout_all.json"
FAM_CRIT = {"state": "R_state", "event": "R_IED", "where": "R_region"}


def embed_all():
    from eegness.encoders.base import encode_batched
    from eegness.vepiset import IEDBank
    scale = ref_maxabs()
    banks = None
    for m, key in MODELS.items():
        for arm in ("pre", "ri0"):
            name = m if arm == "pre" else f"{m}_ri0"
            files = {b: DIR / f"emb_{b}" / f"{name}.npz" for b in BANKS}
            todo = [b for b in BANKS if not files[b].exists()]
            if not todo:
                continue
            if banks is None:
                banks = {b: abxbanks.make_bank(b) for b in BANKS if b != "ieds"}
                banks["ieds"] = IEDBank()
            t = time.time()
            enc = SpatialFM(m, pretrained=(arm == "pre"), seed=0, ref_maxabs=scale)
            enc.key = key
            for b in todo:
                bank = banks[b]
                files[b].parent.mkdir(parents=True, exist_ok=True)
                E = {k: encode_batched(enc, bank.get(k), bank.ch_names, bank.fs, batch=32)["mean"].astype(np.float16)
                     for k in bank.keys}
                np.savez(files[b], **E)
            del enc
            print(f"  embedded {name} ({', '.join(todo)}) in {time.time() - t:.0f}s", flush=True)


def load(b, name):
    z = np.load(DIR / f"emb_{b}" / f"{name}.npz")
    return {k: z[k].astype(np.float64) for k in z.files}


def inputs(name, half):
    halves = ["A", "B"] if half == "AB" else [half]
    Zs, Ms = {}, {}
    for kind, bank in (("vig", "state"), ("event", "event")):
        parts = [(load(f"{bank}_{h}", name), embeddings.meta(f"{bank}_{h}")) for h in halves]
        Zs[kind] = {k: np.concatenate([p[0][k] for p in parts], 0) for k in parts[0][0]}
        Ms[kind] = {k: np.concatenate([p[1][k] for p in parts], 0) for k in parts[0][1]}
    Z, M = load("mmi_state", name), embeddings.meta("mmi_state")
    keep = set().union(*[abxbanks.mmi_halves()["AB".index(h)] for h in halves])
    mask = np.isin(M["subject"], list(keep))
    Zs["rea"] = {k: v[mask] for k, v in Z.items()}
    Ms["rea"] = {k: v[mask] for k, v in M.items()}
    return Zs, Ms


def criteria(name, half):
    mi = np.load(embeddings.V2_IEDS / "meta.npz")
    out = natural_criteria.vepiset_criteria(load("ieds", name)["x0"], {k: mi[k] for k in mi.files}, half, info=False)
    out.update(natural_criteria.mmi_criteria(load("mmi_nat", name)["x0"], embeddings.meta("mmi_nat"), half, info=False))
    out["R_state"] = float(np.nanmean([out["R_vig"], out["R_rea"]]))
    return {k: v for k, v in out.items() if not isinstance(v, dict)}


def main():
    embed_all()
    R = json.loads(OUT.read_text()) if OUT.exists() else {"encoders": {}}
    for m in MODELS:
        for name in (m, f"{m}_ri0"):
            if name in R["encoders"]:
                continue
            r = {}
            for h in ("A", "B"):
                s = abx.score(*inputs(name, h), n_boot=0)
                r[f"eta_{h}"] = {"eta": s.eta, **s.families}
                r[f"crit_{h}"] = criteria(name, h)
            s = abx.score(*inputs(name, "AB"), n_boot=1000)
            r["eta_AB"] = {"eta": s.eta, **s.families}
            r["ci_AB"] = {f: abx.ci(s.boot[f]) for f in ("eta",) + abx.FAMILIES}
            r["crit_AB"] = criteria(name, "AB")
            R["encoders"][name] = r
            print(f"{name:16s} eta {s.eta:.3f}  " + " ".join(f"{f} {s.families[f]:+.3f}" for f in abx.FAMILIES)
                  + "  | " + " ".join(f"{c} {r['crit_AB'][c]:.3f}" for c in FAM_CRIT.values()), flush=True)
            OUT.write_text(json.dumps(R, indent=1, default=float))

    # M2 with this read-out (exploratory)
    S1 = json.loads((ROOT / "results" / "eta" / "scores.json").read_text())["encoders"]
    C1 = json.loads((ROOT / "results" / "eta" / "criteria.json").read_text())
    E = R["encoders"]
    pre = [m for m in MODELS if S1[f"fm_{m}"]["functional"]]
    m2 = {}
    for fam, crit in FAM_CRIT.items():
        m2[f"{fam}_across_n{len(pre)}"] = cf_perm([E[m]["eta_A"][fam] for m in pre], [E[m]["eta_B"][fam] for m in pre],
                                                  [E[m]["crit_A"][crit] for m in pre], [E[m]["crit_B"][crit] for m in pre])
        m2[f"{fam}_within_n{len(pre)}"] = cf_perm([E[m]["eta_A"][fam] - E[f"{m}_ri0"]["eta_A"][fam] for m in pre],
                                                  [E[m]["eta_B"][fam] - E[f"{m}_ri0"]["eta_B"][fam] for m in pre],
                                                  [E[m]["crit_A"][crit] - E[f"{m}_ri0"]["crit_A"][crit] for m in pre],
                                                  [E[m]["crit_B"][crit] - E[f"{m}_ri0"]["crit_B"][crit] for m in pre])
    # best available read-out over all 14 functional pretrained models
    fms = sorted(e[3:] for e in S1 if e.startswith("fm_") and "_ri" not in e and S1[e]["functional"])

    def val(m, h, fam=None, crit=None):
        if m in E:
            return E[m][f"eta_{h}"][fam] if fam else E[m][f"crit_{h}"][crit]
        return S1[f"fm_{m}"][f"half_{h}"]["families"][fam] if fam else C1[f"fm_{m}"][h][crit]
    for fam, crit in FAM_CRIT.items():
        m2[f"{fam}_best_readout_n{len(fms)}"] = cf_perm([val(m, "A", fam) for m in fms], [val(m, "B", fam) for m in fms],
                                                        [val(m, "A", crit=crit) for m in fms], [val(m, "B", crit=crit) for m in fms])
    R["M2_spatial"] = m2
    OUT.write_text(json.dumps(R, indent=1, default=float))
    for k, v in m2.items():
        print(f"  M2 {k:28s} rho_cf {v['rho_cf']:+.3f}  p {v['p']:.3g}  n {v['n']}")


if __name__ == "__main__":
    main()
