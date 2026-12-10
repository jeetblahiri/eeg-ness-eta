"""Study 2, Addendum A (STUDY2_ADDENDUM_A.md): score the TUSZ bank and test E6-E8.

    python scripts/score_tusz.py

Per encoder: R_seiz (within patient, P(an ictal window from ANOTHER seizure event is nearer than an
interictal window), averaged over ictal windows, then patients) and kNN_seiz (cross-patient k-nearest
neighbours, balanced accuracy, tie = 1/2). Predictors: Study 1's frozen eta and Delta eta.
Holm runs jointly over E1-E8 (STUDY2_PREREG.md §4, Addendum A §4) once analysis_s2.json exists.
Output: results/study2/{scores_tusz.json, analysis_tusz.json, tables_tusz.md}.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stats_util import holm  # noqa: E402
from eegness.crit3 import _mw  # noqa: E402
from score_s2 import K_PRIMARY, K_SECONDARY, OUT, S1_FILE, S1_SHA, encoders, knn, load, meta, rho  # noqa: E402

BANK = "tusz_nat"
FREEZE_SHA = "9e2b7074e3348730fe3fdad90f7c3449f6b7bac181ace5abee0c3f06a503a155"   # ADDENDUM_A_FREEZE.txt


def R_seiz(X, M, same_event: bool = False) -> dict:
    E = np.asarray(X, np.float64)
    sub, lab, ev = (np.asarray(M[k]) for k in ("subject", "state", "event"))
    per = {}
    for s in np.unique(sub):
        idx = np.nonzero(sub == s)[0]
        ict, inter = idx[lab[idx] == 1], idx[lab[idx] == 0]
        vals = []
        for i in ict:
            pos = ict[(ict != i) & (np.ones_like(ict, bool) if same_event else ev[ict] != ev[i])]
            if len(pos) == 0 or len(inter) == 0:
                continue
            vals.append(_mw(np.linalg.norm(E[pos] - E[i], axis=1), np.linalg.norm(E[inter] - E[i], axis=1)))
        if vals:
            per[int(s)] = float(np.mean(vals))
    return {"R": float(np.mean(list(per.values()))), "n": len(per)}


def score_encoder(enc: str) -> dict | None:
    Z = load(BANK, enc)
    if Z is None:
        return None
    M = meta(BANK)
    out = {"R_seiz": R_seiz(Z["x0"], M)["R"], "R_seiz_same_event": R_seiz(Z["x0"], M, same_event=True)["R"]}
    out.update(knn(Z["x0"], M))
    return out


def analyse(T: dict, S1: dict) -> dict:
    fms = sorted(e for e in S1 if e.startswith("fm_") and "_ri" not in e and S1[e]["functional"])
    have = [e for e in fms if e in T and f"{e}_ri0" in T and f"{e}_ri0" in S1]
    eta = lambda e: S1[e]["eta"]
    fam = lambda e, k: S1[e]["families"][k]
    res = {"models": have, "n": len(have)}
    C = {
        "E6": rho([eta(e) for e in have], [T[e]["R_seiz"] for e in have]),
        "E7": rho([eta(e) for e in have], [T[e][f"knn{K_PRIMARY}"] for e in have]),
        "E8": rho([eta(e) - eta(f"{e}_ri0") for e in have], [T[e]["R_seiz"] - T[f"{e}_ri0"]["R_seiz"] for e in have]),
    }
    res["confirmatory"] = C
    sec = {}
    for k in ("state", "event", "where"):
        sec[f"E6_{k}"] = rho([fam(e, k) for e in have], [T[e]["R_seiz"] for e in have])
        sec[f"E7_{k}"] = rho([fam(e, k) for e in have], [T[e][f"knn{K_PRIMARY}"] for e in have])
    for k in K_SECONDARY:
        sec[f"E7_k{k}"] = rho([eta(e) for e in have], [T[e][f"knn{k}"] for e in have])
    sec["E6_same_event"] = rho([eta(e) for e in have], [T[e]["R_seiz_same_event"] for e in have])
    pool = [e for e in S1 if S1[e]["functional"] and e in T and e not in ("ref_constant", "ref_waveform")]
    sec["E6_pooled"] = rho([eta(e) for e in pool], [T[e]["R_seiz"] for e in pool])
    sec["E7_pooled"] = rho([eta(e) for e in pool], [T[e][f"knn{K_PRIMARY}"] for e in pool])
    sec["n_pooled"] = len(pool)
    res["secondary"] = sec

    f2 = OUT / "analysis_s2.json"
    if f2.exists():
        A2 = json.loads(f2.read_text())["confirmatory"]
        ps = {k: v["p"] for k, v in A2.items()} | {k: v["p"] for k, v in C.items()}
        ph = holm(ps)
        res["joint_holm"] = {k: {"p": ps[k], "p_holm": ph[k], "supported": bool(ph[k] < 0.05)} for k in sorted(ps)}
        for k in C:
            C[k]["p_holm"], C[k]["supported"] = ph[k], bool(ph[k] < 0.05)
        res["holm_scope"] = "E1-E8 (joint, as pre-registered)"
    else:
        ph = holm({k: v["p"] for k, v in C.items()})
        for k in C:
            C[k]["p_holm_provisional"] = ph[k]
        res["holm_scope"] = "PROVISIONAL: E6-E8 only; rerun once analysis_s2.json exists"
    return res


def table(T: dict, S1: dict, A: dict) -> str:
    lab = {"E6": "eta(S1) vs R_seiz(TUSZ)", "E7": "eta(S1) vs kNN10(TUSZ)",
           "E8": "Delta eta(S1) vs Delta R_seiz(TUSZ), pretrained - twin"}
    rows = ["# Study 2, Addendum A: TUSZ ictal vs interictal", "", f"Holm scope: {A['holm_scope']}", "",
            "| Test | statistic | rho | p | p_Holm | supported |", "|---|---|---|---|---|---|"]
    for k, v in A["confirmatory"].items():
        ph = v.get("p_holm", v.get("p_holm_provisional", float("nan")))
        sup = {True: "yes", False: "no"}.get(v.get("supported"), "-")
        rows.append(f"| {k} | {lab[k]} | {v['rho']:.3f} | {v['p']:.2g} | {ph:.2g} | {sup} |")
    if "joint_holm" in A:
        rows += ["", "Joint Holm over E1-E8:", "", "| Test | p | p_Holm | supported |", "|---|---|---|---|"]
        rows += [f"| {k} | {v['p']:.2g} | {v['p_holm']:.2g} | {'yes' if v['supported'] else 'no'} |" for k, v in A["joint_holm"].items()]
    rows += ["", "## Secondary (uncorrected)", "", "| Analysis | rho | p | n |", "|---|---|---|---|"]
    rows += [f"| {k} | {v['rho']:.3f} | {v['p']:.2g} | {v['n']} |" for k, v in A["secondary"].items() if isinstance(v, dict)]
    rows += ["", "## Per encoder", "", "| Encoder | S1 eta | R_seiz | R_seiz (same event allowed) | kNN10 | kNN5 | kNN20 |",
             "|---|---|---|---|---|---|---|"]
    for e in sorted(T, key=lambda e: (e.startswith("ref_"), "_ri" in e, -S1.get(e, {}).get("eta", 0))):
        t = T[e]
        rows.append(f"| {e} | {S1.get(e, {}).get('eta', float('nan')):.3f} | {t['R_seiz']:.3f} | {t['R_seiz_same_event']:.3f} | "
                    f"{t['knn10']:.3f} | {t['knn5']:.3f} | {t['knn20']:.3f} |")
    return "\n".join(rows) + "\n"


def main():
    if hashlib.sha256(S1_FILE.read_bytes()).hexdigest() != S1_SHA:
        print("note: Study 1 scores differ from the file frozen with the Study 2 registration")
    reg = ROOT / "STUDY2_ADDENDUM_A.md"
    if reg.exists():
        assert hashlib.sha256(reg.read_bytes()).hexdigest() == FREEZE_SHA, "Addendum A changed"
    S1 = json.loads(S1_FILE.read_text())["encoders"]
    f = OUT / "scores_tusz.json"
    T = json.loads(f.read_text()) if f.exists() else {}
    for enc in encoders(BANK):
        if enc in T:
            continue
        r = score_encoder(enc)
        if r is None:
            continue
        T[enc] = r
        print(f"  {enc:24s} R_seiz {r['R_seiz']:.3f}  kNN10 {r['knn10']:.3f}", flush=True)
        f.write_text(json.dumps(T, indent=1, default=float))
    A = analyse(T, S1)
    (OUT / "analysis_tusz.json").write_text(json.dumps(A, indent=1, default=float))
    (OUT / "tables_tusz.md").write_text(table(T, S1, A))
    print((OUT / "tables_tusz.md").read_text())


if __name__ == "__main__":
    main()
