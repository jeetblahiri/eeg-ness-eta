"""Study 2 (pre-registered): score the external banks and test E1-E5.

    python scripts/score_study2.py

Per encoder and dataset (LEMON, EEGMMIDB-new): eta_rea^ext (Study 1's state family, unchanged),
R_rea^ext (Study 1's natural criterion), kNN^ext (cross-subject k-nearest-neighbour eyes open/closed,
no training). Predictors are read from Study 1's frozen scores (results/eta/scores.json).
Output: results/study2/scores_s2.json, results/study2/analysis_s2.json, results/study2/tables_s2.md.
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

from stats_util import holm, spearman_perm  # noqa: E402
from analyse import cf_perm  # noqa: E402
from eegness import abx, external  # noqa: E402
from eegness.natural_criteria import _mw  # noqa: E402

OUT = ROOT / "results" / "study2"
S1_FILE = ROOT / "results" / "eta" / "scores.json"
S1_SHA = "fe31ead24438ca9460598f9c340e19cb264719e411df10e43951737900a00685"   # recorded in the Study 2 freeze
N_PERM = 100_000
N_BOOT = 2000
DATASETS = {"lemon": ("lemon_state", "lemon_nat"), "mmi2": ("mmi2_state", "mmi2_nat")}
K_PRIMARY, K_SECONDARY = 10, (5, 20)


def load(bank: str, enc: str):
    f = OUT / f"emb_{bank}" / f"{enc}.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return {k: z[k] for k in z.files if k != "_meta"}


def meta(bank: str) -> dict:
    z = np.load(OUT / f"emb_{bank}" / "meta.npz")
    return {k: z[k] for k in z.files}


def encoders(bank: str) -> list[str]:
    return sorted(p.stem for p in (OUT / f"emb_{bank}").glob("*.npz") if p.stem != "meta")


# ------------------------------------------------------------------------------------ measures
def eta_rea(Z, M, subjects=None, n_boot=N_BOOT) -> dict:
    if subjects is not None:
        Z, M = abx.subset(Z, M, np.isin(M["subject"], list(subjects)))
    sc = abx.score({"rea": Z}, {"rea": M}, n_boot=n_boot, families=("state",))
    out = {"eta_rea": sc.contrasts["rea"], "P": sc.P["state"], "endpoint": sc.endpoint["rea"]}
    if n_boot:
        out["ci"] = abx.ci(sc.boot["rea"])
    return out


def R_rea(X, M, subjects) -> dict:
    """Study 1's R_rea (natural_criteria.mmi_criteria) on any subject set: within subject, P(a same-condition
    natural window is nearer than an other-condition one), averaged over anchors, then subjects."""
    E = np.asarray(X, np.float64)
    sub, st = np.asarray(M["subject"]), np.asarray(M["state"])
    rea = {}
    for s in sorted(subjects):
        idx = np.nonzero(sub == s)[0]
        if min(np.sum(st[idx] == 0), np.sum(st[idx] == 1)) < 2:
            continue
        rea[int(s)] = float(np.mean([_mw(np.linalg.norm(E[idx[(st[idx] == st[i]) & (idx != i)]] - E[i], axis=1),
                                         np.linalg.norm(E[idx[st[idx] != st[i]]] - E[i], axis=1)) for i in idx]))
    return {"R_rea": float(np.mean(list(rea.values()))) if rea else float("nan"), "n": len(rea)}


def knn(X, M, ks=(K_PRIMARY,) + K_SECONDARY) -> dict:
    """Cross-subject kNN (Euclidean, model's own space): each natural window is classified eyes
    open/closed by majority vote of its k nearest windows from OTHER subjects; a tied vote earns
    1/2 (the expected score of a random tie-break). Balanced accuracy per subject (mean of its
    eyes-open and eyes-closed accuracies), averaged over subjects."""
    E = np.asarray(X, np.float64)
    sub, st = np.asarray(M["subject"]), np.asarray(M["state"]).astype(int)
    sq = (E ** 2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * E @ E.T, 0))
    D[sub[:, None] == sub[None, :]] = np.inf
    order = np.argsort(D, axis=1, kind="stable")
    out = {}
    for k in ks:
        votes = st[order[:, :k]].mean(1)
        correct = np.where(votes == 0.5, 0.5, ((votes > 0.5).astype(int) == st).astype(float))
        bacc = [np.mean([correct[(sub == s) & (st == c)].mean() for c in (0, 1)])
                for s in np.unique(sub) if all(np.any((sub == s) & (st == c)) for c in (0, 1))]
        out[f"knn{k}"] = float(np.mean(bacc))
    return out


def score_encoder(ds: str, enc: str) -> dict | None:
    bs, bn = DATASETS[ds]
    Zs, Zn = load(bs, enc), load(bn, enc)
    if Zs is None or Zn is None:
        return None
    Ms, Mn = meta(bs), meta(bn)
    A, B = external.halves(bs)
    allsub = set(A) | set(B)
    r = {"AB": eta_rea(Zs, Ms), "A": eta_rea(Zs, Ms, A, 0), "B": eta_rea(Zs, Ms, B, 0)}
    out = {"eta_rea": r["AB"]["eta_rea"], "eta_rea_ci": r["AB"].get("ci"), "eta_rea_A": r["A"]["eta_rea"],
           "eta_rea_B": r["B"]["eta_rea"], "P": r["AB"]["P"], "endpoint": r["AB"]["endpoint"]}
    for h, subs in (("AB", allsub), ("A", set(A)), ("B", set(B))):
        out[f"R_rea_{h}"] = R_rea(Zn["x0"], Mn, subs)["R_rea"]
    out.update(knn(Zn["x0"], Mn))
    return out


# ---------------------------------------------------------------------------------- hypotheses
def rho(x, y, n_perm=N_PERM) -> dict:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    r = spearman_perm(x[ok], y[ok], n_perm=n_perm)
    return {"rho": r["rho"], "p": r["p"], "n": int(ok.sum())}


def analyse(S2: dict, S1: dict) -> dict:
    fms = sorted(e for e in S1 if e.startswith("fm_") and "_ri" not in e and S1[e]["functional"])
    L, Mn = S2["lemon"], S2["mmi2"]
    have = [e for e in fms if e in L and e in Mn and f"{e}_ri0" in L and f"{e}_ri0" in S1]
    st = lambda e, key="state": S1[e]["families"][key]
    con = lambda e, c: S1[e]["contrasts"][c]
    res = {"models": have, "n": len(have)}
    T = {
        "E1": rho([st(e) for e in have], [L[e]["R_rea_AB"] for e in have]),
        "E2": cf_perm([L[e]["eta_rea_A"] for e in have], [L[e]["eta_rea_B"] for e in have],
                      [L[e]["R_rea_A"] for e in have], [L[e]["R_rea_B"] for e in have], n_perm=N_PERM),
        "E3": rho([st(e) for e in have], [L[e][f"knn{K_PRIMARY}"] for e in have]),
        "E4": rho([st(e) - st(f"{e}_ri0") for e in have],
                  [L[e]["R_rea_AB"] - L[f"{e}_ri0"]["R_rea_AB"] for e in have]),
        "E5": rho([st(e) for e in have], [Mn[e]["R_rea_AB"] for e in have]),
    }
    ph = holm({k: v["p"] for k, v in T.items()})
    for k in T:
        T[k]["p_holm"] = ph[k]
        T[k]["supported"] = bool(ph[k] < 0.05)
    res["confirmatory"] = T

    # instrument check: eta_rea at LEMON vs Study 1 eta_rea, all functional encoders
    func = [e for e in S1 if S1[e]["functional"] and e in L and e not in ("ref_constant", "ref_waveform")]
    ic = rho([con(e, "rea") for e in func], [L[e]["eta_rea"] for e in func])
    ic["reproduced"] = bool(ic["rho"] >= 0.70)
    ic["encoders"] = func
    res["instrument_check"] = ic

    sec = {}
    eta = lambda e: S1[e]["eta"]
    sec["E1_eta"] = rho([eta(e) for e in have], [L[e]["R_rea_AB"] for e in have])
    sec["E3_eta"] = rho([eta(e) for e in have], [L[e][f"knn{K_PRIMARY}"] for e in have])
    sec["E4_eta"] = rho([eta(e) - eta(f"{e}_ri0") for e in have],
                        [L[e]["R_rea_AB"] - L[f"{e}_ri0"]["R_rea_AB"] for e in have])
    sec["E5_eta"] = rho([eta(e) for e in have], [Mn[e]["R_rea_AB"] for e in have])
    for c in ("rea", "vig"):
        sec[f"E1_eta_{c}"] = rho([con(e, c) for e in have], [L[e]["R_rea_AB"] for e in have])
        sec[f"E3_eta_{c}"] = rho([con(e, c) for e in have], [L[e][f"knn{K_PRIMARY}"] for e in have])
    for k in K_SECONDARY:
        sec[f"E3_k{k}"] = rho([st(e) for e in have], [L[e][f"knn{k}"] for e in have])
    pool = [e for e in func if e in Mn]
    sec["E1_pooled"] = rho([st(e) for e in pool], [L[e]["R_rea_AB"] for e in pool])
    sec["E3_pooled"] = rho([st(e) for e in pool], [L[e][f"knn{K_PRIMARY}"] for e in pool])
    sec["E5_pooled"] = rho([st(e) for e in pool], [Mn[e]["R_rea_AB"] for e in pool])
    sec["E2_mmi2"] = cf_perm([Mn[e]["eta_rea_A"] for e in have], [Mn[e]["eta_rea_B"] for e in have],
                             [Mn[e]["R_rea_A"] for e in have], [Mn[e]["R_rea_B"] for e in have], n_perm=N_PERM)
    sec["E2_lemon_pooled"] = cf_perm([L[e]["eta_rea_A"] for e in pool], [L[e]["eta_rea_B"] for e in pool],
                                     [L[e]["R_rea_A"] for e in pool], [L[e]["R_rea_B"] for e in pool], n_perm=N_PERM)
    sec["n_pooled"] = len(pool)
    res["secondary"] = sec
    return res


def table(S2, S1, A) -> str:
    rows = ["# Study 2: external validation", "",
            "## Confirmatory (14 functional pretrained FMs; one-sided; Holm over E1-E5)", "",
            "| Test | statistic | rho | p | p_Holm | supported |", "|---|---|---|---|---|---|"]
    lab = {"E1": "eta_state(S1) vs R_rea(LEMON)", "E2": "eta_rea(LEMON, half) vs R_rea(LEMON, other half), cross-fitted",
           "E3": "eta_state(S1) vs kNN10(LEMON)", "E4": "Delta eta_state(S1) vs Delta R_rea(LEMON), pretrained - twin",
           "E5": "eta_state(S1) vs R_rea(EEGMMIDB-new)"}
    for k, v in A["confirmatory"].items():
        r = v.get("rho", v.get("rho_cf"))
        rows.append(f"| {k} | {lab[k]} | {r:.3f} | {v['p']:.2g} | {v['p_holm']:.2g} | {'yes' if v['supported'] else 'no'} |")
    ic = A["instrument_check"]
    rows += ["", f"Instrument check: rho(eta_rea S1, eta_rea LEMON) = {ic['rho']:.3f} over n = {ic['n']} functional encoders "
             f"({'reproduced' if ic['reproduced'] else 'NOT reproduced'}; criterion rho >= 0.70).", "",
             "## Secondary (uncorrected)", "", "| Analysis | rho | p | n |", "|---|---|---|---|"]
    for k, v in A["secondary"].items():
        if isinstance(v, dict):
            rows.append(f"| {k} | {v.get('rho', v.get('rho_cf')):.3f} | {v['p']:.2g} | {v['n']} |")
    rows += ["", "## Per encoder", "",
             "| Encoder | S1 eta_state | S1 eta_rea | LEMON eta_rea [95% CI] | LEMON R_rea | LEMON kNN10 | MMI-new eta_rea | MMI-new R_rea | MMI-new kNN10 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for e in sorted(S2["lemon"], key=lambda e: (e.startswith("ref_"), "_ri" in e, -S1.get(e, {}).get("families", {}).get("state", 0))):
        L, Mn, s1 = S2["lemon"][e], S2["mmi2"].get(e, {}), S1.get(e, {})
        ci = L.get("eta_rea_ci") or [np.nan, np.nan]
        f = lambda d, k: f"{d[k]:.3f}" if k in d and d[k] is not None and np.isfinite(d[k]) else "-"
        rows.append(f"| {e} | {f(s1.get('families', {}), 'state')} | {f(s1.get('contrasts', {}), 'rea')} | "
                    f"{L['eta_rea']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}] | {f(L, 'R_rea_AB')} | {f(L, 'knn10')} | "
                    f"{f(Mn, 'eta_rea')} | {f(Mn, 'R_rea_AB')} | {f(Mn, 'knn10')} |")
    return "\n".join(rows) + "\n"


def main():
    sha = hashlib.sha256(S1_FILE.read_bytes()).hexdigest()
    if sha != S1_SHA:
        print(f"note: Study 1 scores differ from the file frozen with the Study 2 registration ({sha})")
    S1 = json.loads(S1_FILE.read_text())["encoders"]
    f = OUT / "scores_s2.json"
    S2 = json.loads(f.read_text()) if f.exists() else {}
    for ds, (bs, _) in DATASETS.items():
        S2.setdefault(ds, {})
        for enc in encoders(bs):
            if enc in S2[ds]:
                continue
            r = score_encoder(ds, enc)
            if r is None:
                continue
            S2[ds][enc] = r
            print(f"  {ds:5s} {enc:24s} eta_rea {r['eta_rea']:.3f}  R_rea {r['R_rea_AB']:.3f}  kNN10 {r['knn10']:.3f}", flush=True)
            f.write_text(json.dumps(S2, indent=1, default=float))
    A = analyse(S2, S1)
    (OUT / "analysis_s2.json").write_text(json.dumps(A, indent=1, default=float))
    (OUT / "tables_s2.md").write_text(table(S2, S1, A))
    print((OUT / "tables_s2.md").read_text())


if __name__ == "__main__":
    main()
