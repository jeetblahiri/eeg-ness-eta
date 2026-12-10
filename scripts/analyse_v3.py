"""Pre-registered analysis of eta v3 (ETA_V3_SPEC.md §5, §7): validity V1-V8, hypotheses M1-M3, M5,
report cards, tables.

    python scripts/analyse_v3.py   -> results/eta_v3/criteria.json, analysis_v3.json, tables_v3.md
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, rankdata

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from eegness import crit3, eta3, io3  # noqa: E402
from stats_util import NICE, bench_criteria, holm, objectives, spearman_perm  # noqa: E402

OUT = io3.OUT
FAM_CRIT = {"state": "R_state", "event": "R_IED", "where": "R_region"}
EXPERT_REFS = ["ref_bandpower", "ref_bandpower_global", "ref_spike", "ref_expert", "ref_csd"]
N_PERM = 100_000


def nice(e: str) -> str:
    if e.startswith("ref_"):
        return e[4:]
    m = e[3:].replace("_ri0", "")
    return NICE.get(m, m) + (" (twin)" if e.endswith("_ri0") else "")


# ---------------------------------------------------------------------------------------------
def criteria(encs) -> dict:
    f = OUT / "criteria.json"
    C = json.loads(f.read_text()) if f.exists() else {}
    for e in encs:
        if e in C and all(h in C[e] for h in ("A", "B", "AB", "A_cos", "B_cos")):
            continue
        c = {}
        for h in ("A", "B", "AB"):
            r = crit3.criteria(e, h, info=(h != "AB"))
            if r is None:
                break
            c[h] = {k: v for k, v in r.items() if not isinstance(v, dict)}
        else:
            for h in ("A", "B"):
                r = crit3.criteria(e, h, metric="std_cosine", info=False)
                c[f"{h}_cos"] = {k: v for k, v in r.items() if not isinstance(v, dict)}
            C[e] = c
            print(f"  criteria {e:24s} " + " ".join(f"{k} {c['AB'][k]:.3f}" for k in ("R_state", "R_IED", "R_region")),
                  flush=True)
            f.write_text(json.dumps(C, indent=1, default=float))
    return C


def zrank(v):
    r = rankdata(v)
    return (r - r.mean()) / (r.std() + 1e-12)


def cf_perm(eA, eB, cA, cB, n_perm=N_PERM, seed=0) -> dict:
    """Cross-fitted Spearman rho_cf = (rho(eta_A, crit_B) + rho(eta_B, crit_A)) / 2 with a one-sided
    permutation p (model labels of the criteria permuted jointly in both halves)."""
    eA, eB, cA, cB = (np.asarray(x, float) for x in (eA, eB, cA, cB))
    ok = np.isfinite(eA) & np.isfinite(eB) & np.isfinite(cA) & np.isfinite(cB)
    eA, eB, cA, cB = eA[ok], eB[ok], cA[ok], cB[ok]
    n = len(eA)
    zeA, zeB, zcA, zcB = zrank(eA), zrank(eB), zrank(cA), zrank(cB)
    obs = 0.5 * (np.mean(zeA * zcB) + np.mean(zeB * zcA))
    rng = np.random.default_rng(seed)
    P = np.argsort(rng.random((n_perm, n)), axis=1)
    null = 0.5 * ((zeA[None] * zcB[P]).mean(1) + (zeB[None] * zcA[P]).mean(1))
    return {"rho_cf": float(obs), "rho_AB": float(np.mean(zeA * zcB)), "rho_BA": float(np.mean(zeB * zcA)),
            "p": float((np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1)), "n": int(n)}


def partial_cf(S, C, es, fam, n_perm=20_000, seed=0) -> dict:
    """Cross-fitted partial Spearman of eta_fam (one half) with its criterion (other half), with the
    other two families' eta (same half as eta_fam) partialled out of both; permutation p (criterion
    labels permuted jointly in both halves)."""
    c = FAM_CRIT[fam]
    others = [g for g in FAM_CRIT if g != fam]

    def resid(v, cov):
        X = np.column_stack([np.ones(len(v))] + [zrank(x) for x in cov])
        y = zrank(v)
        return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    parts = []
    for h, o in (("A", "B"), ("B", "A")):
        x = [S[e][f"half_{h}"]["families"][fam] for e in es]
        y = np.asarray([C[e][o][c] for e in es], float)
        cov = [[S[e][f"half_{h}"]["families"][g] for e in es] for g in others]
        parts.append((resid(x, cov), y, cov))

    def stat(perm):
        v = []
        for rx, y, cov in parts:
            ry = resid(y[perm], cov)
            v.append(float(np.corrcoef(rx, ry)[0, 1]))
        return float(np.mean(v))
    n = len(es)
    obs = stat(np.arange(n))
    rng = np.random.default_rng(seed)
    null = np.array([stat(rng.permutation(n)) for _ in range(n_perm)])
    return {"partial_rho_cf": obs, "p": float((np.sum(null >= obs - 1e-12) + 1) / (n_perm + 1)), "n": n}


# ---------------------------------------------------------------------------------------------
def rotate_check(e: str) -> float:
    """V6: max |change in eta| under 3 random Householder reflections (an orthogonal map), isotropic
    scaling by 3.7 and a random translation."""
    Zs, Ms = io3.inputs(e, "AB")
    D = next(iter(Zs["event"].values())).shape[1]
    rng = np.random.default_rng(11)
    vs = [rng.standard_normal(D) for _ in range(3)]
    vs = [v / np.linalg.norm(v) for v in vs]
    t = rng.standard_normal(D)

    def T(X):
        X = np.asarray(X, np.float64)
        for v in vs:
            X = X - 2.0 * np.outer(X @ v, v)
        return 3.7 * X + t
    moved = {b: {k: T(v) for k, v in Z.items()} for b, Z in Zs.items()}
    return abs(eta3.score(Zs, Ms, n_boot=0).eta - eta3.score(moved, Ms, n_boot=0).eta)


def validity(S: dict) -> dict:
    func = [e for e, r in S.items() if r["functional"]]
    V = {}
    V["V1"] = {"eta_constant": S["ref_constant"]["eta"], "pass": S["ref_constant"]["eta"] == 0.0}
    w = S["ref_waveform"]["ci"]
    V["V2"] = {"waveform_eta": S["ref_waveform"]["eta"], "ci": {f: w[f] for f in eta3.FAMILIES},
               "pass": all(w[f][0] <= 0 <= w[f][1] for f in eta3.FAMILIES)}
    top = {f: {e: S[e]["P"][f][-1] for e in EXPERT_REFS} for f in eta3.FAMILIES}
    V["V3"] = {"top_P": top, "pass": all(max(top[f].values()) >= 0.75 for f in eta3.FAMILIES)}
    rises = {e: max(S[e]["noise"][sd] - S[e]["eta"] for sd in S[e]["noise"]) for e in func}
    falls = {e: S[e]["noise"]["1.0"] < S[e]["eta"] for e in func if S[e]["eta"] > 0.05}
    V["V4"] = {"max_rise": max(rises.values()), "worst": max(rises, key=rises.get),
               "all_fall_at_sd1": all(falls.values()), "not_falling": [e for e, v in falls.items() if not v],
               "pass": max(rises.values()) <= 0.03 and all(falls.values())}
    bg, sp = S["ref_bandpower_global"], S["ref_spike"]
    V["V5"] = {"bandpower_global_where_ci": bg["ci"]["where"], "spike_event_vs_state": [sp["families"]["event"], sp["families"]["state"]],
               "bandpower_global_state_vs_where": [bg["families"]["state"], bg["families"]["where"]],
               "pass": bg["ci"]["where"][0] <= 0 <= bg["ci"]["where"][1] and sp["families"]["event"] > sp["families"]["state"]
               and bg["families"]["state"] > bg["families"]["where"]}
    rot = {e: rotate_check(e) for e in ["fm_eegdino", "fm_labram", "ref_csd"] if e in S}
    V["V6"] = {"max_abs_change": max(rot.values()), "per_encoder": rot, "pass": max(rot.values()) < 1e-9}
    a = [S[e]["half_A"]["eta"] for e in func]
    b = [S[e]["half_B"]["eta"] for e in func]
    fam = {f: spearman_perm([S[e]["half_A"]["families"][f] for e in func], [S[e]["half_B"]["families"][f] for e in func])
           for f in eta3.FAMILIES}
    r7 = spearman_perm(a, b)
    V["V7"] = {"rho": r7["rho"], "n": r7["n"], "families": {f: v["rho"] for f, v in fam.items()}, "pass": r7["rho"] >= 0.80}
    p1 = [S[e]["P"]["state"][-1] for e in func]
    pe = [float(np.mean(list(S[e]["endpoint"].values()))) for e in func]
    r8 = spearman_perm(p1, pe)
    V["V8"] = {"rho": r8["rho"], "n": r8["n"], "pass": r8["rho"] >= 0.60}
    return V


def main():
    S = json.loads((OUT / "scores.json").read_text())["encoders"]
    B = dict(np.load(OUT / "boot.npz"))
    encs = sorted(S)
    print("criteria ...", flush=True)
    C = criteria(encs)
    S = {e: S[e] for e in encs if e in C}
    models = sorted({e[3:].replace("_ri0", "") for e in S if e.startswith("fm_")})
    pre = [f"fm_{m}" for m in models if f"fm_{m}" in S]
    fpre = [e for e in pre if S[e]["functional"]]
    pairs = [(e, e + "_ri0") for e in fpre if e + "_ri0" in S]
    A = {"n": {"models": len(pre), "functional": len(fpre), "pairs": len(pairs)},
         "nonfunctional": [e for e in pre if not S[e]["functional"]]}

    print("validity ...", flush=True)
    A["validity"] = validity(S)

    # M1: learned
    m1 = {}
    for e, t in pairs:
        d = B[e][0] - B[t][0]
        m1[e] = {"eta": S[e]["eta"], "twin": S[t]["eta"], "delta": S[e]["eta"] - S[t]["eta"], "ci": eta3.ci(d),
                 "families_delta": {f: S[e]["families"][f] - S[t]["families"][f] for f in eta3.FAMILIES}}
    n_up = sum(v["delta"] > 0 for v in m1.values())
    n_sig = sum(v["ci"][0] > 0 for v in m1.values())
    n_down = sum(v["ci"][1] < 0 for v in m1.values())
    A["M1"] = {"models": m1, "n_up": n_up, "n_ci_above_0": n_sig, "n_ci_below_0": n_down, "n": len(m1),
               "p_sign": float(binomtest(n_up, len(m1), 0.5, alternative="greater").pvalue) if m1 else float("nan")}

    # M2: predictive validity on held-out patients
    def vals(es, key, half, src="eta"):
        if src == "eta":
            return [S[e][f"half_{half}"]["families"][key] for e in es]
        return [C[e][half][key] for e in es]

    tests, sec = {}, {}
    for f, c in FAM_CRIT.items():
        tests[f"{f}|models"] = cf_perm(vals(fpre, f, "A"), vals(fpre, f, "B"), vals(fpre, c, "A", "c"), vals(fpre, c, "B", "c"))
        dA = [S[e]["half_A"]["families"][f] - S[t]["half_A"]["families"][f] for e, t in pairs]
        dB = [S[e]["half_B"]["families"][f] - S[t]["half_B"]["families"][f] for e, t in pairs]
        cA = [C[e]["A"][c] - C[t]["A"][c] for e, t in pairs]
        cB = [C[e]["B"][c] - C[t]["B"][c] for e, t in pairs]
        tests[f"{f}|within"] = cf_perm(dA, dB, cA, cB)
    hp = holm({k: v["p"] for k, v in tests.items()})
    for k in tests:
        tests[k]["p_holm"] = hp[k]
        tests[k]["supported"] = hp[k] < 0.05
    A["M2"] = tests

    pooled = [e for e in S if S[e]["functional"] and e not in ("ref_constant", "ref_waveform")]
    for f, c in FAM_CRIT.items():
        sec[f"{f}|pooled"] = cf_perm(vals(pooled, f, "A"), vals(pooled, f, "B"), vals(pooled, c, "A", "c"), vals(pooled, c, "B", "c"))
        dc = c.replace("R_", "D_")
        sec[f"{f}|models|{dc}"] = cf_perm(vals(fpre, f, "A"), vals(fpre, f, "B"), vals(fpre, dc, "A", "c"), vals(fpre, dc, "B", "c"))
        sec[f"{f}|models|std_cosine"] = cf_perm(vals(fpre, f, "A"), vals(fpre, f, "B"),
                                                [C[e]["A_cos"][c] for e in fpre], [C[e]["B_cos"][c] for e in fpre])
        sec[f"{f}|models|eta_pooled_vs_crit_AB"] = spearman_perm([S[e]["families"][f] for e in fpre], [C[e]["AB"][c] for e in fpre])
    for con, crit in (("vig", "R_vig"), ("rea", "R_rea")):
        for tgt in ("R_vig", "R_rea"):
            sec[f"{con}->{tgt}|models"] = cf_perm([S[e]["half_A"]["contrasts"][con] for e in fpre],
                                                  [S[e]["half_B"]["contrasts"][con] for e in fpre],
                                                  vals(fpre, tgt, "A", "c"), vals(fpre, tgt, "B", "c"))
    sec["eta|models|mean_R"] = cf_perm([S[e]["half_A"]["eta"] for e in fpre], [S[e]["half_B"]["eta"] for e in fpre],
                                       [np.mean([C[e]["A"][c] for c in FAM_CRIT.values()]) for e in fpre],
                                       [np.mean([C[e]["B"][c] for c in FAM_CRIT.values()]) for e in fpre])
    A["M2_secondary"] = sec

    # M3: specificity matrix (pretrained models)
    M3 = {f: {c: cf_perm(vals(fpre, f, "A"), vals(fpre, f, "B"), vals(fpre, c, "A", "c"), vals(fpre, c, "B", "c"), n_perm=2000)["rho_cf"]
              for c in FAM_CRIT.values()} for f in FAM_CRIT}
    A["M3"] = {"matrix": M3, "diagonal_dominant": {f: M3[f][FAM_CRIT[f]] > np.mean([v for c, v in M3[f].items() if c != FAM_CRIT[f]])
                                                   for f in FAM_CRIT}}

    # M3 exploratory (not pre-registered): each family's own criterion, controlling for the other two families
    A["M3_partial"] = {f: partial_cf(S, C, fpre, f) for f in FAM_CRIT}

    # M5: published benchmarks (descriptive)
    bc = bench_criteria()
    m5 = {}
    for k, crit in bc.items():
        ms = [m for m in crit if f"fm_{m}" in S and S[f"fm_{m}"]["functional"]]
        if len(ms) >= 4:
            m5[k] = {"eta": spearman_perm([S[f"fm_{m}"]["eta"] for m in ms], [crit[m] for m in ms], alternative="two-sided"),
                     "models": ms}
    A["M5"] = m5

    # report cards
    obj = objectives()
    cards = {}
    for e in pre:
        r, m = S[e], e[3:]
        t = S.get(e + "_ri0")
        cards[e] = {"name": nice(e), "objective": obj.get(m, ""), "eta": r["eta"], "ci": r["ci"]["eta"],
                    "families": r["families"], "family_ci": {f: r["ci"][f] for f in eta3.FAMILIES},
                    "contrasts": r["contrasts"], "threshold": r["threshold"], "info_threshold": r.get("info_threshold"),
                    "twin": t["eta"] if t else None, "delta": m1.get(e, {}).get("delta"), "delta_ci": m1.get(e, {}).get("ci"),
                    "gate": r["gate"]["mean"], "functional": r["functional"],
                    "criteria": {k: C[e]["AB"][k] for k in ("R_state", "R_vig", "R_rea", "R_IED", "R_region")},
                    "information": {k: C[e]["A"].get(k) for k in ("D_vig", "D_rea", "D_IED", "D_region")}}
    A["cards"] = cards
    A["references"] = {e: {"eta": S[e]["eta"], "ci": S[e]["ci"]["eta"], "families": S[e]["families"],
                           "threshold": S[e]["threshold"], "criteria": {k: C[e]["AB"][k] for k in ("R_state", "R_IED", "R_region")}}
                       for e in S if e.startswith("ref_")}
    (OUT / "analysis_v3.json").write_text(json.dumps(A, indent=1, default=float))
    write_tables(A, S, C)
    print(json.dumps({k: A[k] for k in ("n", "nonfunctional")}, default=float))
    print("VALIDITY", {k: v["pass"] for k, v in A["validity"].items()})
    print("M1", {k: A["M1"][k] for k in ("n_up", "n_ci_above_0", "n_ci_below_0", "n", "p_sign")})
    print("M3 partial", {f: (round(v["partial_rho_cf"], 3), round(v["p"], 4)) for f, v in A["M3_partial"].items()})
    for k, v in A["M2"].items():
        print("M2", k, {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()})


def fmt(v, d=2):
    return "–" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{d}f}"


def fth(v, unit):
    if v is None or not np.isfinite(v):
        return "never"
    return f"{v:.2f}" if unit == "lam" else f"{v:.2f}×"


def write_tables(A, S, C):
    L = ["# η v3 tables (generated by scripts/analyse_v3.py)", "",
         "## Table 1. η v3 for 15 open EEG foundation models (ZUNA dropped, DEVIATIONS.md D2; both halves pooled; 95% patient-bootstrap CI)", "",
         "| Model | pretraining objective | η [95% CI] | state | event | where | λ₇₅ | IED α₇₅ | where α₇₅ | twin η | Δη [95% CI] | gate | R_state | R_IED | R_region |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    cards = sorted(A["cards"].values(), key=lambda c: -c["eta"])
    for c in cards:
        th = c["threshold"]
        L.append(f"| {c['name']}{'' if c['functional'] else ' ‡'} | {c['objective']} | {c['eta']:.3f} [{c['ci'][0]:.3f}, {c['ci'][1]:.3f}] | "
                 f"{c['families']['state']:.3f} | {c['families']['event']:.3f} | {c['families']['where']:.3f} | "
                 f"{fth(th['state'], 'lam')} | {fth(th['event'], 'a')} | {fth(th['where'], 'a')} | {fmt(c['twin'], 3)} | "
                 + (f"{c['delta']:+.3f} [{c['delta_ci'][0]:+.3f}, {c['delta_ci'][1]:+.3f}]" if c["delta"] is not None else "–")
                 + f" | {c['gate']:.2f} | {c['criteria']['R_state']:.3f} | {c['criteria']['R_IED']:.3f} | {c['criteria']['R_region']:.3f} |")
    L += ["", "‡ fails the functional gate (state probe AUROC < 0.70): reported, never ranked or correlated.", "",
          "## Table 2. References (the scale's anchors)", "",
          "| Reference | η [95% CI] | state | event | where | R_state | R_IED | R_region |", "|---|---|---|---|---|---|---|---|"]
    for e, r in sorted(A["references"].items(), key=lambda kv: -kv[1]["eta"]):
        L.append(f"| {e[4:]} | {r['eta']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}] | {r['families']['state']:.3f} | "
                 f"{r['families']['event']:.3f} | {r['families']['where']:.3f} | {r['criteria']['R_state']:.3f} | "
                 f"{r['criteria']['R_IED']:.3f} | {r['criteria']['R_region']:.3f} |")
    L += ["", "## Table 3. Pre-registered tests (M2: cross-fitted Spearman, held-out patients; Holm over 6)", "",
          "| Test | level | n | ρ_cf | ρ(η_A, R_B) | ρ(η_B, R_A) | p | p (Holm) | supported |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in A["M2"].items():
        f, lev = k.split("|")
        L.append(f"| η_{f} → {FAM_CRIT[f]} | {lev} | {v['n']} | {v['rho_cf']:+.2f} | {v['rho_AB']:+.2f} | {v['rho_BA']:+.2f} | "
                 f"{v['p']:.4f} | {v['p_holm']:.4f} | {'yes' if v['supported'] else 'no'} |")
    L += ["", "## Table 4. Secondary analyses (not corrected)", "", "| Analysis | n | ρ | p |", "|---|---|---|---|"]
    for k, v in A["M2_secondary"].items():
        L.append(f"| {k} | {v['n']} | {v.get('rho_cf', v.get('rho')):+.2f} | {v['p']:.4f} |")
    L += ["", "## Table 5. Validity", "", "| Check | result | pass |", "|---|---|---|"]
    for k, v in A["validity"].items():
        L.append(f"| {k} | {json.dumps({kk: vv for kk, vv in v.items() if kk != 'pass'}, default=lambda x: round(float(x), 3))[:300]} | {v['pass']} |")
    (OUT / "tables_v3.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
