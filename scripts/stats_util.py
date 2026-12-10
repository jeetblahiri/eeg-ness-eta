"""Shared helpers: one-sided Spearman permutation test, Holm correction, model names and objectives,
and the published benchmark numbers used descriptively (M5).
"""
from __future__ import annotations
import csv
import itertools
from pathlib import Path
import numpy as np
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]


BENCH = ROOT / "benchmarks"


NICE = {"bendr": "BENDR", "biot": "BIOT", "labram": "LaBraM", "eegpt": "EEGPT", "signaljepa": "S-JEPA",
        "cbramod": "CBraMod", "codebrain": "CodeBrain", "reve": "REVE", "luna": "LUNA", "brainomni": "BrainOmni",
        "eegdino": "EEG-DINO", "steegformer": "ST-EEGFormer", "neurorvq": "NeuroRVQ", "zuna": "ZUNA",
        "pratibha2": "Pratibha2", "axon": "AXON"}


BENCH_NAME = {"bendr": "BENDR", "biot": "BIOT", "labram": "LaBraM", "eegpt": "EEGPT", "cbramod": "CBraMod",
              "reve": "REVE"}


STATE_TASKS = ["ADFTD", "BCIC-2a", "HMC", "Mimul-11", "SEED-V", "SEED-VII", "TUAB", "Workload"]


def spearman_perm(a, b, n_perm=100_000, alternative="greater", seed=0):
    """Spearman rho with an exact (n <= 8) or Monte Carlo permutation p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ra, rb = rankdata(a), rankdata(b)
    rho = float(np.corrcoef(ra, rb)[0, 1]) if np.std(ra) > 0 and np.std(rb) > 0 else float("nan")
    if not np.isfinite(rho):
        return {"rho": rho, "p": float("nan"), "n": len(a)}
    n = len(a)
    if n <= 8:
        perms = np.array(list(itertools.permutations(range(n))))
    else:
        rng = np.random.default_rng(seed)
        perms = np.array([rng.permutation(n) for _ in range(n_perm)])
    rr = np.array([np.corrcoef(ra, rb[p])[0, 1] for p in perms])
    if alternative == "greater":
        p = float(np.mean(rr >= rho - 1e-12))
    else:
        p = float(np.mean(np.abs(rr) >= abs(rho) - 1e-12))
    return {"rho": rho, "p": p, "n": n}


def holm(ps: dict) -> dict:
    keys = sorted(ps, key=lambda k: ps[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


# ---------------------------------------------------------------------------------------------
def bench_criteria():
    rows = list(csv.DictReader(open(BENCH / "eegfmbench_v3.csv")))
    crit = {}
    for proto in ("frozen_multi", "full_multi", "lora_multi", "scratch_full_multi"):
        crit[f"FMB_{proto}"] = {m: float(np.mean([float(r["mean"]) for r in rows if r["protocol"] == proto
                                                  and r["model"] == b and r["metric"] == "B-Acc"
                                                  and r["dataset"] not in ("SEED", "PhysioMI")]))
                                for m, b in BENCH_NAME.items()}
        crit[f"FMB_{proto}_TUEV"] = {m: float(next(r["mean"] for r in rows if r["protocol"] == proto and r["model"] == b
                                                   and r["metric"] == "B-Acc" and r["dataset"] == "TUEV"))
                                     for m, b in BENCH_NAME.items()}
        crit[f"FMB_{proto}_state"] = {m: float(np.mean([float(r["mean"]) for r in rows if r["protocol"] == proto
                                                        and r["model"] == b and r["metric"] == "B-Acc"
                                                        and r["dataset"] in STATE_TASKS]))
                                      for m, b in BENCH_NAME.items()}
    ada = list(csv.DictReader(open(BENCH / "adabrain_v2.csv")))
    inv = {v: k for k, v in BENCH_NAME.items()}
    for r in ada:
        if r["dataset"] == "MACRO":
            crit[f"Ada_{r['protocol']}"] = {inv[b]: float(r[b]) for b in ("BIOT", "EEGPT", "LaBraM", "CBraMod")}
        if r["dataset"] == "TUEV" and r["metric"] == "B-Acc":
            crit["Ada_cross_subject_fullft_TUEV"] = {inv[b]: float(r[b]) for b in ("BIOT", "EEGPT", "LaBraM", "CBraMod")}
    return crit


def objectives():
    import yaml
    y = yaml.safe_load((ROOT / "configs" / "roster.yaml").read_text())
    return {m["name"]: m.get("objective", "") for m in y["models"]}
