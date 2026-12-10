"""M4: is eta a usable design target?

For each functional pretrained model, a linear head (D -> 64) is trained on the frozen embedding of
one patient half and tested on the other (then the halves swap; results are averaged).

Arms:
    frozen            the embedding itself
    pca64             PCA on the training half's unmanipulated windows
    random_negative   eta's ABX triplets with B replaced by a random window of another anchor
    eta_head          eta's ABX triplets (X, A, B_delta): all families, all ladder levels
    natural_pair      the same loss on the training half's natural windows (same patient and state
                      vs other state; IED vs IED-free; eyes open vs closed)
Loss: mean softplus(margin + d(z_X, z_A) - d(z_X, z_B)), d = cosine distance on the head's output.

POST-HOC arm (declared deviation D1 in the paper; not pre-registered):
    eta_cv_head       maximises the smoothed eta itself: mean over the same triplets of
                      sigmoid((d_XB - d_XA)/t) - sigmoid((d_XB0 - d_XA)/t), d = Euclidean on the
                      head's output (eta's own metric), t = 0.05 x the median X-A distance (detached).
                      Added because the pre-registered loss ignores B0 and is minimised by memorising
                      the third window at sub-threshold levels (training-half eta falls; see results).
                      Its setting was fixed after an 8-setting grid on LaBraM (reported).
Evaluation on the held-out half: eta and the natural criteria R_state, R_IED, R_region.

    python scripts/intervene.py   -> results/eta/e4_intervention.json
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eegness import abxbanks, natural_criteria, abx, embeddings  # noqa: E402

OUT = embeddings.OUT
K, EPOCHS, LR, WD, MARGIN = 64, 300, 1e-3, 1e-2, 0.05
ARMS = ("frozen", "pca64", "random_negative", "eta_head", "natural_pair", "eta_cv_head")
TAU = 0.05
CRITS = ("R_state", "R_vig", "R_rea", "R_IED", "R_region")


def eta_triplets(Zs: dict, rng, random_negative: bool) -> list[tuple]:
    """(bank, X key, A key, B key, B index) for every family, level and order (B_0 not used)."""
    out = []
    for f in abx.FAMILIES:
        for b in abx.FAMILY_BANKS[f]:
            N = len(Zs[b]["x1" if f == "state" else "b1"])
            for trips in abx.triplets(f, len(abx.LADDERS[f])):
                for x, a, bb, _ in trips:
                    idx = np.arange(N)
                    if random_negative:
                        idx = (idx + rng.integers(1, N, N)) % N
                    out.append((b, x, a, bb, idx))
    return out


def natural_triplets(Xv, mv, Xm, mm, half: str, rng, n_max: int = 6000):
    """Index triplets (X, A, B) into the stacked natural windows [vepiset; EEGMMIDB] of one half."""
    pat, lab, st = (np.asarray(mv[k]) for k in ("subject", "label", "state"))
    keep = np.isin(pat, list(natural_criteria.half_patients(half)))
    T = []
    for p in np.unique(pat[keep]):
        neg = np.nonzero((pat == p) & (lab == 0) & (st >= 0))[0]
        for s in (0, 1):
            same, other = neg[st[neg] == s], neg[st[neg] != s]
            for i in same:
                if len(same) > 1 and len(other):
                    T.append((i, rng.choice(same[same != i]), rng.choice(other)))
            pos = np.nonzero((pat == p) & (lab == 1) & (st == s))[0]
            ng = neg[st[neg] == s]
            for i in pos:
                if len(pos) > 1 and len(ng):
                    T.append((i, rng.choice(pos[pos != i]), rng.choice(ng)))
            for i in ng:
                if len(ng) > 1 and len(pos):
                    T.append((i, rng.choice(ng[ng != i]), rng.choice(pos)))
    off = len(Xv)
    sub, sm = np.asarray(mm["subject"]), np.asarray(mm["state"])
    A, B = abxbanks.mmi_halves()
    for s in ({"A": A, "B": B}[half]):
        idx = np.nonzero(sub == s)[0]
        for i in idx:
            same, other = idx[(sm[idx] == sm[i]) & (idx != i)], idx[sm[idx] != sm[i]]
            if len(same) and len(other):
                T.append((off + i, off + rng.choice(same), off + rng.choice(other)))
    T = np.asarray(T)
    if len(T) > n_max:
        T = T[rng.choice(len(T), n_max, replace=False)]
    return T


def standardiser(pool):
    mu, sd = pool.mean(0), pool.std(0) + 1e-8
    return mu, sd


def fit(pool, loss_fn, D, seed=0):
    torch.manual_seed(seed)
    W = torch.nn.Linear(D, K, bias=False)
    opt = torch.optim.AdamW(W.parameters(), lr=LR, weight_decay=WD)
    for _ in range(EPOCHS):
        loss = loss_fn(W)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return W.weight.detach().numpy().T


def cd(A, B):
    return 1.0 - torch.nn.functional.cosine_similarity(A, B, dim=1)


def heads(Zs: dict, nat: tuple, half: str, seed: int = 0) -> dict:
    Xv, mv, Xm, mm = nat
    unm = np.concatenate([Zs[b][k] for b in Zs for k in (("x1", "x2", "x3", "xr") if b != "event" else ("b1", "b2", "b3"))], 0)
    mu, sd = standardiser(unm)
    D = unm.shape[1]
    std = lambda X: (np.asarray(X, np.float64) - mu) / sd
    out = {"frozen": lambda X: np.asarray(X, np.float64)}
    _, _, Vt = np.linalg.svd(std(unm), full_matrices=False)
    V = Vt[:K].T
    out["pca64"] = lambda X: std(X) @ V
    T = {(b, k): torch.tensor(std(v), dtype=torch.float32) for b in Zs for k, v in Zs[b].items()}
    rng = np.random.default_rng(seed)
    for arm, rn in (("eta_head", False), ("random_negative", True)):
        trips = eta_triplets(Zs, rng, rn)
        idx = [torch.tensor(t[4]) for t in trips]

        def loss(W, trips=trips, idx=idx):
            cache = {}
            P = lambda b, k: cache.setdefault((b, k), W(T[(b, k)]))
            return sum(torch.nn.functional.softplus(MARGIN + cd(P(b, x), P(b, a)) - cd(P(b, x), P(b, bb)[ii])).mean()
                       for (b, x, a, bb, _), ii in zip(trips, idx)) / len(trips)
        Wn = fit(None, loss, D, seed)
        out[arm] = (lambda Wn: (lambda X: std(X) @ Wn))(Wn)
    cv = [(b, x, a, bb, b0) for f in abx.FAMILIES for b in abx.FAMILY_BANKS[f]
          for trips in abx.triplets(f, len(abx.LADDERS[f])) for x, a, bb, b0 in trips]

    def cvloss(W):
        cache = {}
        P = lambda b, k: cache.setdefault((b, k), W(T[(b, k)]))
        eu = lambda u, v: (u - v).norm(dim=1)
        dxa = [eu(P(b, x), P(b, a)) for b, x, a, _, _ in cv]
        t = TAU * torch.cat(dxa).median().detach()
        return -sum((torch.sigmoid((eu(P(b, x), P(b, bb)) - d) / t) - torch.sigmoid((eu(P(b, x), P(b, b0)) - d) / t)).mean()
                    for (b, x, a, bb, b0), d in zip(cv, dxa)) / len(cv)
    Wn = fit(None, cvloss, D, seed)
    out["eta_cv_head"] = (lambda Wn: (lambda X: std(X) @ Wn))(Wn)
    Xn = torch.tensor(std(np.concatenate([Xv, Xm], 0)), dtype=torch.float32)
    tr = natural_triplets(Xv, mv, Xm, mm, half, rng)
    ti = [torch.tensor(tr[:, i]) for i in range(3)]

    def nloss(W):
        Z = W(Xn)
        return torch.nn.functional.softplus(MARGIN + cd(Z[ti[0]], Z[ti[1]]) - cd(Z[ti[0]], Z[ti[2]])).mean()
    Wn = fit(None, nloss, D, seed)
    out["natural_pair"] = lambda X: std(X) @ Wn
    return out


def evaluate(f, Zs_te, Ms_te, nat, half_te) -> dict:
    Xv, mv, Xm, mm = nat
    s = abx.score({b: {k: f(v) for k, v in Z.items()} for b, Z in Zs_te.items()}, Ms_te, n_boot=0)
    cv = natural_criteria.vepiset_criteria(f(Xv), mv, half_te, info=False)
    cm = natural_criteria.mmi_criteria(f(Xm), mm, half_te, info=False)
    r = {"eta": s.eta, **{f"eta_{k}": v for k, v in s.families.items()},
         "R_vig": cv["R_vig"], "R_IED": cv["R_IED"], "R_region": cv["R_region"], "R_rea": cm["R_rea"]}
    r["R_state"] = float(np.nanmean([r["R_vig"], r["R_rea"]]))
    return r


def main():
    S = json.loads((OUT / "scores.json").read_text())["encoders"]
    models = [e for e, r in S.items() if r["kind"] == "fm" and r["arm"] == "pre" and r["functional"]]
    res = json.loads((OUT / "e4_intervention.json").read_text())["models"] if (OUT / "e4_intervention.json").exists() else {}
    for e in sorted(models):
        if e in res:
            continue
        nv, nm = embeddings.natural(e), embeddings.natural_mmi(e)
        if nv is None or nm is None:
            continue
        nat = (nv[0].astype(np.float64), nv[1], nm[0].astype(np.float64), nm[1])
        per = {}
        for tr, te in (("A", "B"), ("B", "A")):
            Zs_tr, _ = embeddings.inputs(e, tr)
            Zs_te, Ms_te = embeddings.inputs(e, te)
            H = heads({b: {k: v.astype(np.float64) for k, v in Z.items()} for b, Z in Zs_tr.items()}, nat, tr)
            per[f"{tr}->{te}"] = {arm: evaluate(H[arm], Zs_te, Ms_te, nat, te) for arm in ARMS}
        res[e] = {arm: {k: float(np.mean([per[d][arm][k] for d in per])) for k in per["A->B"][arm]} for arm in ARMS}
        res[e]["_per_direction"] = per
        print(e, {arm: (round(res[e][arm]["eta"], 3), round(res[e][arm]["R_state"], 3), round(res[e][arm]["R_IED"], 3))
                  for arm in ARMS}, flush=True)
        (OUT / "e4_intervention.json").write_text(json.dumps({"models": res}, indent=1, default=float))
    summ = {}
    for crit in ("eta", "R_state", "R_IED", "R_region", "R_vig", "R_rea"):
        for head in ("eta_head", "eta_cv_head"):
            for ctrl in ("frozen", "pca64", "random_negative", "natural_pair"):
                d = [res[m][head][crit] - res[m][ctrl][crit] for m in res]
                summ[f"{crit}: {head} - {ctrl}"] = {"median": float(np.median(d)), "n_up": int(sum(x > 0 for x in d)), "n": len(d)}
        d = [res[m]["natural_pair"][crit] - res[m]["frozen"][crit] for m in res]
        summ[f"{crit}: natural_pair - frozen"] = {"median": float(np.median(d)), "n_up": int(sum(x > 0 for x in d)), "n": len(d)}
    from scipy.stats import binomtest
    for crit in ("R_state", "R_IED"):
        for ctrl, head in (("frozen", "eta_head"), ("random_negative", "eta_head"), ("frozen", "eta_cv_head"),
                           ("random_negative", "eta_cv_head")):
            v = summ[f"{crit}: {head} - {ctrl}"]
            v["p_sign"] = float(binomtest(v["n_up"], v["n"], 0.5, alternative="greater").pvalue) if v["n"] else float("nan")
    (OUT / "e4_intervention.json").write_text(json.dumps({"models": res, "summary": summ,
                                                         "config": {"K": K, "epochs": EPOCHS, "lr": LR, "wd": WD, "margin": MARGIN}},
                                                        indent=1, default=float))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
