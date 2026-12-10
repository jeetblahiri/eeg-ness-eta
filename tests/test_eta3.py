"""Properties of eta v3 (ETA_V3_SPEC.md §5) on toy embeddings: no real data needed."""
import numpy as np

from eegness import bank3, eta3
from eegness.montage import CH_NAMES_1020


def toy(N=60, D=16, meaning=3.0, seed=0):
    """Toy banks: windows are independent unit-noise realisations around a per-anchor centre; a
    meaning change moves a window along a fixed axis by meaning x level."""
    rng = np.random.default_rng(seed)
    u, v = np.eye(D)[0], np.eye(D)[1]
    c = 3 * rng.standard_normal((N, 1, D))
    draw = lambda: c[:, 0] + rng.standard_normal((N, D))
    st = {"x1": draw(), "x2": draw(), "x3": draw()}
    st["xr"] = draw() + 3 * meaning * u
    for j, lam in enumerate(eta3.LADDERS["state"]):
        st[f"m{j}"] = st["x3"] + meaning * lam * u
    ev = {"b1": draw(), "b2": draw(), "b3": draw()}
    for j, a in enumerate(eta3.LADDERS["event"]):
        for i in (1, 2, 3):
            ev[f"e{i}_{j}"] = ev[f"b{i}"] + meaning * a * u / 4
        ev[f"w3_{j}"] = ev["b3"] + meaning * a * v / 4
    metas = {"vig": {"subject": np.arange(N) % 6}, "rea": {"subject": np.arange(N) % 5},
             "event": {"src": np.arange(N) % 4, "tgt": (np.arange(N) // 4) % 7}}
    return {"vig": st, "rea": {k: x.copy() for k, x in st.items()}, "event": ev}, metas


def test_collapse_scores_zero():
    Zs, M = toy()
    const = {b: {k: np.ones_like(v) for k, v in Z.items()} for b, Z in Zs.items()}
    s = eta3.score(const, M, n_boot=0)
    assert s.eta == 0.0 and all(x == 0.0 for x in s.families.values())


def test_meaning_axis_scores_high_and_noise_scores_low():
    hi = eta3.score(*toy(N=1500, meaning=12.0), n_boot=0).eta
    lo = eta3.score(*toy(N=1500, meaning=0.05), n_boot=0).eta
    assert hi > 0.5 and abs(lo) < 0.05 and hi > lo


def test_chance_is_zero():
    Zs, M = toy()
    rng = np.random.default_rng(5)
    noise = {b: {k: rng.standard_normal(x.shape) for k, x in Z.items()} for b, Z in Zs.items()}
    s = eta3.score(noise, M, n_boot=0)
    assert abs(s.eta) < 0.06


def test_similarity_invariance():
    Zs, M = toy()
    rng = np.random.default_rng(1)
    Q, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    t = rng.standard_normal(16)
    moved = {b: {k: 3.7 * v @ Q + t for k, v in Z.items()} for b, Z in Zs.items()}
    a, b = eta3.score(Zs, M, n_boot=0), eta3.score(moved, M, n_boot=0)
    assert abs(a.eta - b.eta) < 1e-9


def test_noise_never_helps():
    Zs, M = toy(N=1500, meaning=4.0)
    base = eta3.score(Zs, M, n_boot=0).eta
    for sd in (0.1, 0.3, 1.0):
        noisy = {b: eta3.add_noise(Z, sd, seed=3) for b, Z in Zs.items()}
        assert eta3.score(noisy, M, n_boot=0).eta <= base + 0.02


def test_bootstrap_is_paired_and_two_way():
    Zs, M = toy()
    W = eta3.boot_weights(M, 50, seed=0)
    assert W["event"].shape == (50, 60) and W["vig"].shape == (50, 60)
    s1 = eta3.score(Zs, M, n_boot=50, W=W)
    s2 = eta3.score(Zs, M, n_boot=50, W=W)
    assert np.allclose(s1.boot["eta"], s2.boot["eta"])


def test_threshold_and_isotonic():
    lv = eta3.LADDERS["event"]
    P = np.linspace(0.5, 1, len(lv))
    p = eta3.threshold(lv, P)
    assert lv[0] < p < lv[-1]
    assert eta3.threshold(lv, np.full(len(lv), 0.5)) == float("inf")


def test_reflection_is_the_vertex_point_symmetry():
    R = bank3.REFLECT_PERM
    assert np.array_equal(R[R], np.arange(len(R)))
    c = lambda n: CH_NAMES_1020.index(n)
    assert R[c("Fp1")] == c("O2") and R[c("F7")] == c("P8") and R[c("Cz")] == c("Cz") and R[c("T7")] == c("T8")


def test_morph_at_zero_is_identity():
    rng = np.random.default_rng(0)
    ctx = rng.standard_normal((19, bank3.L + 2 * bank3.CTX))
    ctx -= ctx.mean(0, keepdims=True)
    f = np.linspace(0, 100, 201)
    R = rng.standard_normal((19, 201))
    out = bank3.morph(ctx, f, R, [0.0])[0]
    assert np.allclose(out, ctx[:, bank3.CTX:bank3.CTX + bank3.L], atol=1e-9)
