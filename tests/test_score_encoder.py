"""score_encoder end to end on toy signal banks: no real data needed."""
import numpy as np
import pytest

from eegness import abx, abxbanks, score_encoder, scoring
from eegness.montage import CH_NAMES_1020

FS, T = 200.0, 400


class ToyBank:
    """A bank with the interface of eegness/abxbanks.py (.keys, .get, .meta(), .ch_names, .fs)."""
    ch_names, fs = list(CH_NAMES_1020), FS

    def __init__(self, V, meta):
        self.V, self._meta, self.keys = V, meta, list(V)

    def get(self, key):
        return self.V[key]

    def meta(self):
        return self._meta


def toy_banks(N=48, seed=0):
    """Windows are white noise with per-anchor channel gains. The state change adds a 10 Hz rhythm
    on every channel; the event adds a spike at Fp1; where moves that spike to its reflection (O2)."""
    rng = np.random.default_rng(seed)
    t = np.arange(T) / FS
    alpha_rhythm = np.sin(2 * np.pi * 10 * t)
    spike = np.zeros(T)
    spike[T // 2 - 5:T // 2 + 5] = np.hanning(10)
    fp1, o2 = CH_NAMES_1020.index("Fp1"), int(abxbanks.REFLECT_PERM[CH_NAMES_1020.index("Fp1")])

    def windows(n):
        gain = 10 + 5 * rng.random((n, len(CH_NAMES_1020), 1))
        return lambda: (gain * rng.standard_normal((n, len(CH_NAMES_1020), T))).astype(np.float32)

    def state_bank(n, subjects):
        draw = windows(n)
        V = {"x1": draw(), "x2": draw(), "x3": draw()}
        for j, lam in enumerate(abx.LADDERS["state"]):
            V[f"m{j}"] = V["x3"] + np.float32(12 * lam) * alpha_rhythm.astype(np.float32)
        V["xr"] = draw() + np.float32(12) * alpha_rhythm.astype(np.float32)
        return ToyBank(V, {"subject": subjects, "state": np.zeros(n, int)})

    def event_bank(n, offset):
        draw = windows(n)
        V = {f"b{i}": draw() for i in (1, 2, 3)}
        for j, a in enumerate(abx.LADDERS["event"]):
            for i in (1, 2, 3):
                e = V[f"b{i}"].copy()
                e[:, fp1] += np.float32(60 * a) * spike.astype(np.float32)
                V[f"e{i}_{j}"] = e
            w = V["b3"].copy()
            w[:, o2] += np.float32(60 * a) * spike.astype(np.float32)
            V[f"w3_{j}"] = w
        return ToyBank(V, {"src": offset + np.arange(n) % 4, "tgt": offset + 4 + (np.arange(n) // 4) % 3})

    h = N // 2
    return {"state_A": state_bank(h, np.arange(h) % 6), "state_B": state_bank(h, 6 + np.arange(h) % 6),
            "event_A": event_bank(h, 0), "event_B": event_bank(h, 10),
            "mmi_state": state_bank(N, np.arange(N) % 8)}


def log_power(x):
    return np.log(np.var(x, axis=-1) + 1e-6)


def test_score_encoder_on_a_feature_function():
    r = score_encoder(log_power, banks=toy_banks(), n_boot=100)
    assert r.name == "log_power" and r.eta > 0.3
    assert set(r.families) == set(abx.FAMILIES) and all(v > 0.3 for v in r.families.values())
    assert all(len(r.P[f]) == len(abx.LADDERS[f]) for f in abx.FAMILIES)
    assert all(abx.LADDERS[f][0] <= r.delta75[f] <= abx.LADDERS[f][-1] for f in abx.FAMILIES)
    for k in ("eta",) + abx.FAMILIES + ("vig", "rea"):
        lo, hi = r.ci[k]
        assert lo <= (r.eta if k == "eta" else r.families.get(k, r.contrasts.get(k))) <= hi
    assert "eta" in str(r) and r.as_dict()["delta75"] == r.delta75


def test_blind_encoders_score_zero():
    banks = toy_banks()
    const = score_encoder(lambda x: np.ones((len(x), 4)), banks=banks, n_boot=50)
    assert const.eta == 0.0 and all(v == 0.0 for v in const.families.values())
    # total power over all channels cannot tell where the spike is
    total = score_encoder(lambda x: np.log(np.var(x, axis=-1).mean(1, keepdims=True)), banks=banks, n_boot=0)
    assert total.families["event"] > 0.2 and abs(total.families["where"]) < 0.1


def test_encoder_interface_and_pairing():
    banks = toy_banks()
    seen = {}

    class Toy:
        name = "toy"

        def encode(self, x, ch_names, fs):
            seen.update(ch_names=list(ch_names), fs=fs, shape=x.shape)
            return {"mean": log_power(x), "max": np.zeros((len(x), 2))}

    r = score_encoder(Toy(), banks=banks, n_boot=100)
    assert seen["ch_names"] == list(CH_NAMES_1020) and seen["fs"] == FS and seen["shape"][1:] == (19, T)
    # the same embeddings scored directly agree with the one-call result
    E = scoring.embed_banks(Toy(), banks)
    s = abx.score(*scoring.pool(E, banks), n_boot=100)
    assert s.eta == r.eta and np.array_equal(s.boot["eta"], r.boot["eta"])
    # differences are paired: an encoder against itself is exactly zero
    f = score_encoder(log_power, banks=banks, n_boot=100)
    assert scoring.delta(r, f) == (0.0, [0.0, 0.0])
    with pytest.raises(ValueError):
        scoring.delta(r, score_encoder(log_power, banks=banks, n_boot=100, seed=1))
