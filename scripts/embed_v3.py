"""Embed the eta v3 banks (eegness/bank3.py) with the references and every open EEG foundation model.

    python scripts/embed_v3.py --refs --models          # references only
    python scripts/embed_v3.py --models zuna            # one model, pretrained + random-init twin
    python scripts/embed_v3.py                          # everything except ZUNA (run that separately)

Embeddings -> results/eta_v3/emb_<bank>/<encoder>.npz (one file per encoder and bank; reruns skip
existing files). Input scaling: the 'bank_maxabs' convention uses one fixed constant for every bank,
the 99.9th percentile of |x| over the natural vepiset windows, so a model sees identical input units in every bank.
"""
from __future__ import annotations

import argparse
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

import numpy as np  # noqa: E402

ORDER = ["biot", "labram", "cbramod", "codebrain", "eegdino", "reve", "pratibha2", "axon", "luna", "signaljepa",
         "eegpt", "brainomni", "steegformer", "neurorvq", "bendr", "zuna"]
OUT = ROOT / "results" / "eta_v3"


def ref_maxabs() -> float:
    f = OUT / "ref_maxabs.json"
    if f.exists():
        return float(json.loads(f.read_text())["ref_maxabs"])
    from eegness.vepiset import IEDBank
    v = float(np.quantile(np.abs(IEDBank().get("x0")), 0.999))
    OUT.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"ref_maxabs": v, "source": "99.9th pct |x|, vepiset natural windows (IEDBank)"}))
    return v


def embed(enc, bank, batch: int) -> dict:
    from eegness.encoders.base import encode_batched
    return {k: encode_batched(enc, bank.get(k), bank.ch_names, bank.fs, batch=batch)["mean"].astype(np.float32)
            for k in bank.keys}


def save(path: Path, E: dict, meta: dict):
    np.savez_compressed(path, **E, _meta=json.dumps(meta))


def main():
    from eegness import bank3
    from eegness.encoders.fm import FMEncoder
    from eegness.refs3 import make_refs3

    ap = argparse.ArgumentParser()
    ap.add_argument("--banks", nargs="*", default=list(bank3.BANKS))
    ap.add_argument("--models", nargs="*", default=[m for m in ORDER if m != "zuna"])
    ap.add_argument("--arms", nargs="*", default=["pre", "ri0"])
    ap.add_argument("--refs", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0], help="random-init twin seeds (robustness: 0 1 2)")
    ap.add_argument("--ieds", action="store_true", help="also embed the natural vepiset windows (IEDBank) -> emb_ieds")
    args = ap.parse_args()
    t0 = time.time()
    scale = ref_maxabs()
    banks = {b: bank3.make_bank(b) for b in args.banks}
    if args.ieds:
        from eegness.vepiset import IEDBank
        banks["ieds"] = IEDBank()
    for b, bank in banks.items():
        out = OUT / f"emb_{b}"
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "meta.npz").exists():
            np.savez(out / "meta.npz", **bank.meta())
        print(f"bank {b}: N={len(bank.get(bank.keys[0]))} x {len(bank.keys)} keys", flush=True)
        if args.refs:
            for name, enc in make_refs3(bank.fs, bank.unmanipulated()).items():
                f = out / f"ref_{name}.npz"
                if f.exists():
                    continue
                t = time.time()
                E = embed(enc, bank, args.batch)
                save(f, E, {"encoder": name, "kind": "reference"})
                print(f"  ref {name:18s} dim={E[bank.keys[0]].shape[1]:6d} {time.time() - t:6.0f}s", flush=True)
    runs = [("pre", 0)] * ("pre" in args.arms) + [("ri0", s) for s in args.seeds] * ("ri0" in args.arms)
    for m in args.models:
        for arm, seed in runs:
            name = m if arm == "pre" else f"{m}_ri{seed}"
            todo = [b for b in banks if not (OUT / f"emb_{b}" / f"fm_{name}.npz").exists()]
            if not todo:
                continue
            t = time.time()
            try:
                enc = FMEncoder(m, pretrained=(arm == "pre"), seed=seed, ref_maxabs=scale)
                for b in todo:
                    tb = time.time()
                    E = embed(enc, banks[b], args.batch)
                    bad = {k: int((~np.isfinite(v)).sum()) for k, v in E.items() if not np.isfinite(v).all()}
                    meta = {"encoder": name, "model": m, "arm": arm, "seed": seed, "kind": "fm",
                            "n_params": enc.n_params, "frac_loaded": enc.frac_loaded, "commit": enc.commit,
                            "device": enc.device, "scale": enc.scale, "fs": enc.spec.fs, "chunk_s": enc.chunk_s,
                            "nonfinite": bad}
                    save(OUT / f"emb_{b}" / f"fm_{name}.npz", E, meta)
                    print(f"  fm  {name:16s} {b:10s} dim={E[banks[b].keys[0]].shape[1]:6d} "
                          f"{time.time() - tb:6.0f}s{'  NONFINITE ' + str(bad) if bad else ''}", flush=True)
                del enc
            except Exception as e:
                print(f"  fm  {name:16s} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
            print(f"  -- {name} total {time.time() - t:.0f}s", flush=True)
    print(f"DONE embed_v3 in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
