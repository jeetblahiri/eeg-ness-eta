"""Embed the Study 2 banks (eegness/ext2.py; STUDY2_PREREG.md) with the Study 1 references and FMs.

    python scripts/embed_s2.py --banks lemon_state lemon_nat      # LEMON only
    python scripts/embed_s2.py                                    # everything

Same encoders, encoder protocol and input scaling (Study 1's fixed ref_maxabs) as Study 1.
References with fitted parts are refitted on each Study 2 bank's own unmanipulated windows, as in
Study 1. Output: results/study2/emb_<bank>/<encoder>.npz (reruns skip existing files).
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
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from embed_v3 import ORDER, embed, ref_maxabs, save  # noqa: E402

OUT = ROOT / "results" / "study2"


def main():
    from eegness import ext2
    from eegness.encoders.fm import FMEncoder
    from eegness.refs3 import make_refs3

    ap = argparse.ArgumentParser()
    ap.add_argument("--banks", nargs="*", default=list(ext2.BANKS2))
    ap.add_argument("--models", nargs="*", default=[m for m in ORDER if m != "zuna"])
    ap.add_argument("--arms", nargs="*", default=["pre", "ri0"])
    ap.add_argument("--no-refs", action="store_true")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    t0 = time.time()
    scale = ref_maxabs()
    banks = {b: ext2.make_bank2(b) for b in args.banks}
    for b, bank in banks.items():
        out = OUT / f"emb_{b}"
        out.mkdir(parents=True, exist_ok=True)
        if not (out / "meta.npz").exists():
            np.savez(out / "meta.npz", **bank.meta())
        print(f"bank {b}: N={len(bank.get(bank.keys[0]))} x {len(bank.keys)} keys", flush=True)
        if not args.no_refs:
            for name, enc in make_refs3(bank.fs, bank.unmanipulated()).items():
                f = out / f"ref_{name}.npz"
                if f.exists():
                    continue
                t = time.time()
                E = embed(enc, bank, args.batch)
                save(f, E, {"encoder": name, "kind": "reference"})
                print(f"  ref {name:18s} dim={E[bank.keys[0]].shape[1]:6d} {time.time() - t:6.0f}s", flush=True)
    runs = [("pre", 0)] * ("pre" in args.arms) + [("ri0", 0)] * ("ri0" in args.arms)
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
                    print(f"  fm  {name:16s} {b:12s} dim={E[banks[b].keys[0]].shape[1]:6d} "
                          f"{time.time() - tb:6.0f}s{'  NONFINITE ' + str(bad) if bad else ''}", flush=True)
                del enc
            except Exception as e:
                print(f"  fm  {name:16s} FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
            print(f"  -- {name} total {time.time() - t:.0f}s", flush=True)
    print(f"DONE embed_s2 in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
