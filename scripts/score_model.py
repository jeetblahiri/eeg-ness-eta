"""Score one EEG encoder with eta, without the study pipeline.

    python scripts/score_model.py labram                          # a model from the paper, by name ...
    python scripts/score_model.py braindecode/labram-pretrained   # ... or by Hugging Face id
    python scripts/score_model.py mypackage.models:MyEncoder      # your own encoder
    python scripts/score_model.py mypackage.feats:features --no-twin --json results/mine.json

A `module:callable` may name an encoder object (with encode(x, ch_names, fs) -> {"mean": [B, D]}),
a class that builds one with no arguments, or a feature function f(x) -> [B, D]; x is [B, 19, 2000]
in µV at 200 Hz (see eegness/scoring.py). The module is imported from the current folder or the
Python path.

Prints eta, the three family scores, delta_75 per family and 95% bootstrap CIs. When the
architecture can be re-initialised it also scores the random-init twin and prints delta eta
(pretrained minus twin) with its paired CI. That covers the models in the paper, an encoder with a
random_init(seed) method returning the twin, and an encoder whose torch parameters all belong to
modules with reset_parameters().
"""
from __future__ import annotations

import argparse
import copy
import importlib
import inspect
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, os.getcwd())

from eegness import scoring  # noqa: E402


def roster_key(model: str) -> str | None:
    from eegness.encoders.fm import ROSTER
    if model in ROSTER:
        return model
    return next((k for k, s in ROSTER.items() if s.repo.lower() == model.lower()), None)


def load_callable(path: str):
    mod, _, attr = path.partition(":")
    obj = importlib.import_module(mod)
    for a in attr.split("."):
        obj = getattr(obj, a)
    if inspect.isclass(obj):
        obj = obj()
    return scoring.as_encoder(obj, name=attr)


def _reset(module):
    return next((getattr(module, a) for a in ("reset_parameters", "_reset_parameters")
                 if callable(getattr(module, a, None))), None)


def torch_twin(enc, seed: int):
    """(factory, None): the factory returns a deep copy of enc with every torch parameter
    re-initialised by its own module's reset_parameters(); (None, reason) if some parameter has
    no such module."""
    try:
        import torch
    except ImportError:
        return None, "no torch modules found and no random_init(seed) method"
    find = lambda e: [e] if isinstance(e, torch.nn.Module) else \
        [v for v in getattr(e, "__dict__", {}).values() if isinstance(v, torch.nn.Module)]
    mods = find(enc)
    if not mods:
        return None, "no torch modules found and no random_init(seed) method"
    covered = {id(p) for m in mods for sub in m.modules() if _reset(sub) for p in sub.parameters(recurse=False)}
    left = [n for m in mods for n, p in m.named_parameters() if id(p) not in covered]
    if left:
        return None, (f"{len(left)} parameter tensor(s), e.g. {left[0]}, belong to no module with "
                      "reset_parameters(); add a random_init(seed) method")

    def make():
        twin = copy.deepcopy(enc)
        torch.manual_seed(seed)
        for m in find(twin):
            for sub in m.modules():
                if _reset(sub):
                    _reset(sub)()
        return twin
    return make, None


def build(model: str, device: str | None, seed: int):
    """(encoder, twin factory or None, reason if no twin)."""
    key = roster_key(model)
    if key is not None:
        from eegness.encoders.fm import ROSTER, FMEncoder
        ref = None
        if ROSTER[key].scale == "bank_maxabs":          # the paper's fixed input scale (scripts/embed.py)
            from embed import ref_maxabs
            ref = ref_maxabs()
        enc = FMEncoder(key, pretrained=True, device=device, ref_maxabs=ref)
        return enc, (lambda: FMEncoder(key, pretrained=False, seed=seed, device=device, ref_maxabs=ref)), None
    if ":" not in model:
        from eegness.encoders.fm import ROSTER
        sys.exit(f"unknown model {model!r}: give one of {', '.join(ROSTER)} (or its Hugging Face id), "
                 "or module:callable")
    enc = load_callable(model)
    if callable(getattr(enc, "random_init", None)):
        return enc, (lambda: enc.random_init(seed)), None
    make, why = torch_twin(enc, seed)
    return enc, make, why


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("model", help="a model in the paper (name or Hugging Face id), or module:callable")
    ap.add_argument("--no-twin", action="store_true", help="skip the random-init twin")
    ap.add_argument("--twin-seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--boot-seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default=None, help="torch device for the models in the paper (default: mps if available, else cpu)")
    ap.add_argument("--json", type=Path, default=None, help="also write the results here")
    args = ap.parse_args()

    enc, make_twin, why = build(args.model, args.device, args.twin_seed)
    banks = scoring.load_banks()
    kw = dict(banks=banks, n_boot=args.n_boot, seed=args.boot_seed, batch=args.batch)
    pre = scoring.score_encoder(enc, name=args.model, **kw)
    print(pre, flush=True)
    out = {"model": args.model, "pretrained": pre.as_dict()}
    if args.no_twin:
        pass
    elif make_twin is None:
        print(f"twin: not scored ({why})")
    else:
        del enc
        twin = scoring.score_encoder(make_twin(), name=f"{args.model} (random-init twin, seed {args.twin_seed})", **kw)
        d, c = scoring.delta(pre, twin)
        print(twin)
        print(f"delta eta {d:+.3f}  [{c[0]:+.3f}, {c[1]:+.3f}]  (pretrained minus twin, paired bootstrap)")
        out |= {"twin": twin.as_dict(), "delta_eta": {"delta": d, "ci": c}}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
