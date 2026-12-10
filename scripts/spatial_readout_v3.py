"""EXPLORATORY diagnostic (not pre-registered; ETA_V3_RESULTS.md): is the near-zero eta_where of
the FMs a property of the models, or of the standard read-out, which mean-pools over all tokens
(channels x time patches)?

For models whose token grid is indexed by channel, a spatial read-out keeps the channels apart:
tokens [B, C, P, d] -> mean over time patches P -> concatenated over channels -> [B, C*d].
The two event banks are embedded with it and scored on the event and where families
(Euclidean distance, as for eta). Each model's own standard embedding stays the primary measure.

    python scripts/spatial_readout_v3.py   -> ~/eeg_data/eta3_spatial/emb_<bank>/<name>.npz,
                                              results/eta_v3/spatial_readout.json
"""
from __future__ import annotations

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
import torch  # noqa: E402

from eegness import bank3, eta3, io3  # noqa: E402
from eegness.encoders.fm import FMEncoder  # noqa: E402
from eegness.montage import CH_NAMES_1020  # noqa: E402
from embed_v3 import ref_maxabs  # noqa: E402

DIR = Path.home() / "eeg_data" / "eta3_spatial"
MODELS = {"labram": "tokens", "cbramod": "tokens", "reve": "tokens", "pratibha2": "tokens", "axon": "tokens",
          "codebrain": "features", "biot": "tokens"}          # each a [B, C, P, d] tensor
BANKS = ("event_A", "event_B")


class SpatialFM(FMEncoder):
    key = "tokens"

    def _forward(self, xb):
        with torch.no_grad():
            t = torch.as_tensor(xb, dtype=torch.float32, device=self.device)
            kw = {"ch_names": [c.upper() for c in CH_NAMES_1020]} if self.spec.fwd_ch_names else {}
            g = self.model(t, return_features=True, **kw)[self.key]
            assert g.ndim == 4, g.shape
            return g.mean(2).reshape(g.shape[0], -1).float().cpu().numpy()


def main():
    from eegness.encoders.base import encode_batched
    scale = ref_maxabs()
    banks = {b: bank3.make_bank(b) for b in BANKS}
    res_f = ROOT / "results" / "eta_v3" / "spatial_readout.json"
    res = json.loads(res_f.read_text()) if res_f.exists() else {}
    for m, key in MODELS.items():
        for arm in ("pre", "ri0"):
            name = m if arm == "pre" else f"{m}_ri0"
            files = {b: DIR / f"emb_{b}" / f"{name}.npz" for b in BANKS}
            if not all(f.exists() for f in files.values()):
                t = time.time()
                enc = SpatialFM(m, pretrained=(arm == "pre"), seed=0, ref_maxabs=scale)
                enc.key = key
                for b, bank in banks.items():
                    if files[b].exists():
                        continue
                    files[b].parent.mkdir(parents=True, exist_ok=True)
                    E = {k: encode_batched(enc, bank.get(k), bank.ch_names, bank.fs, batch=32)["mean"].astype(np.float16)
                         for k in bank.keys}
                    np.savez(files[b], **E)
                del enc
                print(f"  embedded {name} spatial read-out in {time.time() - t:.0f}s", flush=True)
            Z = [np.load(files[b]) for b in BANKS]
            Zs = {"event": {k: np.concatenate([z[k] for z in Z], 0).astype(np.float64) for k in Z[0].files}}
            Ms = {"event": {k: np.concatenate([io3.meta(b)[k] for b in BANKS], 0) for k in io3.meta(BANKS[0])}}
            s = eta3.score(Zs, Ms, n_boot=1000, families=("event", "where"))
            std = io3.inputs(f"fm_{name}", "AB")
            s0 = eta3.score({"event": std[0]["event"]}, {"event": std[1]["event"]}, n_boot=0, families=("event", "where"))
            res[name] = {"spatial": {f: s.families[f] for f in ("event", "where")},
                         "spatial_ci": {f: eta3.ci(s.boot[f]) for f in ("event", "where")},
                         "spatial_P_where": s.P["where"], "standard": {f: s0.families[f] for f in ("event", "where")},
                         "dim": int(Zs["event"]["b1"].shape[1])}
            r = res[name]
            print(f"{name:16s} dim {r['dim']:6d}  where: standard {r['standard']['where']:+.3f} -> spatial "
                  f"{r['spatial']['where']:+.3f} [{r['spatial_ci']['where'][0]:+.3f},{r['spatial_ci']['where'][1]:+.3f}]"
                  f" | event: {r['standard']['event']:+.3f} -> {r['spatial']['event']:+.3f}", flush=True)
            res_f.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
