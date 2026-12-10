"""Download the official open checkpoints (safetensors + config only; no pickles).

Every repo is public and ungated on the Hugging Face Hub; files land in the standard HF cache.
The list is the roster (configs/roster.yaml); sizes are printed so the download is auditable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROSTER = {
    "bendr": ("braindecode/braindecode-bendr", ["config.json", "model.safetensors"]),
    "biot": ("braindecode/biot-pretrained-six-datasets-18chs", ["config.json", "model.safetensors"]),
    "labram": ("braindecode/labram-pretrained", ["config.json", "model.safetensors"]),
    "eegpt": ("braindecode/eegpt-pretrained", ["config.json", "model.safetensors"]),
    "signaljepa": ("braindecode/signal-jepa", ["config.json", "model.safetensors"]),
    "cbramod": ("braindecode/cbramod-pretrained", ["config.json", "model.safetensors"]),
    "codebrain": ("braindecode/codebrain-pretrained", ["config.json", "model.safetensors"]),
    "reve": ("brain-bzh/reve-base", ["config.json", "model.safetensors"]),
    "luna": ("PulpBio/LUNA", ["config.json", "LUNA_base.safetensors"]),
    "brainomni": ("braindecode/brainomni-tiny-pretrained", ["config.json", "model.safetensors"]),
    "eegdino": ("braindecode/eegdino-small-pretrained", ["config.json", "model.safetensors"]),
    "steegformer": ("braindecode/STEEGFormer-small", ["config.json", "model.safetensors"]),
    "neurorvq": ("braindecode/neurorvq-eeg-pretrained", ["config.json", "model.safetensors"]),
    "zuna": ("braindecode/ZUNA", ["config.json", "model.safetensors"]),
    "epint": ("braindecode/epint-pretrained", ["config.json", "model.safetensors"]),
    "pratibha2": ("braindecode/pratibha2-pretrained", ["config.json", "model.safetensors"]),
    "axon": ("MannasAI/axon-eeg", ["config.json", "model.safetensors"]),
}

if __name__ == "__main__":
    api = HfApi()
    want = sys.argv[1:] or list(ROSTER)
    log = {}
    for name in want:
        repo, files = ROSTER[name]
        info = api.model_info(repo, files_metadata=True)
        sizes = {s.rfilename: s.size for s in info.siblings if s.rfilename in files}
        path = snapshot_download(repo, allow_patterns=files)
        log[name] = {"repo": repo, "commit": info.sha, "files": sizes, "MB": round(sum(sizes.values()) / 1e6, 1),
                     "path": path}
        print(f"{name:12s} {repo:48s} {log[name]['MB']:8.1f} MB  {info.sha[:8]}", flush=True)
    out = Path(__file__).resolve().parents[1] / "results" / "checkpoints.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    prev = json.loads(out.read_text()) if out.exists() else {}
    prev.update(log)
    out.write_text(json.dumps(prev, indent=1))
    print("total MB", round(sum(v["MB"] for v in log.values()), 1))
