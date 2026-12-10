"""Cut the Addendum A windows (STUDY2_ADDENDUM_A.md, sha in results/study2/ADDENDUM_A_FREEZE.txt)
from TUSZ v2.0.3 dev+eval, where the corpus lives (gpu1x). Needs only numpy and scipy, plus
eegness/montage.py copied next to this file.

    python -I tusz_extract.py <tusz_root>/v2.0.3/edf <out.npz>
    python -I tusz_extract.py --read <file.edf> <out.npz>     # reader check: raw µV of the 19 channels

Output: windows [N, 19, 2000] float32 µV at 200 Hz (CAR), with label (1 ictal, 0 interictal), patient,
event, recording and t0, and the patient exclusions with reasons.
"""
from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from montage import CH_NAMES_1020, canonical, interpolate_missing  # noqa: E402

FS = 200
WIN = 10.0
MIN_SEIZ = 20.0           # seizure events >= 20 s
ICT_OFFSET, ICT_STEP = 5.0, 10.0
ICT_PER_EVENT, PER_PATIENT = 4, 16
INTER_GRID, INTER_GUARD, EDGE = 30.0, 120.0, 5.0
MAX_MISSING = 3


# ------------------------------------------------------------------------------- EDF reader
def read_edf(path: Path):
    """(data [19, T] µV at the file's rate with NaN rows for missing channels, fs, keep mask)."""
    with open(path, "rb") as f:
        h = f.read(256)
        ns = int(h[252:256])
        n_rec = int(h[236:244])
        rec_dur = float(h[244:252])
        hs = f.read(ns * 256)
    def field(off, width):
        base = off * ns
        return [hs[base + i * width: base + (i + 1) * width].decode("latin-1").strip() for i in range(ns)]
    labels = field(0, 16)
    o = 16 + 80 + 8                                           # label, transducer, physical dimension
    pmin = np.array(field(o, 8), float); o += 8
    pmax = np.array(field(o, 8), float); o += 8
    dmin = np.array(field(o, 8), float); o += 8
    dmax = np.array(field(o, 8), float); o += 8
    o += 80                                                   # prefiltering
    nsamp = np.array(field(o, 8), int)
    dims = field(16 + 80, 8)
    rec_len = int(nsamp.sum())
    raw = np.memmap(path, dtype="<i2", mode="r", offset=256 + ns * 256, shape=(n_rec, rec_len))
    starts = np.concatenate([[0], np.cumsum(nsamp)[:-1]])
    want = {c: None for c in CH_NAMES_1020}
    for i, lab in enumerate(labels):
        if not lab.upper().startswith("EEG"):
            continue
        c = canonical(lab)
        if c in want and want[c] is None:
            want[c] = i
    idx = [want[c] for c in CH_NAMES_1020]
    present = [i for i in idx if i is not None]
    fs_set = {nsamp[i] / rec_dur for i in present}
    if len(fs_set) != 1:
        raise ValueError(f"mixed sampling rates {fs_set}")
    fs = fs_set.pop()
    T = n_rec * (nsamp[present[0]] if present else 0)
    out = np.full((19, T), np.nan)
    for r, i in enumerate(idx):
        if i is None:
            continue
        d = np.asarray(raw[:, starts[i]: starts[i] + nsamp[i]], np.float64).reshape(-1)
        g = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
        x = (d - dmin[i]) * g + pmin[i]
        unit = dims[i].lower()
        out[r] = x * (1e3 if unit == "mv" else 1e6 if unit == "v" else 1.0)
    keep = np.array([i is not None for i in idx])
    return out, fs, keep


def process(path: Path):
    """Addendum A §2: 0.5 Hz high-pass, 60 Hz notch, polyphase to 200 Hz, interpolate <=3 missing, CAR."""
    x, fs, keep = read_edf(path)
    if (~keep).sum() > MAX_MISSING:
        return None, int((~keep).sum())
    xk = x[keep]
    sos = butter(4, 0.5, "highpass", fs=fs, output="sos")
    xk = sosfiltfilt(sos, xk, axis=-1)
    b, a = iirnotch(60.0, 30.0, fs=fs)
    xk = filtfilt(b, a, xk, axis=-1)
    fr = Fraction(FS / fs).limit_denominator(1000)
    xk = resample_poly(xk, fr.numerator, fr.denominator, axis=-1)
    full = np.zeros((19, xk.shape[1]))
    full[keep] = xk
    full = interpolate_missing(full, keep)
    full = full - full.mean(0, keepdims=True)
    return full.astype(np.float32), int((~keep).sum())


def ok(w) -> bool:                                            # vepiset._ok (Study 1)
    sd = w.std(-1)
    return bool(sd.min() >= 0.5 and np.abs(w).max() <= 1000.0)


def cut(x, t0):
    i0 = int(round(t0 * FS))
    return x[:, i0: i0 + int(WIN * FS)]


def seizures(csv_bi: Path):
    ev = []
    for line in csv_bi.read_text().splitlines():
        if line.startswith("#") or line.startswith("channel") or not line.strip():
            continue
        p = line.split(",")
        if p[3].strip() == "seiz":
            ev.append((float(p[1]), float(p[2])))
    return sorted(ev)


# ------------------------------------------------------------------------------- main
def main(root: Path, out: Path):
    recs = {}
    for split in ("dev", "eval"):
        for f in sorted((root / split).rglob("*.csv_bi")):
            pid = f.relative_to(root / split).parts[0]
            recs.setdefault(pid, []).append(f)
    W, meta = [], {k: [] for k in ("label", "patient", "pid", "event", "rec", "t0", "n_interp")}
    excl = {}
    pidx = 0
    for pid in sorted(recs):
        files = sorted(recs[pid])
        sz = {f: seizures(f) for f in files}
        long_ev = [(f, on, off) for f in files for on, off in sz[f] if off - on >= MIN_SEIZ]
        if len(long_ev) < 2:
            continue                                         # not an eligible patient (< 2 events >= 20 s)
        use = [f for f in files if any(off - on >= MIN_SEIZ for on, off in sz[f])]
        ict, inter = [], []
        ev_id = 0
        for ri, f in enumerate(use):
            x, nmiss = process(f.with_suffix(".edf"))
            if x is None:
                print(f"  {pid} {f.name}: {nmiss} channels missing, recording excluded", flush=True)
                ev_id += sum(off - on >= MIN_SEIZ for on, off in sz[f])
                continue
            dur = x.shape[1] / FS
            for on, off in sz[f]:
                if off - on < MIN_SEIZ:
                    continue
                k = 0
                t = on + ICT_OFFSET
                while t + WIN <= off and t + WIN <= dur and k < ICT_PER_EVENT:
                    w = cut(x, t)
                    if ok(w):
                        ict.append((w, ev_id, ri, t, nmiss))
                        k += 1
                    t += ICT_STEP
                ev_id += 1
            t = INTER_GRID
            while t + WIN <= dur - EDGE:
                if t >= EDGE and all(t + WIN <= on - INTER_GUARD or t >= off + INTER_GUARD for on, off in sz[f]):
                    w = cut(x, t)
                    if ok(w):
                        inter.append((w, -1, ri, t, nmiss))
                t += INTER_GRID
        ict = ict[:PER_PATIENT]
        if inter:
            sel = sorted(set(np.round(np.linspace(0, len(inter) - 1, min(PER_PATIENT, len(inter)))).astype(int)))
            inter = [inter[i] for i in sel]
        n_events = len({e for _, e, *_ in ict})
        if len(ict) < 4 or n_events < 2 or len(inter) < 4:
            excl[pid] = f"ictal {len(ict)} windows from {n_events} events, interictal {len(inter)}"
            print(f"  {pid}: excluded ({excl[pid]})", flush=True)
            continue
        for lab, rows in ((1, ict), (0, inter)):
            for w, e, ri, t, nm in rows:
                W.append(w)
                meta["label"].append(lab); meta["patient"].append(40000 + pidx); meta["pid"].append(pid)
                meta["event"].append(e); meta["rec"].append(ri); meta["t0"].append(t); meta["n_interp"].append(nm)
        print(f"  {pid} -> {40000 + pidx}: ictal {len(ict)} ({n_events} events), interictal {len(inter)}", flush=True)
        pidx += 1
    np.savez_compressed(out, X=np.stack(W).astype(np.float32), **{k: np.asarray(v) for k, v in meta.items()},
                        excluded=np.asarray([f"{k}\t{v}" for k, v in sorted(excl.items())]))
    print(f"TUSZ_DONE patients {pidx} windows {len(W)} excluded {len(excl)}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--read":
        x, fs, keep = read_edf(Path(sys.argv[2]))
        np.savez(sys.argv[3], x=x, fs=fs, keep=keep)
        print("read", x.shape, fs, keep.sum())
    else:
        main(Path(sys.argv[1]), Path(sys.argv[2]))
