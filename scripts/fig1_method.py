"""Figure 1 of the paper: the eta method on real EEG.

a: state family - one window's spectrum moved toward the subject's own other state (vepiset).
b: event family - a real averaged IED from another patient inserted at 1x and 4x natural amplitude.
c: where family - the same IED and its reflection through the vertex (topography at the peak).
d: the ABX comparison and its control variate (schematic).
e: a psychometric function (REVE, event family) with its random-init twin and spike features.
Output: results/figures/fig1_method.pdf/.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import welch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eegness import DATA  # noqa: E402
from eegness.montage import CH_NAMES_1020  # noqa: E402

S1, S2, S3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, MUTE = "#191919", "#666666", "#e7e7e7", "#b5b5b5"
BANKS = DATA / "eta_banks"
FS = 200


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTE)
    ax.tick_params(colors=INK2, labelsize=6.5, length=2)


def main():
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7.5, "text.color": INK, "axes.labelcolor": INK2,
                         "axes.titlesize": 8, "axes.titleweight": "bold", "axes.titlelocation": "left"})
    fig = plt.figure(figsize=(7.2, 4.9))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15], width_ratios=[1, 1, 0.55, 0.55], hspace=0.55, wspace=0.6,
                          left=0.07, right=0.98, top=0.93, bottom=0.1)

    # ---- a: state morph (vepiset, wake -> sleep), O1 spectrum
    st = np.load(BANKS / "state_A.npz")
    o1 = CH_NAMES_1020.index("O1")
    wake = np.nonzero(st["M_state"] == 0)[0]
    f, P3 = welch(st["V_x3"][wake, o1], fs=FS, nperseg=400)
    _, Pm = welch(st["V_m6"][wake, o1], fs=FS, nperseg=400)
    band = (f >= 8) & (f <= 12)
    i = wake[int(np.argmax(np.abs(np.log(Pm[:, band].mean(1)) - np.log(P3[:, band].mean(1)))))]
    ax = fig.add_subplot(gs[0, 0])
    keep = (f > 0.5) & (f <= 30)
    for key, lab, col, lw in (("x3", r"$B_0$ (wake)", INK2, 1.2), ("m2", r"$\lambda=0.25$", "#9cc3f0", 1.0),
                              ("m4", r"$\lambda=0.5$", "#5f9fe8", 1.0), ("m6", r"$\lambda=1$", S1, 1.2)):
        fk, Pk = welch(st[f"V_{key}"][i, o1], fs=FS, nperseg=400)
        ax.semilogy(fk[keep], Pk[keep], color=col, lw=lw, label=lab)
    fk, Pr = welch(st["V_xr"][i, o1], fs=FS, nperseg=400)
    ax.semilogy(fk[keep], Pr[keep], color=S2, lw=1.0, ls="--", label="real sleep window")
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel(r"power, O1 ($\mu$V$^2$/Hz)")
    ax.set_title("a  state: spectrum moved by $\\lambda$", fontsize=7.6)
    ax.legend(frameon=False, fontsize=5.6, loc="upper right", handlelength=1.4)
    style(ax)

    # ---- b: event (real IED inserted at its natural SNR)
    ev = np.load(BANKS / "event_A.npz")
    j1, j4 = 4, 8                                    # alpha = 1 and alpha = 4 on the 9-level ladder
    a = int(np.argsort(ev["M_snr_nat"])[len(ev["M_snr_nat"]) // 2])
    pk = int(ev["M_pk3"][a])
    d = ev[f"V_e3_{j4}"][a] - ev["V_b3"][a]
    ch = int(np.argmax(np.abs(d[:, pk])))
    t = np.arange(max(0, pk - 300), min(2000, pk + 300))
    ax = fig.add_subplot(gs[0, 1])
    off = 0
    for key, lab, col in (("V_b3", r"$B_0$ (clean)", INK2), (f"V_e3_{j1}", r"$\alpha=1$ (natural)", S1),
                          (f"V_e3_{j4}", r"$\alpha=4$", S2)):
        y = ev[key][a, ch, t]
        ax.plot((t - pk) / FS, y - off, color=col, lw=0.8)
        ax.text(1.5, float(np.max(y[-90:])) - off + 3, lab, fontsize=5.8, color=col, va="bottom", ha="right")
        off += 1.25 * (np.ptp(ev[f"V_e3_{j4}"][a, ch, t]) * 0.55)
    ax.set_xlabel("time from IED peak (s)")
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-1.55, 1.5)
    ax.set_title(f"b  event: real IED, channel {CH_NAMES_1020[ch]}", fontsize=7.6)
    style(ax)
    ax.spines["left"].set_visible(False)

    # ---- c: where (topography of the inserted IED and its reflection)
    import mne
    mne.set_log_level("ERROR")
    info = mne.create_info(list(CH_NAMES_1020), FS, "eeg")
    info.set_montage("standard_1020")
    e = (ev[f"V_e3_{j4}"][a] - ev["V_b3"][a])[:, pk]
    w = (ev[f"V_w3_{j4}"][a] - ev["V_b3"][a])[:, pk]
    vmax = float(np.abs(np.r_[e, w]).max())
    for k, (vals, lab) in enumerate(((e, "IED"), (w, "reflected"))):
        ax = fig.add_subplot(gs[0, 2 + k])
        mne.viz.plot_topomap(vals, info, axes=ax, show=False, cmap="RdBu_r", vlim=(-vmax, vmax), contours=0,
                             sensors=True, outlines="head")
        ax.set_title(lab, fontsize=6.8, loc="center", fontweight="normal", color=INK2)
    fig.text(0.735, 0.935, "c  where: reflected through Cz", fontsize=7.6, fontweight="bold", va="bottom")

    # ---- d: the ABX comparison (schematic)
    ax = fig.add_subplot(gs[1, 0:2])
    X, A, B0 = np.array([0.0, 0.0]), np.array([0.55, 0.42]), np.array([0.72, -0.25])
    path = [B0 + s * np.array([0.55, -0.32]) for s in np.linspace(0, 1, 5)]
    r = np.linalg.norm(A - X)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(X[0] + r * np.cos(th), X[1] + r * np.sin(th), color=MUTE, lw=0.8, ls=":")
    ax.plot(*zip(X, A), color=S1, lw=1.1)
    ax.plot(*zip(X, path[-1]), color=S2, lw=1.1)
    ax.plot(*zip(X, B0), color=INK2, lw=0.8, ls="--")
    for k, p in enumerate(path[1:]):
        ax.scatter(*p, s=14, color=S2, alpha=0.35 + 0.16 * k, zorder=3, linewidths=0)
    ax.scatter(*X, s=34, color=INK, zorder=4)
    ax.scatter(*A, s=34, color=S1, zorder=4)
    ax.scatter(*B0, s=34, color="white", edgecolor=INK2, zorder=4, linewidths=1)
    ax.text(*(X + [-0.05, -0.12]), "X", fontsize=8, ha="right")
    ax.text(*(A + [0.04, 0.03]), "A", fontsize=8, color=S1)
    ax.text(*(B0 + [-0.03, 0.08]), r"$B_0$", fontsize=8, color=INK2, ha="right")
    ax.text(*(path[-1] + [0.04, -0.02]), r"$B_\delta$", fontsize=8, color=S2)
    ax.annotate("", xy=path[-1] + [-0.03, 0.02], xytext=B0 + [0.03, -0.02],
                arrowprops=dict(arrowstyle="-|>", color=S2, lw=0.8))
    ax.text(1.62, 0.62, "X, A: independent windows,\nsame patient, same meaning", fontsize=6.0, color=INK2, va="top")
    ax.text(1.62, 0.30, r"$B_\delta$: third window, one meaning" "\n" r"changed by $\delta$ (natural units)",
            fontsize=6.0, color=INK2, va="top")
    ax.text(1.62, -0.02, r"$B_0$: same window, unchanged", fontsize=6.0, color=INK2, va="top")
    ax.text(1.62, -0.26, r"$\hat P(\delta)=\frac{1}{2}+\mathrm{mean}\,[\mathrm{ABX}(B_\delta)-\mathrm{ABX}(B_0)]$",
            fontsize=6.3, color=INK, va="top")
    ax.text(1.62, -0.50, r"$\mathrm{ABX}(B)=\mathbb{1}[d(X,A)<d(X,B)]$" "\n" r"Euclidean, in the model's own space",
            fontsize=5.8, color=INK2, va="top")
    ax.set_xlim(-0.75, 3.85)
    ax.set_ylim(-0.85, 0.75)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("d  ABX comparison in the embedding, with its control variate", fontsize=7.6)

    # ---- e: psychometric function
    S = json.loads((ROOT / "results" / "eta" / "scores.json").read_text())
    lad = np.array(S["ladders"]["event"])
    E = S["encoders"]
    ax = fig.add_subplot(gs[1, 2:4])
    Pr = np.array(E["fm_reve"]["P"]["event"])
    ax.fill_between(lad, 0.5, Pr, color=S1, alpha=0.13, lw=0)
    ax.plot(lad, Pr, color=S1, lw=1.4, marker="o", ms=2.6, label="REVE")
    ax.plot(lad, E["fm_reve_ri0"]["P"]["event"], color=S1, lw=0.9, ls="--", label="REVE, random init")
    ax.plot(lad, E["ref_spike"]["P"]["event"], color=S2, lw=1.1, marker="o", ms=2.2, label="spike features")
    ax.axhline(0.5, color=MUTE, lw=0.7)
    ax.axhline(0.75, color=MUTE, lw=0.6, ls=":")
    a75 = E["fm_reve"]["threshold"]["event"]
    if a75 and np.isfinite(a75):
        ax.axvline(a75, color=S1, lw=0.6, ls=":")
        ax.text(a75 * 0.93, 0.405, r"$\alpha_{75}$" f" = {a75:.1f}", fontsize=6, color=S1, ha="right")
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
    ax.set_ylim(0.38, 1.0)
    ax.set_xlabel(r"IED amplitude $\alpha$ (× natural)")
    ax.set_ylabel(r"$\hat P_{\mathrm{event}}(\alpha)$")
    ax.text(0.27, 0.93, r"$\eta_{\mathrm{event}}=\overline{2\hat P-1}$" f" = {E['fm_reve']['families']['event']:.2f}",
            fontsize=6.5, color=S1)
    ax.legend(frameon=False, fontsize=5.8, loc="center left", bbox_to_anchor=(0.0, 0.62))
    ax.set_title("e  psychometric function", fontsize=7.6)
    style(ax)
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "results" / "figures" / f"fig1_method.{ext}", dpi=300)
    print("saved")


if __name__ == "__main__":
    main()
