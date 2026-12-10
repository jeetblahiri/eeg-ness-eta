"""Figure S1: eta under embedding noise (exploratory sweep, results/eta_v3/noise_theory.json).
a: fraction of eta kept vs noise sd (V4's unit: sd x RMS spread / sqrt(D)); b: kept fraction at V4's
sd = 1 vs embedding dimension D; c: the same curves against sd x (256 / D)^(1/4), the rescaling the
large-noise limit predicts (Proposition 4). Output: results/figures/figS1_noise.pdf/.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, INK2, GRID, MUTE = "#191919", "#666666", "#e7e7e7", "#b5b5b5"
BINS = [(0, 150, "D ≤ 133", "#9cc3f0"), (150, 300, "D = 200–256", "#5f9fe8"),
        (300, 1000, "D = 512–855", "#257de0"), (1000, 1e9, "D = 2048–4096", "#123f7a")]
NAMES = {"fm_brainomni": "BrainOmni", "fm_eegpt": "EEGPT", "fm_signaljepa": "S-JEPA"}


def colour(D):
    return next(c for lo, hi, _, c in BINS if lo <= D < hi)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTE)
    ax.tick_params(colors=INK2, labelsize=6.5, length=2)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def main():
    R = json.loads((ROOT / "results" / "eta_v3" / "noise_theory.json").read_text())
    E, sds = R["encoders"], np.array(R["sds"])
    es = sorted((e for e in E if E[e]["eta0"] > 0.05), key=lambda e: E[e]["D"])
    kept = {e: np.array([E[e]["eta"][str(s)] for s in sds]) / E[e]["eta0"] for e in es}
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 7.5, "text.color": INK, "axes.labelcolor": INK2})
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5), gridspec_kw={"wspace": 0.42, "left": 0.07, "right": 0.99,
                                                                     "top": 0.86, "bottom": 0.2})
    for ax, scaled in ((axs[0], False), (axs[2], True)):
        style(ax)
        for e in es:
            x = sds * (256 / E[e]["D"]) ** 0.25 if scaled else sds
            ax.plot(x, kept[e], color=colour(E[e]["D"]), lw=1.1, alpha=0.9, solid_capstyle="round")
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_xscale("log", base=2)
        ax.set_ylim(-0.25, 1.25)
        ax.set_ylabel(r"fraction of $\eta$ kept, $\eta(\mathrm{sd})/\eta(0)$")
    axs[0].axvline(1, color=INK2, lw=0.6, ls=":")
    axs[0].text(1.08, 1.17, "V4 setting", color=INK2, fontsize=6.3)
    axs[0].set_xlabel("noise sd (× RMS spread / √D)")
    axs[2].set_xlabel("rescaled noise, sd × (256 / D)$^{1/4}$")
    for lo, hi, lab, c in BINS:
        axs[0].plot([], [], color=c, lw=1.6, label=lab)
    axs[0].legend(frameon=False, fontsize=6.2, loc="lower left", handlelength=1.4, borderaxespad=0.2)

    ax = axs[1]
    style(ax)
    D = np.array([E[e]["D"] for e in es], float)
    k1 = np.array([kept[e][list(sds).index(1.0)] for e in es])
    ax.scatter(D, k1, s=22, c=[colour(d) for d in D], edgecolor="white", linewidth=0.8, zorder=3)
    for e, d, k in zip(es, D, k1):
        if e in NAMES:
            ax.annotate(NAMES[e], (d, k), xytext=(-6, 0) if e == "fm_brainomni" else (6, -1), textcoords="offset points",
                        ha="right" if e == "fm_brainomni" else "left", va="center", fontsize=6.3, color=INK2)
    rho, p = spearmanr(D, k1)
    ax.text(0.97, 0.05, f"Spearman ρ = {rho:.2f}\np = {p:.4f}, n = {len(es)}", transform=ax.transAxes, ha="right", fontsize=6.5, color=INK)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("embedding dimension D")
    ax.set_ylabel(r"fraction kept at sd = 1")
    for a, t in zip(axs, ("a  wide noise sweep", "b  dimension protects η", "c  D$^{1/4}$ rescaling")):
        a.set_title(t, loc="left", fontsize=8, fontweight="bold", color=INK)
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "results" / "figures" / f"figS1_noise.{ext}", dpi=300)
    print("saved", rho, p)


if __name__ == "__main__":
    main()
