"""Figure for eta v3 -> results/eta_v3/fig_v3.{png,pdf}

A-C  ABX psychometric functions P(delta) per family: references and pretrained models.
D    exploratory: eta_where with the standard pooled read-out vs a channel-preserving read-out.
E    eta and its three families per model (pretrained with 95% CI; random-init twin open).
E-G  M2: family score on one patient half vs natural-window criterion on the other half.
H    M4: what a linear head trained on eta's triplets does to held-out natural criteria.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "eta_v3"
S1, S2, S3, S4, S5, S6 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, INK2, GRID, AXIS, SURF, MUTE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff", "#b5b5b5"
NICE = {"bendr": "BENDR", "biot": "BIOT", "labram": "LaBraM", "eegpt": "EEGPT", "signaljepa": "S-JEPA",
        "cbramod": "CBraMod", "codebrain": "CodeBrain", "reve": "REVE", "luna": "LUNA", "brainomni": "BrainOmni",
        "eegdino": "EEG-DINO", "steegformer": "ST-EEGFormer", "neurorvq": "NeuroRVQ", "zuna": "ZUNA",
        "pratibha2": "Pratibha2", "axon": "AXON"}
FAM_CRIT = {"state": "R_state", "event": "R_IED", "where": "R_region"}
REFS = [("ref_csd", "CSD band power", S1, "-"), ("ref_spike", "spike features", S2, "-"),
        ("ref_bandpower_global", "global band power", S3, "-"), ("ref_waveform", "raw waveform", INK2, "--")]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=7.5, length=0)
    ax.grid(True, color=GRID, lw=1)
    ax.set_axisbelow(True)


def load(n):
    f = OUT / n
    return json.loads(f.read_text()) if f.exists() else None


def main():
    S = load("scores.json")
    A = load("analysis_v3.json")
    C = load("criteria.json")
    E4 = load("e4_intervention.json")
    lad, enc = S["ladders"], S["encoders"]
    pre = [f"fm_{m}" for m in NICE if f"fm_{m}" in enc]
    func = [e for e in pre if enc[e]["functional"]]
    plt.rcParams.update({"font.family": "sans-serif", "font.size": 8, "text.color": INK, "axes.labelcolor": INK2,
                         "axes.titlecolor": INK, "axes.titlesize": 9})
    fig = plt.figure(figsize=(15, 12.5), facecolor=SURF)
    gs = fig.add_gridspec(3, 4, wspace=0.42, hspace=0.55, left=0.07, right=0.985, top=0.95, bottom=0.08,
                          height_ratios=[1, 1.35, 1])

    # A-C psychometric functions
    xl = {"state": "state step λ (fraction of the subject's own state change)",
          "event": "IED amplitude α (× its natural amplitude)", "where": "IED amplitude α (× natural), B reflected"}
    best = max(func, key=lambda e: enc[e]["eta"]) if func else None
    for k, fam in enumerate(("state", "event", "where")):
        ax = fig.add_subplot(gs[0, k]); style(ax)
        x = np.array(lad[fam])
        for e in func:
            ax.plot(x, enc[e]["P"][fam], color=MUTE, lw=1, zorder=1)
        if best:
            ax.plot(x, enc[best]["P"][fam], color=INK, lw=2, zorder=3, label=f"{NICE[best[3:]]} (highest η)")
        for key, lab, col, ls in REFS:
            ax.plot(x, enc[key]["P"][fam], color=col, lw=2, ls=ls, zorder=2, label=lab)
        ax.axhline(0.5, color=AXIS, lw=1, zorder=1)
        ax.axhline(0.75, color=INK2, lw=1, ls=":", zorder=1)
        ax.set_xscale("log", base=2)
        ax.set_xticks(x[::2]); ax.set_xticklabels([f"{v:.3g}" for v in x[::2]])
        ax.set_ylim(0.35, 1.0); ax.set_xlabel(xl[fam])
        ax.set_ylabel("ABX: P(X nearer A than B)")
        ax.set_title(f"{'ABC'[k]}  {fam}", loc="left")
        if k == 0:
            ax.legend(frameon=False, fontsize=6.8, loc="upper left")
        ax.text(0.99, 0.02, "grey: other functional pretrained FMs\nchance = 0.5", transform=ax.transAxes,
                ha="right", fontsize=6.5, color=INK2)

    # D  spatial read-out diagnostic (exploratory)
    SP = load("spatial_readout.json") or {}
    ax = fig.add_subplot(gs[0, 3]); style(ax)
    ms = [m for m in NICE if m in SP]
    ms = sorted(ms, key=lambda m: SP[m]["spatial"]["where"])
    for i, m in enumerate(ms):
        for name, dy, col in ((m, 0.17, S1), (m + "_ri0", -0.17, S4)):
            if name not in SP:
                continue
            r = SP[name]
            ax.plot([r["standard"]["where"], r["spatial"]["where"]], [i + dy] * 2, color=GRID, lw=2, zorder=1)
            ax.plot(r["spatial_ci"]["where"], [i + dy] * 2, color=col, lw=1, alpha=0.6, zorder=2)
            ax.scatter(r["standard"]["where"], i + dy, s=22, facecolor=SURF, edgecolor=col, lw=1.3, zorder=3)
            ax.scatter(r["spatial"]["where"], i + dy, s=26, color=col, edgecolor=SURF, lw=1, zorder=4)
    for key, c, ls in (("ref_spike", S2, "-"), ("ref_bandpower", INK2, ":")):
        ax.axvline(enc[key]["families"]["where"], color=c, lw=1.2, ls=ls, zorder=0)
    ax.axvline(0, color=AXIS, lw=1)
    ax.set_yticks(range(len(ms))); ax.set_yticklabels([NICE[m] for m in ms], fontsize=7)
    ax.set_xlabel("η_where")
    ax.scatter([], [], s=22, facecolor=SURF, edgecolor=INK2, label="standard pooled read-out")
    ax.scatter([], [], s=26, color=INK2, label="channels kept (time-pooled)")
    ax.scatter([], [], s=26, color=S1, label="pretrained"); ax.scatter([], [], s=26, color=S4, label="random-init twin")
    ax.legend(frameon=False, fontsize=6.2, loc="upper left", bbox_to_anchor=(-0.02, -0.16), ncol=2)
    ax.text(enc["ref_spike"]["families"]["where"] - 0.005, -0.75, "spike", fontsize=6.3, color=S2, ha="right")
    ax.text(enc["ref_bandpower"]["families"]["where"] - 0.005, -0.75, "band power", fontsize=6.3, color=INK2, ha="right")
    ax.set_ylim(-1.0, len(ms) - 0.5)
    ax.set_title("D  η_where by read-out (exploratory)", loc="left")

    # E  per-model η and families
    order = sorted(pre, key=lambda e: enc[e]["eta"])
    cols = [("eta", "η"), ("state", "η_state"), ("event", "η_event"), ("where", "η_where")]
    sub = gs[1, :].subgridspec(1, 4, wspace=0.08)
    refl = [("ref_csd", S1), ("ref_spike", S2), ("ref_waveform", INK2)]
    for j, (key, lab) in enumerate(cols):
        ax = fig.add_subplot(sub[0, j]); style(ax)
        y = np.arange(len(order))
        for i, e in enumerate(order):
            v = enc[e]["eta"] if key == "eta" else enc[e]["families"][key]
            ci = enc[e]["ci"][key]
            col = INK if enc[e]["functional"] else MUTE
            ax.plot(ci, [i, i], color=col, lw=1.2)
            ax.scatter(v, i, s=26, color=col, zorder=3, edgecolor=SURF, lw=1)
            t = e + "_ri0"
            if t in enc:
                tv = enc[t]["eta"] if key == "eta" else enc[t]["families"][key]
                ax.scatter(tv, i, s=26, facecolor=SURF, edgecolor=S4, lw=1.4, zorder=2)
        for r, c in refl:
            v = enc[r]["eta"] if key == "eta" else enc[r]["families"][key]
            ax.axvline(v, color=c, lw=1.2, ls="--" if r == "ref_waveform" else "-", zorder=1)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_yticks(y)
        ax.set_yticklabels([NICE[e[3:]] + ("" if enc[e]["functional"] else " ‡") for e in order] if j == 0 else [])
        ax.set_xlabel(lab)
        if j == 0:
            ax.set_title("E  η v3 per model: pretrained (filled, 95% patient CI) and random-init twin (open, amber); "
                         "lines: CSD band power (blue), spike features (orange), raw waveform (dashed)", loc="left")
    # F-H  M2
    if A and C:
        for k, fam in enumerate(("state", "event", "where")):
            ax = fig.add_subplot(gs[2, k]); style(ax)
            c = FAM_CRIT[fam]
            for e in func:
                ax.scatter(enc[e]["half_A"]["families"][fam], C[e]["B"][c], s=26, color=S1, edgecolor=SURF, lw=1, zorder=3)
                ax.scatter(enc[e]["half_B"]["families"][fam], C[e]["A"][c], s=26, color=S2, edgecolor=SURF, lw=1, zorder=3)
                ax.plot([enc[e]["half_A"]["families"][fam], enc[e]["half_B"]["families"][fam]], [C[e]["B"][c], C[e]["A"][c]],
                        color=GRID, lw=1, zorder=2)
            t = A["M2"][f"{fam}|models"]
            tw_ = A["M2"][f"{fam}|within"]
            ax.set_xlabel(f"η_{fam} on one patient half"); ax.set_ylabel(f"{c} on the other half")
            ph = lambda v: "< 0.001" if v < 0.001 else f"= {v:.3f}"
            ax.set_title(f"{'FGH'[k]}  η_{fam} → {c} (M2)\n"
                         f"across models ρ_cf {t['rho_cf']:+.2f}, p_Holm {ph(t['p_holm'])}\n"
                         f"within architecture ρ_cf {tw_['rho_cf']:+.2f}, p_Holm {ph(tw_['p_holm'])}",
                         loc="left", fontsize=7.6)
            if k == 0:
                ax.scatter([], [], s=26, color=S1, label="η on half A, criterion on B")
                ax.scatter([], [], s=26, color=S2, label="η on half B, criterion on A")
                ax.legend(frameon=False, fontsize=6.5, loc="lower right")
    # I  M4
    if E4:
        ax = fig.add_subplot(gs[2, 3]); style(ax)
        ms = sorted(E4["models"])
        crits = [("eta", "η"), ("R_state", "R_state"), ("R_IED", "R_IED"), ("R_region", "R_region")]
        for j, (cr, lab) in enumerate(crits):
            for arm, col, dx in (("eta_head", S1, -0.27), ("random_negative", MUTE, -0.09), ("natural_pair", S3, 0.09),
                                 ("eta_cv_head", S5, 0.27)):
                d = [E4["models"][m][arm][cr] - E4["models"][m]["frozen"][cr] for m in ms]
                ax.scatter(np.full(len(d), j + dx) + np.random.default_rng(j).uniform(-0.03, 0.03, len(d)), d, s=10,
                           color=col, alpha=0.75, zorder=3, label=None)
                ax.plot([j + dx - 0.06, j + dx + 0.06], [np.median(d)] * 2, color=INK, lw=2, zorder=4)
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xticks(range(len(crits))); ax.set_xticklabels([l for _, l in crits])
        ax.set_ylabel("change vs frozen embedding (held-out half)")
        for arm, col, lab in (("eta_head", S1, "η head (pre-reg.)"), ("random_negative", MUTE, "random-negative"),
                              ("natural_pair", S3, "natural-pair (labels)"), ("eta_cv_head", S5, "smoothed-η (post hoc)")):
            ax.scatter([], [], s=14, color=col, label=lab)
        ax.legend(frameon=False, fontsize=6.2, loc="upper left", bbox_to_anchor=(-0.02, -0.12), ncol=2)
        ax.set_title("I  training a linear read-out (M4)", loc="left")
    fig.savefig(OUT / "fig_v3.png", dpi=170)
    fig.savefig(OUT / "fig_v3.pdf")
    print("wrote", OUT / "fig_v3.png")


if __name__ == "__main__":
    main()
