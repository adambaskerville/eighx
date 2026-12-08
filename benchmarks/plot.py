"""The README figure, from sweep_accuracy.csv and sweep_speed.csv (see sweep.py). Needs matplotlib.

    python benchmarks/plot.py            # writes benchmarks/benchmarks.png

Shows a subset of the sweeps (five condition numbers, two sizes); the CSVs hold every point.
"""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb

HERE = Path(__file__).parent
INK, INK2 = "#222222", "#6b6b6b"
COLOR = {"eighx": "#86b0e0", "LAPACK": "#f2a07b", "flint": "#a99bd9", "mpmath": "#f0c75e"}   # pastel, one per package
KAPPAS = (3, 15, 30, 90, 270)            # log10 κ(B) shown in (a)
SIZES = (256, 1024)                      # n shown in (b)
TARGET = 106 * 0.30103                   # digits requested (106 bits)


def edge(c):
    return tuple(0.62 * x for x in to_rgb(c))                  # the same hue, darker: outlines pastel fills


def bar(ax, *a, who, horizontal=False, **kw):
    (ax.barh if horizontal else ax.bar)(*a, color=COLOR[who], edgecolor=edge(COLOR[who]), linewidth=0.9, zorder=3, **kw)


def rows(name):
    with open(HERE / name) as f:
        return list(csv.DictReader(f))


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(direction="in", length=3, width=0.8, labelsize=12, colors=INK)


plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "text.color": INK,
                     "axes.labelcolor": INK, "axes.edgecolor": INK})
fig = plt.figure(figsize=(12, 6.27), dpi=200)
gs = fig.add_gridspec(2, 2, width_ratios=(1.1, 1), hspace=0.5, wspace=0.28,
                      left=0.065, right=0.97, top=0.86, bottom=0.19)

# --- (a) correct digits at a few condition numbers ----------------------------------------------------------
acc = {round(float(r["log10_kappa"])): r for r in rows("sweep_accuracy.csv")}
ax = fig.add_subplot(gs[:, 0])
style(ax)
w = 0.36
for i, k in enumerate(KAPPAS):
    r = acc[min(acc, key=lambda x: abs(x - k))]
    e = float(r["eighx_digits"])
    bar(ax, i + w / 2 + 0.015, e, w, who="eighx")
    ax.text(i + w / 2 + 0.015, e + 0.8, f"{e:.0f}", ha="center", va="bottom", fontsize=12)
    if r["lapack_digits"]:
        d = float(r["lapack_digits"])
        bar(ax, i - w / 2 - 0.015, d, w, who="LAPACK")
        ax.text(i - w / 2 - 0.015, d + 0.8, f"{d:.0f}", ha="center", va="bottom", fontsize=12)
    else:
        ax.text(i - w / 2 - 0.015, 1, "fails", ha="center", va="bottom", fontsize=12, color=INK2, rotation=90,
                style="italic")
ax.axhline(TARGET, color=INK2, linewidth=0.9, linestyle=(0, (5, 4)), zorder=4)
ax.set_xticks(range(len(KAPPAS)), [f"$10^{{{k}}}$" for k in KAPPAS])
ax.set_xlim(-0.6, len(KAPPAS) - 0.4)
ax.set_ylim(0, 64)
ax.set_xlabel("condition number of $B$", fontsize=13)
ax.set_ylabel("correct digits", fontsize=13)
ax.set_title("(a)  accuracy of $Ax = \\lambda Bx$, $n = 64$", loc="left", fontsize=14, pad=38)
ax.tick_params(axis="x", length=0)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=COLOR[k], ec=edge(COLOR[k]), lw=0.9) for k in ("LAPACK", "eighx")]
          + [plt.Line2D([], [], color=INK2, linewidth=0.9, linestyle=(0, (5, 4)))],
          labels=["LAPACK (float64)", "eighx", "precision requested (106 bits)"], loc="lower left",
          bbox_to_anchor=(-0.01, 1.0), ncol=3, frameon=False, fontsize=12, handlelength=1.6, columnspacing=1.4)

# --- (b) time to 30 correct digits at two sizes -------------------------------------------------------------
sp = {(int(r["n"]), r["package"]): r for r in rows("sweep_speed.csv")}
names = (("eighx", "eighx"), ("flint", "python-flint"), ("mpmath", "mpmath"))
for j, n in enumerate(SIZES):
    ax = fig.add_subplot(gs[j, 1])
    style(ax)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.tick_params(axis="y", left=False)
    vals = [(name, float(sp[n, key]["seconds"]) if sp.get((n, key), {}).get("seconds") else None, key)
            for key, name in names]
    top = max(v for _, v, _ in vals if v)
    for i, (name, v, key) in enumerate(vals):
        y = len(vals) - 1 - i
        if v is None:
            ax.text(top * 0.015, y, "not run", va="center", fontsize=12, color=INK2, style="italic")
            continue
        bar(ax, y, v, 0.68, who=key, horizontal=True)
        ax.text(v + top * 0.015, y, (f"{v:.0f} s ({v / 60:.0f} min)" if v >= 600 else f"{v:.0f} s") if v >= 10 else f"{v:.1f} s", va="center", fontsize=12)
    ax.set_yticks(range(len(vals)), [name for name, _, _ in reversed(vals)])
    ax.set_xlim(0, top * (1.42 if top >= 600 else 1.16))     # room for the "(.. min)" labels
    ax.set_ylim(-0.6, 2.6)
    ax.text(1, 1.02, f"$n = {n}$", transform=ax.transAxes, ha="right", va="bottom", fontsize=13)
    if j == 0:
        ax.set_title("(b)  time to 30 correct digits, $\\kappa(B) = 10^{90}$", loc="left", fontsize=14, pad=38)

fig.text(0.065, 0.02, "Exact test problems with known eigenvalues, on one CPU core. python-flint runs in approximate "
         "mode (no error bounds), as eighx does;\nfor $n \\leq 32$ it is as fast or faster. Data and scripts: benchmarks/.",
         fontsize=11, color=INK2)
fig.savefig(HERE / "benchmarks.png", facecolor="white")
print("wrote", HERE / "benchmarks.png")
