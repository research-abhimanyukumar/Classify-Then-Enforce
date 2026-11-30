"""Revision step 14 - Fig. 7 of the revised paper, drawn from results/revision/revision_analyses.json.

(a) agreement with the human reference as routing degrades (simulated misrouting), with the real
    zero-shot NLI router marked; (b) agreement under four traffic mixes for routed enforcement and
    the static and union deployments. Every plotted value is read from the analysis file.

Usage: python revision/14_make_revision_figure.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = json.load(open(ROOT / "results/revision/revision_analyses.json"))
BLUE, ORANGE, AQUA, PURPLE, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#7b5cc4", "#8d8b86"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "cm",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "grid.color": GRID, "grid.linewidth": 0.6, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})

fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1.35]})

# (a) degraded router
dg = R["degraded_router"]
e = np.array([float(k) for k in dg]) * 100
k = np.array([v["kappa_mean"] for v in dg.values()])
lo = np.array([v["kappa_p2.5"] for v in dg.values()])
hi = np.array([v["kappa_p97.5"] for v in dg.values()])
rec = np.array([v["rec_mean"] for v in dg.values()])
a.fill_between(e, lo, hi, color=BLUE, alpha=0.15, lw=0)
a.plot(e, k, color=BLUE, lw=1.6, marker="o", ms=3, label=r"Cohen's $\kappa$ (mean, 95% band)")
a.plot(e, rec, color=ORANGE, lw=1.4, ls="--", marker="s", ms=3, label="Escalation recall (mean)")
st = {s["strategy"]: s for s in R["strategies"]}
nli = st["Routed, zero-shot NLI"]
a.scatter([100 - 66.6], [nli["kappa"]], color=INK, marker="D", s=18, zorder=5)
a.annotate("zero-shot NLI\nrouter (real)", (100 - 66.6, nli["kappa"]), xytext=(8, 10), textcoords="offset points",
           fontsize=7.5, color=INK2)
a.set_xlabel("Responses sent to a wrong domain (%)")
a.set_ylabel("Value against human reference")
a.set_ylim(0, 0.4)
a.set_xlim(-2, 70)
a.grid(axis="y")
a.legend(frameon=False, fontsize=7.5, loc="lower left")
a.set_title("(a) Simulated misrouting", loc="left")

# (b) traffic mixes
mt = R["mix_table"]
mixes = ["Balanced (1/3 each)", "Employment-heavy (80/10/10)", "Financial-heavy (80/10/10)", "Healthcare-heavy (80/10/10)"]
mlab = ["Balanced", "80% emp.", "80% fin.", "80% health"]
strats = [("Routed, DistilBERT (deployed)", "Routed (this work)", BLUE),
          ("Static: employment only", "Static: employment", AQUA),
          ("Static: healthcare only", "Static: healthcare", PURPLE),
          ("Static: financial only", "Static: financial", GREY),
          ("Union of all rulesets", "Union of all", ORANGE)]
w = 0.16
x = np.arange(len(mixes))
for j, (s, lab, c) in enumerate(strats):
    vals = [mt[m][s]["kappa"] for m in mixes]
    b.bar(x + (j - 2) * w, vals, w * 0.92, color=c, label=lab)
b.axhline(0, color=INK2, lw=0.6)
b.set_xticks(x, mlab)
b.set_ylabel(r"Cohen's $\kappa$ (reweighted)")
b.set_ylim(-0.08, 0.62)
b.grid(axis="y")
b.legend(frameon=False, fontsize=7.0, ncol=3, loc="upper left", columnspacing=0.8, handlelength=1.2)
b.set_title("(b) Traffic mix", loc="left")

out = ROOT / "results/revision/fig_routing.pdf"
fig.tight_layout()
fig.savefig(out)
print("wrote", out)
