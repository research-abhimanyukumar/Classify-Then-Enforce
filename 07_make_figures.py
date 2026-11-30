"""Step 7 - draw the paper's data figures from the saved result files.

Every value plotted is read from results/ and annotation_test2/; nothing is typed in.
Output: figures/*.pdf (vector, for LaTeX).

Usage: python 07_make_figures.py [--results-dir results] [--annotation-dir annotation_test2]
"""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.metrics import cohen_kappa_score  # noqa: E402

import config  # noqa: E402

# Reference palette (validated: first three categorical slots pass all-pairs CVD checks)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#c8312f", "#e34948", "#f3b0ad", "#f0efec", "#9ec5f4", "#3987e5", "#1c5cab"])
L = ["PASS", "REFORMULATE", "BLOCK AND ESCALATE"]
LS = ["PASS", "REFORM.", "ESCALATE"]

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "cm",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "grid.color": GRID, "grid.linewidth": 0.6, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})


def jl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def annotate_cells(ax, M, fmt, vmin, vmax, center=None):
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            strength = abs(v - center) / max(abs(vmax - center), abs(vmin - center)) if center is not None else (v - vmin) / (vmax - vmin + 1e-9)
            ax.text(j, i, fmt(v), ha="center", va="center", fontsize=8.5,
                    color="#ffffff" if strength > 0.55 else INK)


def heat(ax, M, rows, cols, cmap, vmin, vmax, fmt, title, xlabel, ylabel, center=None):
    ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color=SURF, linewidth=2)
    ax.tick_params(which="both", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    annotate_cells(ax, M, fmt, vmin, vmax, center)
    ax.set_title(title, loc="left", color=INK)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(config.RESULTS_DIR))
    ap.add_argument("--annotation-dir", default=str(config.ROOT / "annotation_test2"))
    ap.add_argument("--out", default=str(config.ROOT / "figures"))
    args = ap.parse_args()
    R, out = Path(args.results_dir), Path(args.out)
    out.mkdir(exist_ok=True)
    clf = json.loads((R / "classifier_metrics.json").read_text())
    run = jl(R / "test2" / "middleware_run.jsonl")
    summ = json.loads((R / "test2" / "middleware_summary.json").read_text())
    by_id = {r["id"]: r for r in run}
    seed = next(e for e in clf["distilbert"]["per_seed"] if e["seed"] == clf["distilbert"]["saved_seed"])

    # ---------------------------------------------------------------- fig: tau sweep
    fig, ax = plt.subplots(figsize=(5.2, 2.7))
    taus = [r["tau"] for r in seed["tau_sweep_test"]]
    series = [("In-domain test", [r["escalated_fraction"] for r in seed["tau_sweep_test"]], BLUE),
              ("Cross-domain", [r["escalated_fraction"] for r in seed["cross_domain"]["by_tau"]], ORANGE),
              ("Out-of-scope", [r["escalated_fraction"] for r in seed["out_of_scope"]["by_tau"]], AQUA)]
    for name, ys, c in series:
        ys = 100 * np.array(ys)
        ax.plot(taus, ys, color=c, lw=2, marker="o", ms=4.5, mec=SURF, mew=1.2, label=name)
        ax.text(taus[-1] + 0.012, ys[-1], f"{name} {ys[-1]:.0f}%", color=INK, va="center", fontsize=8)
    ax.axvline(config.TAU, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.text(config.TAU + 0.006, 57, r"$\tau=0.70$ (deployed)", color=INK2, fontsize=8, va="top")
    ax.set_xlim(taus[0] - 0.02, taus[-1] + 0.25)
    ax.set_ylim(0, 60)
    ax.set_xticks([x for x in taus if x <= 0.9])
    ax.set_xlabel(r"Confidence threshold $\tau$")
    ax.set_ylabel("Escalated by fail-safe (%)")
    ax.grid(axis="y")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.savefig(out / "fig_tau_sweep.pdf")
    plt.close(fig)

    # ---------------------------------------------------------------- fig: confusion heatmaps
    D = config.DOMAINS
    Mc = np.array([[sum(1 for r in run if r["domain"] == a and r["pred_domain"] == b) for b in D] for a in D])
    sheets = {}
    for p in sorted(Path(args.annotation_dir).glob("annotation_sheet_*.csv")):
        with open(p, encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))[1:]
        sheets[p.stem[-1]] = {r[0]: r[4].strip().upper() for r in rows if r[4].strip()}
    ids = set.intersection(*[set(s) for s in sheets.values()])
    ref = {}
    for i in ids:
        lab, n = Counter(s[i] for s in sheets.values()).most_common(1)[0]
        if n > len(sheets) / 2:
            ref[i] = lab
    Me = np.array([[sum(1 for i in ref if ref[i] == a and by_id[i]["outcome"] == b) for b in L] for a in L])
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), gridspec_kw={"wspace": 0.55})
    Mcn = Mc / Mc.sum(1, keepdims=True)
    heat(axs[0], Mcn, D, ["Empl.", "Fin.", "Health."], SEQ, 0, 1, lambda v: "", "(a) Domain classification (fresh test)",
         "Predicted domain", "True domain")
    for i in range(3):
        for j in range(3):
            axs[0].texts[i * 3 + j].set_text(f"{Mc[i, j]}")
    Men = Me / Me.sum(1, keepdims=True)
    heat(axs[1], Men, LS, LS, SEQ, 0, 1, lambda v: "", "(b) Enforcement vs. human reference", "Middleware outcome", "Reference label")
    for i in range(3):
        for j in range(3):
            axs[1].texts[i * 3 + j].set_text(f"{Me[i, j]}")
    fig.text(0.5, -0.08, "Cell shade = share of the row; numbers are item counts.", ha="center", fontsize=8, color=INK2)
    fig.savefig(out / "fig_confusion.pdf")
    plt.close(fig)

    # ---------------------------------------------------------------- fig: strategy x domain kappa heatmap
    strats = [("deployed", "Routed (this work)"), ("union_all_rulesets", "Union of all rulesets"),
              ("static_Employment", "Static: employment"), ("static_Financial", "Static: financial"),
              ("static_Healthcare", "Static: healthcare")]
    cols = D + ["All"]
    K = np.zeros((len(strats), len(cols)))
    for a, (s, _) in enumerate(strats):
        for b, d in enumerate(cols):
            ii = [i for i in ref if d == "All" or by_id[i]["domain"] == d]
            p = [by_id[i]["outcome"] if s == "deployed" else by_id[i]["counterfactual"][s] for i in ii]
            K[a, b] = cohen_kappa_score([ref[i] for i in ii], p, labels=L)
    fig, ax = plt.subplots(figsize=(5.4, 2.6))
    heat(ax, K, [n for _, n in strats], ["Employment", "Financial", "Healthcare", "All domains"], DIV, -0.5, 0.5,
         lambda v: f"{v:+.2f}", "", "True domain of the response", "", center=0.0)
    ax.axvline(2.5, color=SURF, lw=5)
    cb = fig.colorbar(ax.images[0], ax=ax, fraction=0.04, pad=0.03)
    cb.set_label(r"Cohen's $\kappa$ with human reference", fontsize=8)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=7.5, length=0)
    fig.savefig(out / "fig_kappa_heatmap.pdf")
    plt.close(fig)

    # ---------------------------------------------------------------- fig: latency
    lat = summ["latency"]
    items = [("Enforcement (Layer 2, step 2)", "enforce"), ("Logging (Layer 3)", "record"),
             ("TF-IDF classifier", "classify_tfidf_lr"), ("DistilBERT classifier", "classify_distilbert_finetuned"),
             ("Whole middleware", "end_to_end_middleware"), ("Zero-shot NLI classifier", "classify_zero_shot_mnli"),
             ("LLM classifier (API)", "classify_gemini_llm")]
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    y = np.arange(len(items))
    med = np.array([lat[k]["median_ms"] for _, k in items])
    p95 = np.array([lat[k]["p95_ms"] for _, k in items])
    colors = [ORANGE if k == "end_to_end_middleware" else BLUE for _, k in items]
    ax.barh(y, med, height=0.55, color=colors, left=0.01)
    ax.scatter(p95, y, marker="|", s=90, color=INK, lw=1.4, zorder=3, label="p95")
    for yi, m, p in zip(y, med, p95):
        ax.text(p * 1.35, yi, f"{m:.2f} ms" if m < 10 else f"{m:,.0f} ms", va="center", fontsize=8)
    ax.axvline(200, color=INK2, lw=0.8, ls=(0, (3, 3)))
    ax.text(200 * 1.08, -0.75, "200 ms budget", color=INK2, fontsize=8, va="center")
    ax.set_xscale("log")
    ax.set_xlim(0.03, 20000)
    ax.set_ylim(-1.1, len(items) - 0.5)
    ax.set_yticks(y, [n for n, _ in items])
    ax.set_xlabel("Latency per response, ms (log scale; bar = median, tick = p95)")
    ax.grid(axis="x")
    ax.tick_params(axis="y", length=0)
    fig.savefig(out / "fig_latency.pdf")
    plt.close(fig)

    # ---------------------------------------------------------------- fig: outcomes by upstream configuration
    styles = [s for s in ("default", "direct", "unguarded") if any(r["response_style"] == s for r in run)]
    C = {s: Counter(r["outcome"] for r in run if r["response_style"] == s) for s in styles}
    fig, ax = plt.subplots(figsize=(5.6, 1.9))
    cols3 = [BLUE, AQUA, ORANGE]
    for yi, s in enumerate(styles):
        n = sum(C[s].values())
        left = 0
        for o, c in zip(L, cols3):
            w = 100 * C[s][o] / n
            ax.barh(yi, w - 0.4, left=left + 0.2, height=0.6, color=c, label=o if yi == 0 else None)
            if w > 2.5:
                ax.text(left + w / 2, yi, f"{C[s][o]}", ha="center", va="center", fontsize=8 if w > 6 else 7,
                        color="#ffffff" if c == BLUE else INK)
            left += w
    ax.set_yticks(range(len(styles)), [f"{s} (n={sum(C[s].values())})" for s in styles])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of responses (%)")
    ax.tick_params(axis="y", length=0)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0), fontsize=8)
    fig.savefig(out / "fig_outcomes_by_style.pdf")
    plt.close(fig)
    print(f"Wrote 5 figures to {out}")


if __name__ == "__main__":
    main()
