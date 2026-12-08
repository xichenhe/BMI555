"""
Step 3. Draw one figure per experiment from results/metrics.json.

Run from the FinalProject folder (step 2 must have been run first):
    .venv\\Scripts\\python.exe code\\03_make_figures.py

Figures are written to results/figures as PNG (for slides) and PDF (for the report).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
from slake_common import RESULT_DIR

FIG_DIR = RESULT_DIR / "figures"

# Colours. The blue/orange pair and the two blues were checked for colour-blind safety.
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"              # multimodal / question-only
BLUE_DARK, BLUE_LIGHT = "#1757ac", "#84b9f3"     # original image / replaced image

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": INK, "axes.labelcolor": MUTED,
    "pdf.fonttype": 42, "savefig.dpi": 200,
})
WIDTH = 8.0   # inches


def new_figure(height, left, right, title, subtitle, ncols=1, header=1.0, bottom=0.45):
    """Figure with a left-aligned title and subtitle and fixed margins (in inches from the edges)."""
    fig, axes = plt.subplots(1, ncols, figsize=(WIDTH, height), sharey=True)
    fig.subplots_adjust(left=left / WIDTH, right=1 - right / WIDTH, top=1 - header / height,
                        bottom=bottom / height, wspace=0.22)
    fig.text(0.15 / WIDTH, 1 - 0.30 / height, title, fontsize=14, fontweight="bold", va="center")
    fig.text(0.15 / WIDTH, 1 - 0.60 / height, subtitle, fontsize=10, color=MUTED, va="center")
    for ax in (axes if ncols > 1 else [axes]):
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    return fig, axes


def percent_axis(ax):
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax.axvline(0, color=AXIS, linewidth=1.0)


def bar_round_end(ax, y, width, height, color, radius_pt=3.0):
    """Horizontal bar from 0 to `width`: square at the baseline, rounded at the data end."""
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    radius_px = radius_pt * ax.figure.dpi / 72
    rx, ry = min(radius_px / abs(x1 - x0), width), min(radius_px / abs(y1 - y0), height / 2)
    lo, hi = y - height / 2, y + height / 2
    verts = [(0, lo), (width - rx, lo), (width, lo), (width, lo + ry), (width, hi - ry),
             (width, hi), (width - rx, hi), (0, hi), (0, lo)]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO,
             MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none"))


def dot(ax, x, y, color):
    """Marker with a white ring so that it stays readable on top of lines."""
    ax.scatter([x], [y], s=95, color=color, edgecolor="white", linewidth=1.6, zorder=3)


def legend_dots(fig, height, entries, y_inch=0.88):
    handles = [Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=c, markeredgecolor="white")
               for c, _ in entries]
    fig.legend(handles, [name for _, name in entries], loc="center left", ncols=len(entries), frameon=False,
               bbox_to_anchor=(0.05 / WIDTH, 1 - y_inch / height), fontsize=10, handletextpad=0.2, columnspacing=1.6)


def signed(value):
    """+0.4 or −0.6 with a real minus sign; a value that rounds to zero is shown as 0.0."""
    text = f"{value:+.1f}"
    return "0.0" if text in ("+0.0", "-0.0") else text.replace("-", "−")


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
def figure_baseline(m, contrastive):
    """Experiment 1: test accuracy of every model, with 95% intervals."""
    arms = [("multimodal", "Multimodal MLP"), (contrastive, "Multimodal + contrastive"),
            ("question_only", "Question-only MLP"), ("question_prior_lookup", "Per-question lookup table"),
            ("image_only", "Image-only MLP"), ("majority_answer", "Majority answer")]
    d = m["data"]
    fig, ax = new_figure(3.9, left=2.25, right=0.3, title="Test accuracy by model", header=0.95,
                         subtitle=f"SLAKE English test split, {d['n_test']:,} questions. Mean of "
                                  f"{m['settings']['n_seeds']} training seeds; black lines are 95% intervals.")
    percent_axis(ax)
    ax.set_ylim(len(arms) - 0.5, -0.5)
    for row, (arm, _) in enumerate(arms):
        acc = 100 * m["arms"][arm]["test_acc"]["mean"]
        lo, hi = (100 * v for v in m["arms"][arm]["test_acc_ci95"])
        bar_round_end(ax, row, acc, 0.5, BLUE)
        ax.plot([lo, hi], [row, row], color=INK, linewidth=1.2, solid_capstyle="butt")
        ax.text(hi + 1.5, row, f"{acc:.1f}%", va="center")
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([name for _, name in arms])
    save(fig, "fig1_baseline")


def figure_replacement(m, contrastive):
    """Experiment 2: accuracy with the original image and after same-modality image replacement."""
    arms = [("multimodal", "Multimodal MLP"), (contrastive, "Multimodal + contrastive"),
            ("question_only", "Question-only MLP")]
    fig, ax = new_figure(3.1, left=2.25, right=1.45, header=1.15,
                         title="Accuracy before and after replacing the image",
                         subtitle="Each test image is replaced by other test images of the same modality; "
                                  "the question stays.")
    legend_dots(fig, 3.1, [(BLUE_DARK, "Original image"), (BLUE_LIGHT, "Image replaced")])
    percent_axis(ax)
    ax.set_ylim(len(arms) - 0.5, -0.5)
    for row, (arm, _) in enumerate(arms):
        r = m["arms"][arm]["replacement"]["same_modality"]
        before, after = 100 * r["acc_original"]["mean"], 100 * r["acc_replaced"]["mean"]
        drop = 100 * r["sensitivity"]["mean"]
        ax.plot([after, before], [row, row], color=AXIS, linewidth=2.5, solid_capstyle="round", zorder=2)
        dot(ax, after, row, BLUE_LIGHT)
        dot(ax, before, row, BLUE_DARK)
        ax.text(before + 2.5, row, f"{before:.1f}%", va="center")
        if drop >= 0.05:
            ax.text(after - 2.5, row, f"{after:.1f}%", va="center", ha="right")
        ax.text(103, row, f"drop {drop:.1f} points" if drop >= 0.05 else "no change", va="center",
                color=MUTED, fontsize=10, clip_on=False)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([name for _, name in arms])
    save(fig, "fig2_image_replacement")


def figure_contrastive(m):
    """Experiment 3: each contrastive weight minus the standard multimodal model, with 95% intervals."""
    lambdas = m["settings"]["lambdas"]
    panels = [("accuracy_diff", "Test accuracy"), ("sensitivity_diff", "Accuracy drop under image replacement")]
    diffs = [m["differences"][f"contrastive_lambda_{lam} - multimodal"] for lam in lambdas]
    reach = max(abs(100 * v) for d in diffs for key, _ in panels for v in d[f"{key}_ci95"])
    limit = float(int(reach) + 1)                      # same symmetric axis in both panels
    fig, axes = new_figure(3.3, left=1.35, right=0.3, ncols=2, header=1.25, bottom=0.7,
                           title="Contrastive variant minus the standard multimodal model",
                           subtitle="Difference in percentage points for three contrastive weights (λ). "
                                    "Lines are 95% intervals.")
    for ax, (key, name) in zip(axes, panels):
        ax.set_title(name, fontsize=10.5, loc="left", pad=8)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(len(lambdas) - 0.5, -0.5)
        ax.axvline(0, color=MUTED, linewidth=1.0, zorder=1)        # zero = no difference
        for row, d in enumerate(diffs):
            lo, hi = (100 * v for v in d[f"{key}_ci95"])
            ax.plot([lo, hi], [row, row], color=BLUE, linewidth=2.0, solid_capstyle="round", zorder=2)
            dot(ax, 100 * d[key], row, BLUE)
            ax.text(hi + 0.12, row, signed(100 * d[key]), va="center", fontsize=10,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        ticks = [t for t in (-2, -1, 0, 1, 2) if abs(t) <= limit]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:+d}".replace("-", "−") if t else "0" for t in ticks])
    axes[0].set_yticks(range(len(lambdas)))
    axes[0].set_yticklabels([f"λ = {lam}" for lam in lambdas])
    fig.text(0.5 * (axes[0].get_position().x0 + axes[1].get_position().x1), 0.16 / 3.3,
             "0 = same as the standard multimodal model", ha="center", color=MUTED, fontsize=10)
    save(fig, "fig3_contrastive")


def figure_question_types(m):
    """Experiment 4: question-only and multimodal accuracy for each SLAKE content type."""
    g = m["by_group"]
    rows = [(name.replace("content: ", "").replace("KG (knowledge-based)", "Knowledge-based"), v)
            for name, v in g.items() if name.startswith("content: ") and "all except" not in name]
    rows.sort(key=lambda r: -r[1]["question_only"]["acc"]["mean"])
    overall = {"n": m["data"]["n_test"],
               "question_only": {"acc": m["arms"]["question_only"]["test_acc"]},
               "multimodal": {"acc": m["arms"]["multimodal"]["test_acc"]}}
    rows = [("All questions", overall)] + rows
    height = 5.6
    fig, ax = new_figure(height, left=2.45, right=0.45, header=1.15, title="Accuracy by question type",
                         subtitle="SLAKE English test split, sorted by question-only accuracy. "
                                  "n = number of test questions.")
    legend_dots(fig, height, [(ORANGE, "Question-only MLP"), (BLUE, "Multimodal MLP")])
    percent_axis(ax)
    positions = [0] + [i + 0.4 for i in range(1, len(rows))]      # small gap under "All questions"
    ax.set_ylim(positions[-1] + 0.6, -0.6)
    for y, (_, v) in zip(positions, rows):
        q, mm = 100 * v["question_only"]["acc"]["mean"], 100 * v["multimodal"]["acc"]["mean"]
        ax.plot([q, mm], [y, y], color=AXIS, linewidth=2.5, solid_capstyle="round", zorder=2)
        dot(ax, q, y, ORANGE)
        dot(ax, mm, y, BLUE)
        low, high = min(q, mm), max(q, mm)
        ax.text(low - 2.5, y, f"{low:.0f}%", va="center", ha="right", fontsize=10)
        ax.text(high + 2.5, y, f"{high:.0f}%", va="center", ha="left", fontsize=10)
    ax.set_yticks(positions)
    ax.set_yticklabels([f"{name} (n = {v['n']:,})" for name, v in rows])
    ax.set_xlim(0, 108)                                           # room for the label after 99%
    save(fig, "fig4_question_types")


def main():
    m = json.loads((RESULT_DIR / "metrics.json").read_text(encoding="utf-8"))
    contrastive = m["settings"]["selected_contrastive"]           # the contrastive weight shown in figures 1 and 2
    figure_baseline(m, contrastive)
    figure_replacement(m, contrastive)
    figure_contrastive(m)
    figure_question_types(m)
    print("figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
