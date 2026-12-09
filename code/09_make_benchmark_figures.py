"""
Step 9. Figures for the wider benchmark (steps 7, 8 and 10).

    fig5_grid              question-only and multimodal accuracy, every encoder and dataset
    fig6_image_gain        multimodal minus question-only, with 95% intervals
    fig7_pair_test         ordinary accuracy and pair accuracy on the same questions
    fig8_masking           extra loss of the correct answer when the named region is masked, for three fills
    fig9_contrastive       the contrastive loss on every encoder: accuracy and masking gap
    fig10_prior_groups     accuracy by how consistently the same question was answered in training
    fig11_longer_training  gain from the image with the standard and the four times longer schedule
    fig12_linear_head      gain from the image with one linear layer and with the MLP head, by kind of answer
    fig13_attention_head   gain from the image with the linear, MLP and attention heads (step 12)
    fig14_attention_masking  masking gap of the MLP and the attention head, and attention on the named region (step 13)
    fig15_attention_examples attention maps of the attention head for a few SLAKE test images (step 13)
    fig16_pooled_attention   SLAKE: the attention head with and without the pooled image vector, next to the MLP

Same look as the figures of step 3. Written to results\\benchmark\\figures as PNG and PDF.

Run from the FinalProject folder (after steps 7, 8, 10, 12 and 13):
    .venv\\Scripts\\python.exe code\\09_make_benchmark_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import BENCH_DIR, ENCODERS, SLAKE_DIR, load_rows
from bench_common import DATASETS as ALL_DATASETS, FIGURE_DATASETS as MAIN_DATASETS

# These figures were drawn for three datasets; VQA-Med 2019 was added later and is left out here.
DATASETS = {k: v for k, v in ALL_DATASETS.items() if k != "vqa_med"}

FIG_DIR = BENCH_DIR / "figures"

# Colours as in step 3. The blue/orange pair and the two blues were checked for colour-blind safety.
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE = "#257de0", "#f47230"              # multimodal / question-only
BLUE_DARK, BLUE_LIGHT = "#1757ac", "#84b9f3"     # first / second condition of the same model
ATTENTION = "#c4327a"                            # the attention head of step 12 (third head next to the two blues)
ATTENTION_LIGHT = "#eb9cc3"                      # the same head on a subset of the questions
HYBRID = "#a87000"                               # pooled + attention head; checked against BLUE_DARK and ATTENTION
                                                 # (all pairs, colour-blind and normal vision, contrast on white)

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": INK, "axes.labelcolor": MUTED,
    "pdf.fonttype": 42, "savefig.dpi": 200,
})


def new_figure(width, height, left, right, title, subtitle, ncols=1, header=1.0, bottom=0.45, wspace=0.12):
    """Figure with a left-aligned title and subtitle and fixed margins (in inches from the edges)."""
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), sharey=True)
    fig.subplots_adjust(left=left / width, right=1 - right / width, top=1 - header / height,
                        bottom=bottom / height, wspace=wspace)
    fig.text(0.15 / width, 1 - 0.30 / height, title, fontsize=14, fontweight="bold", va="center")
    fig.text(0.15 / width, 1 - 0.60 / height, subtitle, fontsize=10, color=MUTED, va="center")
    axes = list(axes) if ncols > 1 else [axes]
    for ax in axes:
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    return fig, axes


def percent_axis(ax, upper=100, step=20):
    ax.set_xlim(0, upper)
    ticks = list(range(0, 101, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t}%" for t in ticks])
    ax.axvline(0, color=AXIS, linewidth=1.0)


def dot(ax, x, y, color):
    """Marker with a white ring so that it stays readable on top of lines."""
    ax.scatter([x], [y], s=95, color=color, edgecolor="white", linewidth=1.6, zorder=3)


def legend_dots(fig, width, height, entries, y_inch=0.88):
    handles = [Line2D([], [], marker="o", linestyle="", markersize=8, markerfacecolor=c, markeredgecolor="white")
               for c, _ in entries]
    fig.legend(handles, [name for _, name in entries], loc="center left", ncols=len(entries), frameon=False,
               bbox_to_anchor=(0.05 / width, 1 - y_inch / height), fontsize=10, handletextpad=0.2, columnspacing=1.6)


def signed(value):
    """+0.4 or −0.6 with a real minus sign; a value that rounds to zero is shown as 0.0."""
    text = f"{value:+.1f}"
    return "0.0" if text in ("+0.0", "-0.0") else text.replace("-", "−")


def panel_title(ax, text):
    ax.set_title(text, fontsize=10.5, loc="left", pad=8)


def encoder_axis(ax, keys):
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels([ENCODERS[k]["label"] for k in keys])


def pair_of_dots(ax, row, low, high, colors, fmt="{:.0f}%", pad=2.5, fontsize=10, overlap=0.0):
    """Two dots joined by a grey line, each with its value written on the outer side.
    Values closer than `overlap` would hide each other, so those two dots are drawn one above the other
    (the first colour always on top)."""
    (a, ca), (b, cb) = sorted([(low, colors[0]), (high, colors[1])])
    shift = 0.17 if b - a < overlap else 0.0
    if not shift:
        ax.plot([a, b], [row, row], color=AXIS, linewidth=2.5, solid_capstyle="round", zorder=2)
    dot(ax, a, row + (shift if ca == colors[1] else -shift), ca)
    dot(ax, b, row + (shift if cb == colors[1] else -shift), cb)
    box = {"facecolor": "white", "edgecolor": "none", "pad": 0.8}       # keeps reference lines out of the numbers
    ax.text(a - pad, row, fmt.format(a).replace("-", "−"), va="center", ha="right", fontsize=fontsize, bbox=box)
    ax.text(b + pad, row, fmt.format(b).replace("-", "−"), va="center", ha="left", fontsize=fontsize, bbox=box)


def interval_row(ax, row, value, low, high, color=BLUE, pad=0.12):
    ax.plot([low, high], [row, row], color=color, linewidth=2.0, solid_capstyle="round", zorder=2)
    dot(ax, value, row, color)
    ax.text(high + pad, row, signed(value), va="center", fontsize=10,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})


def symmetric_axis(axes, reach, unit=""):
    """Same axis in every panel, wide enough for all intervals, with zero marked."""
    step = 1 if reach <= 4 else 2 if reach <= 8 else 5 if reach <= 20 else 10
    limit = step * (int(reach / step) + 1)
    ticks = list(range(-limit, limit + 1, step))
    for ax in axes:
        ax.set_xlim(-limit, limit)
        ax.axvline(0, color=MUTED, linewidth=1.0, zorder=1)
        ax.set_xticks(ticks)
        ax.set_xticklabels([(f"{t:+d}".replace("-", "−") if t else "0") + unit for t in ticks])


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
def figure_grid(cells, keys):
    """Question-only and multimodal accuracy for every encoder (rows) and dataset (panels)."""
    width, height = 10.0, 3.7
    fig, axes = new_figure(width, height, left=1.4, right=0.35, ncols=3, header=1.6, wspace=0.10,
                           title="Accuracy with and without the image, 4 encoders x 3 datasets",
                           subtitle="Test accuracy, mean of 10 training seeds. The encoders are frozen; only a small "
                                    "answer head is trained. Intervals for the difference: next figure.")
    legend_dots(fig, width, height, [(ORANGE, "Question-only"), (BLUE, "Multimodal (image + question)")])
    for ax, d in zip(axes, MAIN_DATASETS):
        base = cells[f"{d}__{keys[0]}"]
        n = base["data"]["n_questions"]["test"]
        lookup = 100 * base["arms"]["question_prior_lookup"]["test_acc"]["mean"]
        panel_title(ax, f"{DATASETS[d]['label']}  ({n:,} test questions)")
        percent_axis(ax, upper=108)
        # reference: the per-question lookup table, which needs no model at all
        ax.plot([lookup, lookup], [-0.5, len(keys) - 0.5], color=MUTED, linewidth=1.0, zorder=1)
        ax.text(lookup, -0.58, f"lookup table {lookup:.0f}%", ha="center", va="bottom", fontsize=8.5, color=MUTED)
        for row, k in enumerate(keys):
            a = cells[f"{d}__{k}"]["arms"]
            pair_of_dots(ax, row, 100 * a["question_only"]["test_acc"]["mean"],
                         100 * a["multimodal"]["test_acc"]["mean"], (ORANGE, BLUE), pad=4.5, fontsize=9.5,
                         overlap=5.0)
    encoder_axis(axes[0], keys)
    axes[0].set_ylim(len(keys) - 0.5, -1.0)           # room for the "lookup table" note above the first row
    save(fig, "fig5_grid")


def figure_image_gain(cells, keys):
    """Multimodal minus question-only accuracy with 95% intervals."""
    width, height = 10.0, 3.3
    fig, axes = new_figure(width, height, left=1.4, right=0.35, ncols=3, header=1.25, bottom=0.7, wspace=0.24,
                           title="How much the image adds, by encoder",
                           subtitle="Multimodal minus question-only test accuracy, in percentage points. "
                                    "Lines are 95% intervals.")
    diffs = {(d, k): cells[f"{d}__{k}"]["differences"]["multimodal - question_only"]
             for d in MAIN_DATASETS for k in keys}
    upper = max(100 * v["accuracy_diff_ci95"][1] for v in diffs.values())
    lower = min(100 * v["accuracy_diff_ci95"][0] for v in diffs.values())
    limit, floor = 10 * (int(upper / 10) + 1), -10 * (int(-min(lower, 0) / 10) + 1)
    for ax, d in zip(axes, MAIN_DATASETS):
        panel_title(ax, DATASETS[d]["label"])
        ax.set_xlim(floor, limit)
        ax.axvline(0, color=MUTED, linewidth=1.0, zorder=1)
        ticks = list(range(floor, limit + 1, 10))
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:+d}".replace("-", "−") if t else "0" for t in ticks])
        for row, k in enumerate(keys):
            v = diffs[(d, k)]
            lo, hi = (100 * x for x in v["accuracy_diff_ci95"])
            interval_row(ax, row, 100 * v["accuracy_diff"], lo, hi, pad=0.03 * (limit - floor))
    encoder_axis(axes[0], keys)
    fig.text(0.5 * (axes[0].get_position().x0 + axes[-1].get_position().x1), 0.16 / height,
             "0 = the image adds nothing", ha="center", color=MUTED, fontsize=10)
    save(fig, "fig6_image_gain")


def figure_pair_test(cells, keys):
    """Ordinary accuracy and pair accuracy of the multimodal head on the questions that have a partner."""
    width, height = 10.0, 3.9
    shown = [d for d in MAIN_DATASETS if cells[f"{d}__{keys[0]}"]["data"]["pair_test"]["pairs"] >= 100]
    left_out = [f"{DATASETS[d]['label']} has only {cells[f'{d}__{keys[0]}']['data']['pair_test']['pairs']} such pairs "
                "and is left out." for d in MAIN_DATASETS if d not in shown]
    fig, axes = new_figure(width, height, left=1.4, right=0.35, ncols=len(shown), header=1.8, wspace=0.10,
                           title="Pair test: same question, two images, two different answers",
                           subtitle="Multimodal head. A pair counts only if both answers are right; a model that "
                                    "ignores the image scores 0%. " + " ".join(left_out))
    fig.text(0.15 / width, 1 - 0.84 / height, "Light lines are 95% intervals of the pair accuracy. Reference-answer "
             "rule = always give the most frequent reference answer (close to the best possible score).",
             fontsize=10, color=MUTED, va="center")
    legend_dots(fig, width, height, [(BLUE_DARK, "Accuracy on these questions"),
                                     (BLUE_LIGHT, "Pair accuracy (both right)")], y_inch=1.12)
    box = {"facecolor": "white", "edgecolor": "none", "pad": 0.8}
    for ax, d in zip(axes, shown):
        n = cells[f"{d}__{keys[0]}"]["data"]["pair_test"]
        panel_title(ax, f"{DATASETS[d]['label']}  ({n['items_with_partner']:,} questions, {n['pairs']:,} pairs)")
        percent_axis(ax, upper=108)
        best = 100 * n["reference_answer_rule"]["pair_accuracy"]
        ax.plot([best, best], [-0.5, len(keys) - 0.5], color=MUTED, linewidth=1.0, zorder=1)
        ax.text(best, -0.58, f"reference-answer rule {best:.0f}%", ha="right" if best > 60 else "center",
                va="bottom", fontsize=8.5, color=MUTED)
        for row, k in enumerate(keys):
            p = cells[f"{d}__{k}"]["arms"]["multimodal"]["pair_test"]
            pair, single = 100 * p["pair_accuracy"]["mean"], 100 * p["accuracy_on_these_items"]["mean"]
            low, high = (100 * x for x in p["pair_accuracy_ci95"])
            ax.plot([pair, single], [row, row], color=AXIS, linewidth=2.5, solid_capstyle="round", zorder=2)
            ax.plot([low, high], [row, row], color=BLUE_LIGHT, linewidth=2.5, solid_capstyle="round", zorder=2.5)
            dot(ax, pair, row, BLUE_LIGHT)
            dot(ax, single, row, BLUE_DARK)
            ax.text(low - 2.0, row, f"{pair:.0f}%", va="center", ha="right", fontsize=10, bbox=box)
            ax.text(single + 3.0, row, f"{single:.0f}%", va="center", ha="left", fontsize=10, bbox=box)
    encoder_axis(axes[0], keys)
    axes[0].set_ylim(len(keys) - 0.5, -1.0)           # room for the note above the first row
    save(fig, "fig7_pair_test")


def figure_masking(masking, keys):
    """Gap of the masking test (named region minus control region) with intervals, one panel per fill."""
    width, height = 10.0, 3.5
    fills = masking["settings"]["fills"]
    first = masking["encoders"][keys[0]]["multimodal"]
    fig, axes = new_figure(width, height, left=1.4, right=0.35, ncols=len(fills), header=1.45, bottom=0.7, wspace=0.24,
                           title="Masking test on SLAKE: covering the region the question names",
                           subtitle="Extra fall in the probability of the correct answer when the named region is "
                                    "covered, compared with a control region of the same size.")
    fig.text(0.15 / width, 1 - 0.84 / height,
             f"Percentage points, multimodal head, {first['linked']['n_items']} questions. Lines are 95% intervals.",
             fontsize=10, color=MUTED, va="center")
    rows = {f: [masking["encoders"][k]["multimodal"]["by_fill"][f] for k in keys] for f in fills}
    lower = min(100 * r["gap_ci95"][0] for panel in rows.values() for r in panel)
    upper = max(100 * r["gap_ci95"][1] for panel in rows.values() for r in panel)
    floor, limit = -2 * (int(-min(lower, 0) / 2) + 1), 2 * (int(upper / 2) + 2)
    for i, (ax, f) in enumerate(zip(axes, fills)):
        panel_title(ax, f"Fill: {f}" + (" (main analysis)" if i == 0 else ""))
        ax.set_xlim(floor, limit)
        ax.axvline(0, color=MUTED, linewidth=1.0, zorder=1)
        ticks = list(range(floor, limit + 1, 2))
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:+d}".replace("-", "−") if t else "0" for t in ticks])
        for row, r in enumerate(rows[f]):
            lo, hi = (100 * x for x in r["gap_ci95"])
            interval_row(ax, row, 100 * r["gap"]["mean"], lo, hi, pad=0.03 * (limit - floor))
    encoder_axis(axes[0], keys)
    fig.text(0.5 * (axes[0].get_position().x0 + axes[-1].get_position().x1), 0.16 / height,
             "0 = covering the named region does no more than covering a control region", ha="center", color=MUTED,
             fontsize=10)
    save(fig, "fig8_masking")


def figure_contrastive(cells, masking, keys):
    """Contrastive minus standard multimodal head for every encoder: accuracy and masking gap."""
    width, height = 10.0, 3.3
    fig, axes = new_figure(width, height, left=1.4, right=0.35, ncols=2, header=1.25, bottom=0.7, wspace=0.16,
                           title="The contrastive loss, repeated on every encoder (SLAKE)",
                           subtitle="Contrastive head minus standard multimodal head, in percentage points. "
                                    "Lines are 95% intervals.")
    acc = [cells[f"slake__{k}"]["differences"]["contrastive - multimodal"] for k in keys]
    rows = [[(100 * v["accuracy_diff"], *(100 * x for x in v["accuracy_diff_ci95"])) for v in acc]]
    titles = ["Test accuracy"]
    if masking is not None:
        gap = [masking["encoders"][k]["contrastive_minus_multimodal_gap"] for k in keys]
        rows.append([(100 * v["value"], *(100 * x for x in v["ci95"])) for v in gap])
        titles.append("Masking test: gap between named and control region")
    reach = max(abs(x) for panel in rows for _, lo, hi in panel for x in (lo, hi))
    symmetric_axis(axes[:len(rows)], reach)
    limit = axes[0].get_xlim()[1]
    for ax, panel, name in zip(axes, rows, titles):
        panel_title(ax, name)
        for row, (value, lo, hi) in enumerate(panel):
            interval_row(ax, row, value, lo, hi, pad=0.03 * limit)
    encoder_axis(axes[0], keys)
    fig.text(0.5 * (axes[0].get_position().x0 + axes[-1].get_position().x1), 0.16 / height,
             "0 = same as the standard multimodal head", ha="center", color=MUTED, fontsize=10)
    save(fig, "fig9_contrastive")


def figure_prior_groups(cells, key):
    """Question-only and multimodal accuracy, by how consistently the same question was answered in training."""
    width, height = 10.0, 4.15
    groups = [("training answers: always the same", "Training answer always the same"),
              ("training answers: top answer 50 to 99%", "Top training answer 50 to 99%"),
              ("training answers: top answer below 50%", "Top training answer below 50%"),
              ("prior: question not in training set", "Question not seen in training")]
    fig, axes = new_figure(width, height, left=2.55, right=0.35, ncols=3, header=1.75, wspace=0.10,
                           title="Where does the image help?",
                           subtitle=f"{ENCODERS[key]['label']}. Test questions grouped by how the same question was "
                                    "answered in training (training data only).")
    fig.text(0.15 / width, 1 - 0.84 / height, "n = test questions in the group. Groups with few questions, as on "
             "VQA-RAD, are too small to read much into.", fontsize=10, color=MUTED, va="center")
    legend_dots(fig, width, height, [(ORANGE, "Question-only"), (BLUE, "Multimodal (image + question)")], y_inch=1.12)
    for ax, d in zip(axes, MAIN_DATASETS):
        a = cells[f"{d}__{key}"]["arms"]
        panel_title(ax, DATASETS[d]["label"])
        percent_axis(ax, step=50)
        ax.set_xlim(-14, 114)
        for row, (name, _) in enumerate(groups):
            q, m = a["question_only"]["by_group"].get(name), a["multimodal"]["by_group"].get(name)
            if q is None:
                continue
            pair_of_dots(ax, row, 100 * q["acc"]["mean"], 100 * m["acc"]["mean"], (ORANGE, BLUE), pad=4.5,
                         fontsize=9.5, overlap=6.0)
            ax.text(1.0, row + 0.5, f"n = {q['n']:,}", transform=ax.get_yaxis_transform(), ha="right",
                    va="center", fontsize=8.5, color=MUTED)       # at the panel's right edge, clear of the dots
    axes[0].set_ylim(len(groups) - 0.25, -0.5)
    axes[0].set_yticks(range(len(groups)))
    axes[0].set_yticklabels([label for _, label in groups])
    save(fig, "fig10_prior_groups")


def figure_longer_training(cells, long_cells, keys):
    """Gain from the image with the standard schedule and with four times longer training."""
    width, height = 10.0, 3.85
    std = cells[f"slake__{keys[0]}"]["settings"]["train"]
    lng = long_cells[f"slake__{keys[0]}"]["settings"]["train"]
    fig, axes = new_figure(width, height, left=1.4, right=0.35, ncols=3, header=1.75, wspace=0.24,
                           title="Does the result depend on how long the answer head is trained?",
                           subtitle="Gain from the image (multimodal minus question-only accuracy), in percentage "
                                    "points. Same network sizes, 10 seeds each.")
    gain = lambda group, d, k: 100 * group[f"{d}__{k}"]["differences"]["multimodal - question_only"]["accuracy_diff"]
    # the comparison split is not drawn; say what happens there, because the largest change is in it
    others = [(d, k) for d in DATASETS if d not in MAIN_DATASETS for k in keys
              if f"{d}__{k}" in cells and f"{d}__{k}" in long_cells]
    if others:
        d, k = max(others, key=lambda x: abs(gain(long_cells, *x) - gain(cells, *x)))
        fig.text(0.15 / width, 1 - 0.84 / height,
                 f"Not shown: {DATASETS[d]['label']}, where the gain of {ENCODERS[k]['label']} moves from "
                 f"{signed(gain(cells, d, k))} to {signed(gain(long_cells, d, k))} (its question-only heads had "
                 "stopped too early).", fontsize=10, color=MUTED, va="center")
    legend_dots(fig, width, height, [
        (BLUE_LIGHT, f"Standard: up to {std['max_epochs']} epochs, patience {std['patience']}"),
        (BLUE_DARK, f"Longer: up to {lng['max_epochs']} epochs, patience {lng['patience']}")], y_inch=1.12)
    values = [gain(g, d, k) for g in (cells, long_cells) for d in MAIN_DATASETS for k in keys]
    floor, limit = -10 * (int(-min(min(values), 0) / 10) + 1), 10 * (int(max(values) / 10) + 1)
    for ax, d in zip(axes, MAIN_DATASETS):
        panel_title(ax, DATASETS[d]["label"])
        ax.set_xlim(floor, limit + 4)
        ax.axvline(0, color=MUTED, linewidth=1.0, zorder=1)
        ticks = list(range(floor, limit + 1, 10))
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:+d}".replace("-", "−") if t else "0" for t in ticks])
        for row, k in enumerate(keys):
            a, b = gain(cells, d, k), gain(long_cells, d, k)
            shift = 0.17
            dot(ax, a, row - shift, BLUE_LIGHT)
            dot(ax, b, row + shift, BLUE_DARK)
            x = max(a, b) + 0.045 * (limit - floor)
            if x < 0.8:                         # a label that would sit on the zero line starts right of it
                x = 0.8
            ax.text(x, row, f"{signed(a)} / {signed(b)}", va="center", fontsize=9.5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    encoder_axis(axes[0], keys)
    save(fig, "fig11_longer_training")


def figure_linear_head(linear, keys):
    """Gain from the image with one linear layer and with the MLP head, split by the kind of answer.

    The dots show the two gains. The number in each row is the tested quantity: the gain with the MLP minus
    the gain with the linear layer, with its own interval (two interval lines that overlap do not show
    that their difference is zero)."""
    width, height = 10.0, 5.55
    cells = linear["cells"]
    fig, axes = new_figure(width, height, left=1.4, right=0.35, ncols=3, header=1.75, wspace=0.24,
                           title="Can the answer head use the image without a hidden layer?",
                           subtitle="Dots: gain from the image (multimodal minus question-only accuracy), in "
                                    "percentage points, with 95% intervals.")
    fig.text(0.15 / width, 1 - 0.84 / height, "Numbers: MLP gain minus linear gain, with its 95% interval. Same "
             "embeddings, schedule and seeds; each kind of head has its own tuning.",
             fontsize=10, color=MUTED, va="center")
    legend_dots(fig, width, height, [(BLUE_LIGHT, "One linear layer (no hidden layer)"),
                                     (BLUE_DARK, "MLP (the answer head of the benchmark)")], y_inch=1.12)
    blocks = [("yes/no", "Yes/no answers"), ("other", "Other answers")]
    step = len(keys) + 1.4                         # rows from the start of one block to the start of the next
    group_of = lambda d, k, group: cells[f"{d}__{k}"]["groups"][group]
    ends = [100 * v for d in MAIN_DATASETS for k in keys for group, _ in blocks for head in ("linear", "mlp")
            for v in group_of(d, k, group)["gain_from_image"][head]["ci95"]]
    floor, limit = -20 * (int(-min(min(ends), 0) / 20) + 1), 20 * (int(max(ends) / 20) + 1)
    room = 0.5 * (limit - floor)                   # space right of the last tick for the numbers
    plain = lambda v: ("0.0" if f"{v:.1f}" == "-0.0" else f"{v:.1f}").replace("-", "−")
    for ax, d in zip(axes, MAIN_DATASETS):
        panel_title(ax, DATASETS[d]["label"])
        ax.set_xlim(floor, limit + room)
        ax.axvline(0, color=MUTED, linewidth=1.0, zorder=1)
        ticks = list(range(floor, limit + 1, 20))
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:+d}".replace("-", "−") if t else "0" for t in ticks])
        for b, (group, label) in enumerate(blocks):
            g0 = group_of(d, keys[0], group)
            ax.text(floor, b * step - 0.95, f"{label}: {g0['n']:,} questions, {g0['n_images']:,} images",
                    fontsize=9.5, color=MUTED, va="center",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
            for i, k in enumerate(keys):
                g, row, right = group_of(d, k, group), b * step + i, []
                for head, color, shift in (("linear", BLUE_LIGHT, -0.19), ("mlp", BLUE_DARK, 0.19)):
                    gain = g["gain_from_image"][head]
                    low, high = (100 * v for v in gain["ci95"])
                    ax.plot([low, high], [row + shift, row + shift], color=color, linewidth=1.8,
                            solid_capstyle="round", zorder=2)
                    dot(ax, 100 * gain["diff"], row + shift, color)
                    right.append(max(high, 100 * gain["diff"]))
                more = g["gain_difference"]
                ax.text(max(max(right), 0) + 0.04 * (limit - floor), row,
                        f"{signed(100 * more['diff'])} [{plain(100 * more['ci95'][0])}, {plain(100 * more['ci95'][1])}]",
                        va="center", fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    rows = [b * step + i for b in range(len(blocks)) for i in range(len(keys))]
    axes[0].set_ylim(rows[-1] + 0.6, -1.5)
    axes[0].set_yticks(rows)
    axes[0].set_yticklabels([ENCODERS[k]["label"] for k in keys] * len(blocks))
    save(fig, "fig12_linear_head")


def figure_attention_head(attention, keys):
    """Gain from the image for the three heads (linear, MLP, attention over the patch tokens), all questions
    and yes/no questions. The number in each row is the tested quantity: attention minus MLP accuracy."""
    width, height = 10.0, 5.55
    cells = attention["cells"]
    fig, axes = new_figure(width, height, left=1.4, right=0.35, ncols=3, header=1.75, wspace=0.24,
                           title="Does an answer head that sees the patches use the image more?",
                           subtitle="Dots: gain from the image (each head's accuracy minus that of the question-only "
                                    "MLP), in percentage points, with 95% intervals.")
    fig.text(0.15 / width, 1 - 0.84 / height, "Numbers: attention head minus MLP, accuracy, with its 95% interval. "
             "Same frozen encoders, longer schedule and seeds.", fontsize=10, color=MUTED, va="center")
    heads = (("linear", BLUE_LIGHT, "One linear layer"), ("mlp", BLUE_DARK, "MLP"),
             ("attention", ATTENTION, "Attention over the patch tokens"))
    legend_dots(fig, width, height, [(c, name) for _, c, name in heads], y_inch=1.12)
    blocks = [("all", "All questions"), ("yes/no", "Yes/no answers")]
    step = len(keys) + 1.4
    group_of = lambda d, k, group: cells[f"{d}__{k}"]["groups"][group]
    ends = [100 * v for d in MAIN_DATASETS for k in keys for group, _ in blocks for head, _, _ in heads
            for v in group_of(d, k, group)["gain_from_image"][head]["ci95"]]
    floor, limit = -20 * (int(-min(min(ends), 0) / 20) + 1), 20 * (int(max(ends) / 20) + 1)
    room = 0.5 * (limit - floor)
    plain = lambda v: ("0.0" if f"{v:.1f}" == "-0.0" else f"{v:.1f}").replace("-", "−")
    for ax, d in zip(axes, MAIN_DATASETS):
        panel_title(ax, DATASETS[d]["label"])
        ax.set_xlim(floor, limit + room)
        ax.axvline(0, color=MUTED, linewidth=1.0, zorder=1)
        ticks = list(range(floor, limit + 1, 20))
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:+d}".replace("-", "−") if t else "0" for t in ticks])
        for b, (group, label) in enumerate(blocks):
            g0 = group_of(d, keys[0], group)
            ax.text(floor, b * step - 0.95, f"{label}: {g0['n']:,} questions, {g0['n_images']:,} images",
                    fontsize=9.5, color=MUTED, va="center",
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.0})
            for i, k in enumerate(keys):
                g, row, right = group_of(d, k, group), b * step + i, []
                for (head, color, _), shift in zip(heads, (-0.24, 0.0, 0.24)):
                    gain = g["gain_from_image"][head]
                    low, high = (100 * v for v in gain["ci95"])
                    ax.plot([low, high], [row + shift, row + shift], color=color, linewidth=1.6,
                            solid_capstyle="round", zorder=2)
                    ax.scatter([100 * gain["diff"]], [row + shift], s=60, color=color, edgecolor="white",
                               linewidth=1.2, zorder=3)
                    right.append(max(high, 100 * gain["diff"]))
                more = g["attention_minus_mlp"]
                ax.text(max(max(right), 0) + 0.04 * (limit - floor), row,
                        f"{signed(100 * more['diff'])} [{plain(100 * more['ci95'][0])}, {plain(100 * more['ci95'][1])}]",
                        va="center", fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    rows = [b * step + i for b in range(len(blocks)) for i in range(len(keys))]
    axes[0].set_ylim(rows[-1] + 0.6, -1.5)
    axes[0].set_yticks(rows)
    axes[0].set_yticklabels([ENCODERS[k]["label"] for k in keys] * len(blocks))
    save(fig, "fig13_attention_head")


def figure_attention_masking(result, keys):
    """Left: masking gap of the MLP and the attention head. Right: does the question move the attention head's
    attention towards the region it is about (compared with the other questions about the same image)?"""
    enc = result["encoders"]
    keys = [k for k in keys if k in enc]
    width, height = 10.0, 3.0 + 0.5 * len(keys)
    fill = next(iter(result["encoders"][keys[0]]["heads"]["attention"]["by_fill"]))
    fig, axes = new_figure(width, height, left=1.4, right=0.35, ncols=2, header=1.75, bottom=0.75, wspace=0.30,
                           title="Masking gap, and where the attention head looks (SLAKE)",
                           subtitle="Test questions whose question or answer names a boxed region. Lines are 95% "
                                    "intervals.")
    legend_dots(fig, width, height, [(BLUE_DARK, "MLP (longer schedule)"),
                                     (ATTENTION, "Attention head (right: region named in the question)"),
                                     (ATTENTION_LIGHT, "Right: region named only in the answer")],
                y_inch=1.12)
    plain = lambda v: ("0.0" if f"{v:.1f}" == "-0.0" else f"{v:.1f}").replace("-", "−")

    # left: masking gap (points)
    ax = axes[0]
    panel_title(ax, f"Masking gap: attention head vs MLP ({fill} fill)")
    rows = [(enc[k]["heads"]["mlp_long"]["by_fill"][fill], enc[k]["heads"]["attention"]["by_fill"][fill],
             enc[k]["attention_minus_mlp_long"][fill]["gap"]) for k in keys]
    ends = [100 * v for a, b, _ in rows for v in (*a["gap_ci95"], *b["gap_ci95"])]
    floor, limit = -2 * (int(-min(min(ends), 0) / 2) + 1), 2 * (int(max(ends) / 2) + 1)
    ax.set_xlim(floor, limit + 0.45 * (limit - floor))
    ax.axvline(0, color=MUTED, linewidth=1.0, zorder=1)
    ticks = list(range(floor, limit + 1, 2))
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:+d}".replace("-", "−") if t else "0" for t in ticks])
    for row, (mlp, att, diff) in enumerate(rows):
        for r, color, shift in ((mlp, BLUE_DARK, -0.17), (att, ATTENTION, 0.17)):
            low, high = (100 * v for v in r["gap_ci95"])
            ax.plot([low, high], [row + shift, row + shift], color=color, linewidth=1.8, solid_capstyle="round", zorder=2)
            dot(ax, 100 * r["gap"]["mean"], row + shift, color)
        right = max(100 * mlp["gap_ci95"][1], 100 * att["gap_ci95"][1])
        ax.text(right + 0.04 * (limit - floor), row,
                f"{signed(100 * diff['value'])} [{plain(100 * diff['ci95'][0])}, {plain(100 * diff['ci95'][1])}]",
                va="center", fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    ax.annotate("Percentage points. Numbers: attention minus MLP.", xy=(0, 0), xycoords="axes fraction",
                xytext=(0, -26), textcoords="offset points", fontsize=9, color=MUTED, va="top")

    # right: attention on the region, question about it / other questions about the same image
    ax = axes[1]
    panel_title(ax, "Attention share on the region: its question ÷ other questions")
    parts = [("named_in_question", ATTENTION, -0.17), ("named_only_in_answer", ATTENTION_LIGHT, 0.17)]
    looks = {k: {p: enc[k]["where_attention_looks"][p]["other_questions_same_region"]["ratio"] for p, _, _ in parts}
             for k in keys}
    ends = [v for k in keys for p, _, _ in parts for v in looks[k][p]["ci95"]]
    lo_lim, hi_lim = min(0.8, 0.1 * int(10 * min(ends))), 0.1 * (int(10 * max(ends)) + 1)
    ax.set_xlim(lo_lim, hi_lim + 0.35 * (hi_lim - lo_lim))
    ax.axvline(1.0, color=MUTED, linewidth=1.0, zorder=1)
    ticks = [round(lo_lim + 0.2 * i, 1) for i in range(int((hi_lim - lo_lim) / 0.2 + 1e-9) + 1)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.1f}" for t in ticks])
    for row, k in enumerate(keys):
        for p, color, shift in parts:
            v = looks[k][p]
            low, high = v["ci95"]
            ax.plot([low, high], [row + shift, row + shift], color=color, linewidth=1.8, solid_capstyle="round", zorder=2)
            dot(ax, v["value"], row + shift, color)
            ax.text(high + 0.03 * (hi_lim - lo_lim), row + shift, f"{v['value']:.2f}", va="center",
                    fontsize=9, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
    ax.annotate("1 = the same share as the other questions about the image", xy=(0, 0), xycoords="axes fraction",
                xytext=(0, -26), textcoords="offset points", fontsize=9, color=MUTED, va="top")
    encoder_axis(axes[0], keys)
    save(fig, "fig14_attention_masking")


def figure_attention_examples(key, n=3):
    """Attention maps of the attention head (mean over the 10 seeds and the 4 attention heads) for a question
    that names a region and for another question about the same image. The examples are the first n test
    images (in test order) that have such a pair; they are not chosen by their result."""
    from PIL import Image
    path = BENCH_DIR / "attention_masking" / f"slake__{key}.npz"
    if not path.exists():
        return
    d = np.load(path)
    rows = load_rows("slake")["test"]
    ev_item, ev_set, ev_linked, maps = d["ev_item"], d["ev_set"], d["ev_linked"], d["attention_map"]
    chosen, seen = [], set()
    for r in np.flatnonzero(ev_linked):
        i, t = ev_item[r], ev_set[r]
        others = np.flatnonzero(~ev_linked & (ev_set == t))
        if not d["named_in_question"][i] or d["set_img"][t] in seen or not len(others):
            continue
        seen.add(d["set_img"][t])
        chosen.append((r, others[0]))
        if len(chosen) == n:
            break
    grid = int(round(maps.shape[1] ** 0.5))
    width, height = 10.0, 1.4 + 3.35 * len(chosen)
    fig, axes = plt.subplots(len(chosen), 3, figsize=(width, height))
    fig.subplots_adjust(left=0.02, right=0.98, top=1 - 1.5 / height, bottom=0.02, hspace=0.42, wspace=0.05)
    fig.text(0.15 / width, 1 - 0.30 / height, f"Where does the attention head look? ({ENCODERS[key]['label']}, SLAKE)",
             fontsize=14, fontweight="bold", va="center")
    fig.text(0.15 / width, 1 - 0.62 / height, "Mean attention over 10 seeds and 4 attention heads. The first "
             f"{len(chosen)} test images with a question naming a boxed region; not chosen by result.",
             fontsize=10, color=MUTED, va="center")
    wrap = lambda text: "\n".join([text[:46], text[46:92]]).strip() if len(text) > 46 else text
    for row, (r_named, r_other) in enumerate(chosen):
        t = ev_set[r_named]
        with Image.open(SLAKE_DIR / "imgs" / str(d["set_img"][t])) as im:
            pixels = np.asarray(im.convert("L"))
        size = pixels.shape[0]
        boxes = json.loads(str(d["set_boxes"][t]))
        panels = [(None, f"Image, named region: {str(d['set_labels'][t]).replace('|', ', ')}"),
                  (r_named, rows[ev_item[r_named]]["question"]), (r_other, rows[ev_item[r_other]]["question"])]
        for col, (r, text) in enumerate(panels):
            ax = axes[row][col] if len(chosen) > 1 else axes[col]
            ax.imshow(pixels, cmap="gray", extent=(0, size, size, 0))
            if r is not None:
                ax.imshow(maps[r].reshape(grid, grid), cmap="magma", alpha=0.55, extent=(0, size, size, 0),
                          interpolation="nearest")
                share = 100 * float((maps[r] * d["patch_cover"][t]).sum())
                text = f"{wrap(text)}\nshare on the region {share:.0f}%"
            for x0, y0, x1, y1 in boxes:
                ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#4fd1ff", linewidth=1.4))
            ax.set_title(text, fontsize=9, loc="left")
            ax.set_xticks([]); ax.set_yticks([])
            for side in ax.spines.values():
                side.set_visible(False)
    save(fig, "fig15_attention_examples")


def figure_pooled_attention(attention, masking, keys):
    """SLAKE: the attention head with and without the pooled image vector, next to the MLP. Left: accuracy minus
    the MLP. Middle: masking gap. Right: attention share on the region named in the question (its question
    divided by the other questions about the same image)."""
    cells, enc = attention["cells"], masking["encoders"]
    keys = [k for k in keys if f"slake__{k}" in cells and "hybrid" in cells[f"slake__{k}"]["groups"]["all"]["acc"]
            and k in enc and "hybrid" in enc[k]["heads"]]
    if not keys:
        return
    width, height = 11.0, 2.6 + 0.8 * len(keys)
    fill = next(iter(enc[keys[0]]["heads"]["hybrid"]["by_fill"]))
    fig, axes = new_figure(width, height, left=1.4, right=0.35, ncols=3, header=1.75, bottom=0.75, wspace=0.34,
                           title="What the pooled image vector adds to the attention head (SLAKE)",
                           subtitle="Same frozen encoders, longer schedule and seeds. Dots: mean over 10 seeds; "
                                    "lines: 95% intervals.")
    legend_dots(fig, width, height, [(BLUE_DARK, "MLP (pooled image vector)"),
                                     (ATTENTION, "Attention over the patch tokens"),
                                     (HYBRID, "Pooled vector + attention")], y_inch=1.12)

    def points(v, label=False):
        if label:
            return signed(v)
        return "0" if round(v) == 0 else f"{round(v):+d}".replace("-", "−")

    def ratio(v, label=False):
        return f"{v:.2f}" if label else f"{v:.1f}"

    def panel(ax, title, note, rows, reference, step, fmt):
        """rows[i] = [(value, low, high, colour), ...] for encoder i, drawn one under the other."""
        ends = [v for row in rows for value, low, high, _ in row for v in (low, high, value)] + [reference]
        lo, hi = step * np.floor(min(ends) / step), step * np.ceil(max(ends) / step)
        ax.set_xlim(lo, hi + 0.32 * (hi - lo))
        ticks = np.arange(lo, hi + step / 2, step)
        ax.set_xticks(ticks)
        ax.set_xticklabels([fmt(t) for t in ticks])
        ax.axvline(reference, color=MUTED, linewidth=1.0, zorder=1)
        panel_title(ax, title)
        for i, row in enumerate(rows):
            shifts = np.linspace(-0.24, 0.24, len(row))
            for (value, low, high, color), shift in zip(row, shifts):
                ax.plot([low, high], [i + shift, i + shift], color=color, linewidth=1.8, solid_capstyle="round", zorder=2)
                ax.scatter([value], [i + shift], s=55, color=color, edgecolor="white", linewidth=1.2, zorder=3)
                ax.text(high + 0.03 * (hi - lo), i + shift, fmt(value, True), va="center", fontsize=8.5,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})
        ax.annotate(note, xy=(0, 0), xycoords="axes fraction", xytext=(0, -26), textcoords="offset points",
                    fontsize=9, color=MUTED, va="top")

    acc = []
    for k in keys:
        g = cells[f"slake__{k}"]["groups"]["all"]
        acc.append([(100 * g[name]["diff"], *(100 * v for v in g[name]["ci95"]), color)
                    for name, color in (("attention_minus_mlp", ATTENTION), ("hybrid_minus_mlp", HYBRID))])
    panel(axes[0], "Accuracy minus the MLP", "Percentage points; 0 = the MLP.", acc, 0.0, 2, points)

    gaps = []
    for k in keys:
        heads = enc[k]["heads"]
        gaps.append([(100 * heads[h]["by_fill"][fill]["gap"]["mean"], *(100 * v for v in heads[h]["by_fill"][fill]["gap_ci95"]),
                      color) for h, color in (("mlp_long", BLUE_DARK), ("attention", ATTENTION), ("hybrid", HYBRID))])
    panel(axes[1], f"Masking gap ({fill} fill)", "Percentage points, as in fig8.", gaps, 0.0, 2, points)

    looks = []
    for k in keys:
        row = []
        for name, color in (("where_attention_looks", ATTENTION), ("where_hybrid_looks", HYBRID)):
            r = enc[k][name]["named_in_question"]["other_questions_same_region"]["ratio"]
            row.append((r["value"], *r["ci95"], color))
        looks.append(row)
    panel(axes[2], "Attention share on the named region", "Its question ÷ other questions about the image;\n"
          "region named in the question.", looks, 1.0, 0.2, ratio)
    encoder_axis(axes[0], keys)
    save(fig, "fig16_pooled_attention")


def main():
    metrics = json.loads((BENCH_DIR / "benchmark_metrics.json").read_text(encoding="utf-8"))
    cells = metrics["cells"]
    keys = [k for k in ENCODERS if all(f"{d}__{k}" in cells for d in MAIN_DATASETS)]
    figure_grid(cells, keys)
    figure_image_gain(cells, keys)
    figure_pair_test(cells, keys)
    path = BENCH_DIR / "masking_metrics.json"
    masking = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if masking is not None:
        figure_masking(masking, keys)
    figure_contrastive(cells, masking, keys)
    figure_prior_groups(cells, keys[0])
    long_cells = metrics.get("cells_longer_training", {})
    if all(f"{d}__{k}" in long_cells for d in MAIN_DATASETS for k in keys):
        figure_longer_training(cells, long_cells, keys)
    path = BENCH_DIR / "linear_head_metrics.json"
    linear = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if linear is not None and all(f"{d}__{k}" in linear["cells"] for d in MAIN_DATASETS for k in keys):
        figure_linear_head(linear, keys)
    path = BENCH_DIR / "attention_head_metrics.json"
    attention = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if attention is not None and all(f"{d}__{k}" in attention["cells"] for d in MAIN_DATASETS for k in keys):
        figure_attention_head(attention, keys)
    path = BENCH_DIR / "attention_masking_metrics.json"
    if path.exists():
        figure_attention_masking(json.loads(path.read_text(encoding="utf-8")), keys)
        figure_attention_examples(keys[0])
        if attention is not None:
            figure_pooled_attention(attention, json.loads(path.read_text(encoding="utf-8")), keys)
    print("figures written to", FIG_DIR)


if __name__ == "__main__":
    main()
