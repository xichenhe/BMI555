"""
Figures for the final presentation that do not exist yet in results\\presentation.

Reads only; writes to presentation\\figures. Nothing in code\\, results\\, features\\ or datasets\\ is changed.

    crop_pipeline.png             the pipeline diagram of the BiomedCLIP overview card (cropped, not redrawn)
    crop_answer_type_yesno.png    top row of chart_accuracy_by_answer_type.png (cropped)
    crop_answer_type_other.png    its title and legend + bottom row (cropped and stacked)
    crop_attention_examples.png   the first two rows of fig15_attention_examples.png (cropped)
    chart_pair_test.png           pair test, MLP head, long schedule (new, plain Matplotlib)
    chart_masking.png             masking gap, MLP head and attention head, three fills (new, plain Matplotlib)
    chart_accuracy_with_vqa_med.png, crop_answer_type_yesno_with_vqa_med.png, crop_answer_type_other_with_vqa_med.png
                                  the three-dataset accuracy charts with one more panel for VQA-Med 2019
                                  (the existing PNG plus a new panel in the same style, not a redraw)

Run from the FinalProject folder with any Python that has matplotlib and pillow:
    python presentation\\make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PRES = ROOT / "results" / "presentation"
BENCH = ROOT / "results" / "benchmark"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

ENCODERS = (("biomedclip", "BiomedCLIP"), ("pubmedclip", "PubMedCLIP"), ("clip", "CLIP\n(OpenAI)"), ("siglip2", "SigLIP 2"))
ORANGE, SKY, BLUE, PURPLE = "#E69F00", "#56B4E9", "#0072B2", "#CC79A7"

# the look of code\15_matplotlib_charts.py (the charts the team accepted)
plt.rcdefaults()
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 9.5, "figure.titlesize": 12,
                     "axes.axisbelow": True, "grid.color": "0.85", "grid.linewidth": 0.6, "savefig.dpi": 300})
BAR = {"edgecolor": "black", "linewidth": 0.6}
ERR = {"ecolor": "black", "elinewidth": 0.8, "capsize": 2, "capthick": 0.8}


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------------------------
# Crops of existing figures
# ---------------------------------------------------------------------------------------------
def crops():
    card = Image.open(PRES / "model_biomedclip.png").convert("RGB")          # 3600 x 2025
    card.crop((130, 455, 3470, 1255)).save(OUT / "crop_pipeline.png")

    # the three-dataset chart, and the four-dataset one (suffix _4) once code\\15_matplotlib_charts.py has written it
    for suffix in ("", "_4"):
        source = PRES / f"chart_accuracy_by_answer_type{suffix}.png"
        if not source.exists():
            continue
        chart = Image.open(source).convert("RGB")                                # 3600 x 2280 for three datasets
        w, h = chart.size
        top_end = round(h * 0.535)
        chart.crop((0, 0, w, top_end)).save(OUT / f"crop_answer_type_yesno{suffix}.png")
        header_end = round(h * 0.105)
        bottom_start = round(h * 0.565)
        header = chart.crop((0, 0, w, header_end))
        bottom = chart.crop((0, bottom_start, w, h))
        stacked = Image.new("RGB", (w, header.height + bottom.height), "white")
        stacked.paste(header, (0, 0))
        stacked.paste(bottom, (0, header.height))
        stacked.save(OUT / f"crop_answer_type_other{suffix}.png")

    examples = Image.open(BENCH / "figures" / "fig15_attention_examples.png").convert("RGB")   # 2000 x 2290
    examples.crop((70, 220, 1930, 1545)).save(OUT / "crop_attention_examples.png")
    print("crops written")


# ---------------------------------------------------------------------------------------------
# Pair test (MLP head, long schedule)
# ---------------------------------------------------------------------------------------------
def pair_test():
    attention = load(BENCH / "attention_head_metrics.json")["cells"]
    bench = load(BENCH / "benchmark_metrics.json")["cells"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.985, top=0.74, bottom=0.14, wspace=0.05)
    x = np.arange(len(ENCODERS))
    width = 0.34
    for ax, (dataset, name) in zip(axes, (("slake", "SLAKE"), ("path_vqa", "PathVQA"))):
        acc, pair, lo, hi = [], [], [], []
        for key, _ in ENCODERS:
            cell = attention[f"{dataset}__{key}"]["pair_test"]["mlp"]
            acc.append(100 * cell["accuracy_on_these_items"]["mean"])
            pair.append(100 * cell["pair_accuracy"]["mean"])
            lo.append(100 * cell["pair_accuracy_ci95"][0])
            hi.append(100 * cell["pair_accuracy_ci95"][1])
        acc, pair, lo, hi = map(np.array, (acc, pair, lo, hi))
        ax.bar(x - width / 2, acc, width, color=SKY, label="Accuracy on these questions", **BAR)
        ax.bar(x + width / 2, pair, width, yerr=[pair - lo, hi - pair], color=BLUE, error_kw=ERR,
               label="Pair accuracy (both answers right)", **BAR)
        ax.plot(x + width / 2, acc ** 2 / 100, linestyle="none", marker="D", markersize=5, markerfacecolor="white",
                markeredgecolor="black", zorder=5, label="Accuracy squared (if the two answers were independent)")
        data = bench[f"{dataset}__biomedclip"]["data"]["pair_test"]
        ceiling = 100 * data["reference_answer_rule"]["pair_accuracy"]
        ax.axhline(ceiling, color="black", linestyle="--", linewidth=0.9,
                   label="Best possible pair accuracy (reference-answer rule)")
        for xi, a, p in zip(x, acc, pair):
            ax.text(xi - width / 2, a + 1.5, f"{a:.1f}", ha="center", va="bottom", fontsize=8.5)
            ax.text(xi + width / 2, 5, f"{p:.1f}", ha="center", va="center", fontsize=8.5, color="white")
        ax.set_title(f"{name}: {data['items_with_partner']:,} questions, {data['pairs']:,} pairs")
        ax.set_xticks(x, [label for _, label in ENCODERS])
        ax.set_ylim(0, 108)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="y")
        print("pair test", dataset, "acc", np.round(acc, 1), "pair", np.round(pair, 1), "lo", np.round(lo, 1),
              "hi", np.round(hi, 1), "acc^2", np.round(acc ** 2 / 100, 1), "ceiling", round(ceiling, 1))
    axes[0].set_ylabel("Percent")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(t) for t in ("Accuracy on these questions", "Pair accuracy (both answers right)",
                                       "Accuracy squared (if the two answers were independent)",
                                       "Best possible pair accuracy (reference-answer rule)")]
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper center",
               bbox_to_anchor=(0.5, 0.915), ncol=2, frameon=True)
    fig.suptitle("Pair test, MLP head: same question, two test images, two different correct answers\n"
                 "(bars: mean over 10 training seeds; error bars: 95% interval of the pair accuracy)", y=0.995)
    fig.savefig(OUT / "chart_pair_test.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# Masking test (MLP head and attention head, three fills)
# ---------------------------------------------------------------------------------------------
def masking():
    data = load(BENCH / "attention_masking_metrics.json")
    fills = (("mean colour", "Box filled with the mean colour (main analysis)"), ("black", "Box filled with black"),
             ("mid-grey", "Box filled with mid-grey"))
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.3), sharey=True)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.74, bottom=0.135, wspace=0.05)
    y = np.arange(len(ENCODERS))[::-1]
    for ax, (fill, title) in zip(axes, fills):
        for head, offset, marker, face, label in (("mlp_long", 0.16, "o", "black", "MLP head"),
                                                  ("attention", -0.16, "s", "white", "Attention head")):
            gap, lo, hi = [], [], []
            for key, _ in ENCODERS:
                cell = data["encoders"][key]["heads"][head]["by_fill"][fill]
                gap.append(100 * cell["gap"]["mean"])
                lo.append(100 * cell["gap_ci95"][0])
                hi.append(100 * cell["gap_ci95"][1])
            gap, lo, hi = map(np.array, (gap, lo, hi))
            ax.errorbar(gap, y + offset, xerr=[gap - lo, hi - gap], fmt=marker, color="black", markerfacecolor=face,
                        markeredgecolor="black", markersize=7, elinewidth=1.0, capsize=3, label=label)
            print("masking", fill, head, "gap", np.round(gap, 1), "lo", np.round(lo, 1), "hi", np.round(hi, 1))
        ax.axvline(0, color="black", linestyle="--", linewidth=0.9)
        ax.set_title(title)
        ax.set_xlim(-4, 11.5)
        ax.set_xticks(range(-4, 11, 2))
        ax.set_ylim(-0.6, len(ENCODERS) - 0.4)
        ax.grid(axis="x")
        ax.set_xlabel("Gap (percentage points)")
    axes[0].set_yticks(y, [label.replace("\n", " ") for _, label in ENCODERS])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.915), ncol=2, frameon=True)
    n = data["data"]["linked_items"] - 1
    fig.suptitle("Masking test on SLAKE: extra fall in the probability of the correct answer when the named region\n"
                 f"is covered, compared with a control region of the same size ({n} questions; points: mean over 10 seeds; "
                 "bars: 95% interval)", y=0.995)
    fig.savefig(OUT / "chart_masking.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------
# VQA-Med 2019 (from the cells written so far)
# ---------------------------------------------------------------------------------------------
def panel_frames(path):
    """Pixel positions of the boxed axes in an existing chart: (image size, rows of the frame, columns of the frames)."""
    grey = np.asarray(Image.open(path).convert("L"))
    dark = grey < 90
    height, width = dark.shape

    def runs(index):
        out, start, prev = [], None, None
        for i in index:
            if start is None:
                start = prev = i
            elif i == prev + 1:
                prev = i
            else:
                out.append((start + prev) / 2 + 0.5)
                start = prev = i
        if start is not None:
            out.append((start + prev) / 2 + 0.5)
        return out

    rows = runs(np.where(dark.sum(axis=1) > 0.5 * width)[0])
    top, bottom = rows[0], rows[-1]
    columns = runs(np.where(dark[int(top):int(bottom) + 1].sum(axis=0) > 0.97 * (bottom - top))[0])
    assert len(rows) == 2 and len(columns) == 6, (path, rows, columns)
    return (width, height), (top, bottom), columns


def vqa_med_numbers(group):
    """VQA-Med 2019, long schedule: {head: [(mean, sd) per encoder]} in percent, and the number of questions.

    All four heads once attention_head_metrics.json holds the dataset; until then question-only, linear and MLP
    from linear_head_metrics.json (the attention head is still training)."""
    all_heads = load(BENCH / "attention_head_metrics.json")["cells"]
    linear = load(BENCH / "linear_head_metrics.json")["cells"]
    out = {}
    if all(f"vqa_med__{key}" in all_heads for key, _ in ENCODERS):
        cells = [all_heads[f"vqa_med__{key}"]["groups"][group] for key, _ in ENCODERS]
        for head in ("question_only", "linear", "mlp", "attention"):
            out[head] = [(100 * c["acc"][head]["mean"], 100 * c["acc"][head]["sd"]) for c in cells]
    else:
        cells = [linear[f"vqa_med__{key}"]["groups"][group] for key, _ in ENCODERS]
        for head, model, arm in (("question_only", "mlp", "question_only"), ("linear", "linear", "multimodal"),
                                 ("mlp", "mlp", "multimodal")):
            out[head] = [(100 * c[model][arm]["mean"], 100 * c[model][arm]["sd"]) for c in cells]
    return out, cells[0]["n"]


def with_vqa_med_panel():
    """The three-dataset accuracy charts with one more panel for VQA-Med 2019 on the right.

    The existing PNG is not redrawn: the new panel is drawn with the same style, size and bar positions as the
    panels of code\15_matplotlib_charts.py (accuracy_chart) and pasted next to it, axes aligned by pixel.
    Once the four-dataset charts of that script exist (suffix _4), build_content.py uses those instead."""
    jobs = ((PRES / "chart_accuracy.png", "all", "all questions", "chart_accuracy_with_vqa_med.png"),
            (OUT / "crop_answer_type_yesno.png", "yes/no", "yes/no questions", "crop_answer_type_yesno_with_vqa_med.png"),
            (OUT / "crop_answer_type_other.png", "other", "other answers", "crop_answer_type_other_with_vqa_med.png"))
    colours = {"question_only": ORANGE, "linear": SKY, "mlp": BLUE, "attention": PURPLE}
    for source, group, group_name, name in jobs:
        (width, height), (top, bottom), columns = panel_frames(source)
        panel = columns[1] - columns[0]                 # width of one panel, spine to spine
        gap = columns[2] - columns[1]                   # between two panels
        right_margin = width - columns[5]
        start = int(columns[5]) + 8                     # the new picture starts just right of the last frame
        left = columns[5] + gap - start                 # its axes, in pixels of the new picture
        new_width = int(round(left + panel + right_margin))
        dpi = 300
        fig = plt.figure(figsize=(new_width / dpi, height / dpi))
        ax = fig.add_axes([left / new_width, 1 - bottom / height, panel / new_width, (bottom - top) / height])
        numbers, n = vqa_med_numbers(group)
        x = np.arange(len(ENCODERS))
        bar = 0.2
        for h, head in enumerate(("question_only", "linear", "mlp", "attention")):
            if head in numbers:
                ax.bar(x + (h - 1.5) * bar, [v[0] for v in numbers[head]], bar, yerr=[v[1] for v in numbers[head]],
                       color=colours[head], error_kw=ERR, **BAR)
        # no label inside the panel while the attention head is missing (the user's choice, 2026-12-09)
        ax.set_title(f"VQA-Med 2019: {group_name} (n = {n:,})")
        ax.set_xticks(x, [label for _, label in ENCODERS])
        ax.set_xlim(-0.59, 3.59)                        # as with four bars per encoder
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
        ax.tick_params(labelleft=False)
        ax.grid(axis="y")
        extra = OUT / ("_panel_" + name)
        fig.savefig(extra, dpi=dpi)
        plt.close(fig)
        canvas = Image.new("RGB", (start + new_width, height), "white")
        canvas.paste(Image.open(source).convert("RGB"), (0, 0))
        canvas.paste(Image.open(extra).convert("RGB"), (start, 0))
        canvas.save(OUT / name)
        extra.unlink()


if __name__ == "__main__":
    crops()
    pair_test()
    masking()
    with_vqa_med_panel()
    print("figures in", OUT)
