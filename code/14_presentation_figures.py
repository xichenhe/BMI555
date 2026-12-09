"""
Step 14. Figures for the presentation.

Part A. Results of the 12 runs (4 frozen encoders x 3 datasets), read from attention_head_metrics.json.
These three are the first version, kept in results\presentation\old_style; the charts for the
presentation are drawn in plain Matplotlib by step 15.
    results_accuracy          test accuracy of the four answer heads, all questions
    results_by_answer_type    the same for yes/no questions and for all other answers
    results_attention_vs_mlp  attention head minus MLP with 95% intervals (all, yes/no, other)

Part B. One overview image per model:
    model_<encoder>           the four frozen encoders (facts from the model cards and configuration files
                              stored with the weights in models\\, parameters counted from the weight files)
    head_<name>               the answer heads trained on top of them

Same colours as the figures of step 9. Written to results\\presentation as PNG (300 dpi) and PDF.

Run from the FinalProject folder (after steps 7, 10, 11 and 12):
    .venv\\Scripts\\python.exe code\\14_presentation_figures.py
"""
import importlib.util
import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bench_common import BENCH_DIR, DATASETS, ENCODERS, FEATURE_DIR, RESULT_DIR, SLAKE_DIR
from bench_common import FIGURE_DATASETS as MAIN_DATASETS      # the three datasets of the first 12 runs

spec = importlib.util.spec_from_file_location("step9", HERE / "09_make_benchmark_figures.py")
step9 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step9)
INK, MUTED, GRID, AXIS = step9.INK, step9.MUTED, step9.GRID, step9.AXIS
signed = step9.signed

OUT_DIR = RESULT_DIR / "presentation"
BAND, PANEL, FROZEN_FACE = "#f6f6f6", "#f5f5f5", "#efefef"

# key, colour, marker, name. Colours as in step 9 (checked together for colour-blind safety; the two light
# ones have low contrast on white, so every head also has its own marker shape).
HEADS = (("question_only", step9.ORANGE, "D", "Question-only MLP (no image)"),
         ("linear", step9.BLUE_LIGHT, "s", "Linear head"),
         ("mlp", step9.BLUE_DARK, "o", "MLP head"),
         ("attention", step9.ATTENTION, "^", "Attention head"))
HEAD_STYLE = {key: (color, marker) for key, color, marker, _ in HEADS}
HEAD_STYLE["hybrid"] = (step9.HYBRID, "P")

plt.rcParams.update({"font.size": 11, "savefig.dpi": 300})


def save(fig, name):
    (OUT_DIR / name).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.png")
    fig.savefig(OUT_DIR / f"{name}.pdf")
    plt.close(fig)
    print("  ", name)


# =============================================================================================
# Part A. Results of the 12 runs
# =============================================================================================
def panel_grid(nrows, width, height, left, right, header, bottom, title, subtitle, hspace=0.3, wspace=0.16):
    fig, axes = plt.subplots(nrows, 3, figsize=(width, height), sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=left / width, right=1 - right / width, top=1 - header / height,
                        bottom=bottom / height, wspace=wspace, hspace=hspace)
    fig.text(0.15 / width, 1 - 0.32 / height, title, fontsize=15, fontweight="bold", va="center")
    for j, line in enumerate(subtitle):
        fig.text(0.15 / width, 1 - (0.66 + 0.25 * j) / height, line, fontsize=10.5, color=MUTED, va="center")
    for ax in axes.ravel():
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0, labelsize=10.5)
        ax.set_axisbelow(True)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    return fig, axes


def head_legend(fig, width, height, y_inch):
    handles = [Line2D([], [], marker=m, linestyle="", markersize=8.5, markerfacecolor=c, markeredgecolor="white")
               for _, c, m, _ in HEADS]
    fig.legend(handles, [name for *_, name in HEADS], loc="center left", ncols=len(HEADS), frameon=False,
               bbox_to_anchor=(0.05 / width, 1 - y_inch / height), fontsize=10.5, handletextpad=0.2,
               columnspacing=1.8)


def accuracy_figure(cells, keys, groups, name, title, subtitle, xlim, ticks, height):
    """Rows: encoders; four markers per row, one per answer head (mean of the seeds, line = +-1 SD)."""
    width, nrows = 11.0, len(groups)
    header = 0.78 + 0.25 * len(subtitle) + (0.78 if nrows == 1 else 0.98)
    fig, axes = panel_grid(nrows, width, height, left=1.5, right=0.3, header=header, bottom=0.78,
                           title=title, subtitle=subtitle, hspace=0.34)
    head_legend(fig, width, height, y_inch=0.78 + 0.25 * len(subtitle))
    offsets = (-0.3, -0.1, 0.1, 0.3)
    for r, (group, group_label) in enumerate(groups):
        for c, d in enumerate(MAIN_DATASETS):
            ax = axes[r][c]
            for i in range(1, len(keys), 2):
                ax.axhspan(i - 0.5, i + 0.5, color=BAND, zorder=0)
            for i, k in enumerate(keys):
                acc = cells[f"{d}__{k}"]["groups"][group]["acc"]
                for (head, color, marker, _), off in zip(HEADS, offsets):
                    mean, sd = 100 * acc[head]["mean"], 100 * acc[head]["sd"]
                    ax.plot([mean - sd, mean + sd], [i + off, i + off], color=color, linewidth=1.6,
                            solid_capstyle="round", zorder=2)
                    ax.scatter([mean], [i + off], s=58, marker=marker, color=color, edgecolor="white",
                               linewidth=1.0, zorder=3)
            g0 = cells[f"{d}__{keys[0]}"]["groups"][group]
            counts = f"{g0['n']:,} test questions, {g0['n_images']:,} images"
            if nrows == 1:
                ax.text(0, 1.115, DATASETS[d]["label"], transform=ax.transAxes, fontsize=12, fontweight="bold")
                ax.text(0, 1.035, counts, transform=ax.transAxes, fontsize=9.5, color=MUTED)
            else:
                if r == 0:
                    ax.text(0, 1.21, DATASETS[d]["label"], transform=ax.transAxes, fontsize=12, fontweight="bold")
                ax.text(0, 1.045, f"{group_label}: {counts}", transform=ax.transAxes, fontsize=9.5, color=MUTED)
            ax.set_xlim(*xlim)
            ax.set_xticks(ticks)
            ax.set_xticklabels([f"{t}%" for t in ticks])
            if r == nrows - 1:
                ax.set_xlabel("Test accuracy", fontsize=10.5, labelpad=6)
    axes[0][0].set_ylim(len(keys) - 0.5, -0.5)
    axes[0][0].set_yticks(range(len(keys)))
    axes[0][0].set_yticklabels([ENCODERS[k]["label"] for k in keys], fontsize=11.5)
    save(fig, name)


def forest_figure(cells, keys):
    """Attention head minus MLP for the 12 runs: all questions, yes/no questions, other answers."""
    groups = (("all", "All questions"), ("yes/no", "Yes/no questions"), ("other", "Other answers"))
    color = step9.ATTENTION
    block = len(keys) + 1.3
    y_of = lambda b, i: b * block + i
    width, header, bottom, unit = 11.0, 1.62, 0.78, 0.27
    y_top, y_bottom = -1.45, y_of(len(MAIN_DATASETS) - 1, len(keys) - 1) + 0.65
    height = header + bottom + unit * (y_bottom - y_top)
    fig, axes = panel_grid(1, width, height, left=2.05, right=0.3, header=header, bottom=bottom, wspace=0.07,
                           title="Attention head minus MLP head: difference in test accuracy, 12 runs",
                           subtitle=("Percentage points, with 95% intervals (bootstrap over test images and "
                                     "training seeds). Left of 0: the MLP is more accurate.",))
    handles = [Line2D([], [], marker="o", linestyle="-", color=color, markersize=7.5, markerfacecolor=fc,
                      markeredgecolor=color, markeredgewidth=1.5) for fc in (color, "white")]
    fig.legend(handles, ["Interval excludes 0", "Interval includes 0"], loc="center left", ncols=2, frameon=False,
               bbox_to_anchor=(0.05 / width, 1 - 1.03 / height), fontsize=10.5, handletextpad=0.5,
               columnspacing=1.8)
    lows = [100 * cells[f"{d}__{k}"]["groups"][g]["attention_minus_mlp"]["ci95"][0]
            for d in MAIN_DATASETS for k in keys for g, _ in groups]
    highs = [100 * cells[f"{d}__{k}"]["groups"][g]["attention_minus_mlp"]["ci95"][1]
             for d in MAIN_DATASETS for k in keys for g, _ in groups]
    x_low, x_high = -11.0, 9.6
    assert min(lows) > x_low + 0.5 and max(highs) < 6.6, (min(lows), max(highs))   # room for the numbers
    for ax, (group, group_label) in zip(axes[0], groups):
        ax.text(0, 1.012, group_label, transform=ax.transAxes, fontsize=12, fontweight="bold")
        ax.axhspan(y_of(1, 0) - 1.3, y_of(1, len(keys) - 1) + 0.65, color=BAND, zorder=0)
        ax.axvline(0, color=MUTED, linewidth=1.0, zorder=1)
        for b, d in enumerate(MAIN_DATASETS):
            g0 = cells[f"{d}__{keys[0]}"]["groups"][group]
            ax.text(0.015, y_of(b, 0) - 0.88, f"{g0['n']:,} questions", transform=ax.get_yaxis_transform(),
                    fontsize=9, color=MUTED, va="center")
            for i, k in enumerate(keys):
                more = cells[f"{d}__{k}"]["groups"][group]["attention_minus_mlp"]
                value, (low, high) = 100 * more["diff"], (100 * v for v in more["ci95"])
                y = y_of(b, i)
                ax.plot([low, high], [y, y], color=color, linewidth=1.8, solid_capstyle="round", zorder=2)
                excludes = low > 0 or high < 0
                ax.scatter([value], [y], s=50, color=color if excludes else "white", edgecolor=color,
                           linewidth=1.5, zorder=3)
                ax.text(x_high - 0.25, y, signed(value), ha="right", va="center", fontsize=10)
        ax.set_xlim(x_low, x_high)
        ax.set_xticks([-10, -5, 0, 5])
        ax.set_xticklabels(["−10", "−5", "0", "+5"])
        ax.set_xlabel("Attention − MLP (percentage points)", fontsize=10.5, labelpad=6)
    ax0 = axes[0][0]
    ax0.set_ylim(y_bottom, y_top)
    ax0.set_yticks([y_of(b, i) for b in range(len(MAIN_DATASETS)) for i in range(len(keys))])
    ax0.set_yticklabels([ENCODERS[k]["label"] for k in keys] * len(MAIN_DATASETS), fontsize=11)
    for b, d in enumerate(MAIN_DATASETS):
        ax0.text(-0.035, y_of(b, 0) - 0.88, DATASETS[d]["label"], transform=ax0.get_yaxis_transform(),
                 ha="right", va="center", fontsize=12, fontweight="bold")
    save(fig, "old_style/results_attention_vs_mlp")


# =============================================================================================
# Part B. Model overviews (one image each, 12 x 6.75 inches = 16:9)
# =============================================================================================
W, H = 12.0, 6.75
LEFT, RIGHT = 0.55, 11.45


def mix(color, white):
    """The colour mixed with the given share of white."""
    return tuple(v + (1 - v) * white for v in to_rgb(color))


def canvas():
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    fig._fit = []          # (text artist, x0, x1) triples checked by check_fit
    return fig, ax


def card_header(ax, over, title, tagline, chip=None):
    ax.text(LEFT, 6.42, over.upper(), fontsize=8.8, color=MUTED, fontweight="bold", va="center")
    x = LEFT
    if chip:
        ax.scatter([LEFT + 0.17], [6.04], s=290, marker=chip[1], color=chip[0], edgecolor="white", linewidth=1.2,
                   zorder=3)
        x = LEFT + 0.5
    ax.text(x, 6.03, title, fontsize=22, fontweight="bold", va="center")
    ax.text(LEFT, 5.64, tagline, fontsize=12, color=MUTED, va="center")


def box(ax, x0, x1, yc, h, title, lines=(), kind="frozen", color=None, dashed=False, title_size=10.5,
        line_size=9.0, text_color=INK):
    """Rounded box centred on yc with a bold title and smaller lines under it."""
    face, edge, lw = {"frozen": (FROZEN_FACE, AXIS, 1.0), "plain": ("white", AXIS, 1.0),
                      "trained": (mix(color, 0.87) if color else "white", color, 1.6)}[kind]
    ax.add_patch(FancyBboxPatch((x0, yc - h / 2), x1 - x0, h, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=face, edgecolor=edge, linewidth=lw,
                                linestyle=(0, (4, 2.5)) if dashed else "-", zorder=2))
    rows = [(part, title_size, "bold", text_color) for part in title.split("\n") if part] + \
           [(line, line_size, "normal", MUTED if text_color == INK else text_color) for line in lines]
    heights = [size * 1.42 / 72 for _, size, _, _ in rows]
    y = yc + sum(heights) / 2
    for (text, size, weight, c), hgt in zip(rows, heights):
        t = ax.text((x0 + x1) / 2, y - hgt / 2, text, fontsize=size, fontweight=weight, color=c, ha="center",
                    va="center", zorder=4)
        ax.figure._fit.append((t, x0 + 0.04, x1 - 0.04))
        y -= hgt


def arrow(ax, start, end, dashed=False):
    ax.annotate("", xy=end, xytext=start, zorder=3,
                arrowprops={"arrowstyle": "-|>,head_length=0.55,head_width=0.24", "color": MUTED, "lw": 1.3,
                            "linestyle": (0, (3, 2)) if dashed else "-", "shrinkA": 0, "shrinkB": 0,
                            "mutation_scale": 10})


def wrap_value(value, chars):
    """Wrap a fact; a list joined by ' · ' is broken between its items, not inside one."""
    if len(value) <= chars or " · " not in value:
        return textwrap.wrap(value, chars)
    lines = [""]
    for part in value.split(" · "):
        joined = f"{lines[-1]} · {part}" if lines[-1] else part
        if len(joined) <= chars or not lines[-1]:
            lines[-1] = joined
        else:
            lines.append(part)
    return lines


def facts(ax, x0, x1, y_top, rows, key_w=1.55, size=9.2):
    """Light panel with one 'name: value' row per fact; long values are wrapped. Returns its lower edge."""
    chars = int((x1 - x0 - key_w - 0.34) / (size * 0.0071))
    lh, gap, pad = size * 1.42 / 72, 0.085, 0.16
    wrapped = [(k, wrap_value(v, chars)) for k, v in rows]
    height = 2 * pad + sum(len(w) * lh for _, w in wrapped) + gap * (len(rows) - 1)
    ax.add_patch(FancyBboxPatch((x0, y_top - height), x1 - x0, height, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=PANEL, edgecolor="none", zorder=1))
    y = y_top - pad
    for k, w in wrapped:
        ax.text(x0 + 0.18, y - lh / 2, k, fontsize=size, color=MUTED, va="center", zorder=4)
        for j, line in enumerate(w):
            t = ax.text(x0 + 0.18 + key_w, y - lh / 2 - j * lh, line, fontsize=size, va="center", zorder=4)
            ax.figure._fit.append((t, x0, x1 - 0.1))
        y -= len(w) * lh + gap
    assert y_top - height > 0.25, f"facts panel too tall: lower edge at {y_top - height:.2f}"
    return y_top - height


def description(ax, x0, x1, y_top, text, size=10.8):
    chars = int((x1 - x0) / (size * 0.0071))
    t = ax.text(x0, y_top, textwrap.fill(text, chars), fontsize=size, va="top", linespacing=1.5, zorder=4)
    ax.figure._fit.append((t, x0, x1))


def check_fit(fig, name):
    """Warn when a text is wider than the space it was given, or leaves the figure."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for t, x0, x1 in fig._fit:
        e = t.get_window_extent(renderer)
        left, right = e.x0 / fig.dpi, e.x1 / fig.dpi
        if left < x0 - 0.01 or right > x1 + 0.01 or e.y0 < 0.25 * fig.dpi:
            print(f"   WARNING {name}: text does not fit: {t.get_text()[:50]!r} "
                  f"({left:.2f}-{right:.2f} in {x0:.2f}-{x1:.2f}, bottom {e.y0 / fig.dpi:.2f})")


# ---------------------------------------------------------------------------------------------
# Encoders. Sources: README.md and the configuration files in models\<folder> (pinned revisions of step 4);
# parameters in millions, counted from the weight files (image tower / text tower, with their projections).
# ---------------------------------------------------------------------------------------------
ENCODER_CARDS = {
    "biomedclip": {
        "domain": "biomedical literature", "by": "Microsoft",
        "tagline": "Biomedical image-text encoder trained on figures and captions from research articles",
        "data": "PMC-15M: 15 million figure-caption pairs from articles in PubMed Central",
        "image": ("ViT-B/16 (12 layers)", 86), "text": ("PubMedBERT", "up to 256 tokens", 110),
        "preprocess": "centre crop", "pooling": "class token, then a linear projection",
        "description": "A CLIP-style model for biomedicine: it was trained by contrastive learning to match figures "
                       "from research articles with their captions. Its text encoder is PubMedBERT, a language "
                       "model for biomedical text. In this project it is the main encoder (the one named in the "
                       "proposal).",
    },
    "pubmedclip": {
        "domain": "radiology", "by": "Eslami, de Melo and Meinel (2021)",
        "tagline": "OpenAI CLIP fine-tuned on radiology images and their captions",
        "data": "CLIP weights, fine-tuned on ROCO: radiology images with captions from open-access PubMed articles",
        "image": ("ViT-B/32 (12 layers)", 88), "text": ("CLIP text Transformer", "up to 77 tokens", 63),
        "preprocess": "centre crop", "pooling": "class token, then a linear projection",
        "description": "The radiology-specific encoder: OpenAI's CLIP with the ViT-B/32 image encoder, fine-tuned on "
                       "the ROCO radiology dataset. Its patches are 32 pixels wide, so an image becomes 49 patch "
                       "tokens instead of the 196 of the other three encoders.",
    },
    "clip": {
        "domain": "general domain", "by": "OpenAI (January 2021)",
        "tagline": "General-domain image-text encoder trained on image-caption pairs from the internet",
        "data": "Publicly available image-caption pairs collected from the internet; not medical",
        "image": ("ViT-B/16 (12 layers)", 86), "text": ("CLIP text Transformer", "up to 77 tokens", 63),
        "preprocess": "centre crop", "pooling": "class token, then a linear projection",
        "description": "The original CLIP: trained by contrastive learning to match images with their captions, with "
                       "no focus on medicine. In this project it is the general-domain reference: its image encoder "
                       "has the same design as BiomedCLIP's, so the comparison shows what medical pre-training adds.",
    },
    "siglip2": {
        "domain": "general domain", "by": "Google (2025)",
        "tagline": "Recent general-domain image-text encoder trained with a sigmoid loss",
        "data": "WebLI: image-text pairs from the web, in many languages; not medical",
        "image": ("ViT-B/16 (12 layers)", 93), "text": ("Text Transformer", "up to 64 tokens", 282),
        "preprocess": "whole image resized, no crop", "pooling": "attention pooling over the patches",
        "description": "A newer general-domain encoder. It is trained with a sigmoid loss on each image-text pair "
                       "instead of CLIP's softmax contrastive loss, and it pools the patches with an attention "
                       "layer instead of a class token. Its vectors have 768 numbers instead of 512.",
    },
}
EXAMPLE_IMAGE, EXAMPLE_QUESTION = "xmlab102/source.jpg", ("“Does the picture", "contain lung?”")   # SLAKE test set


def thumbnail(ax, x0, y0, size, grid):
    """The example image as the encoder gets it (224 x 224), with the patch grid drawn on it."""
    image = Image.open(SLAKE_DIR / "imgs" / EXAMPLE_IMAGE).convert("RGB").resize((448, 448), Image.BICUBIC)
    ax.imshow(np.asarray(image), extent=(x0, x0 + size, y0, y0 + size), aspect="auto", zorder=2)
    for j in range(1, grid):
        p = j * size / grid
        ax.plot([x0 + p, x0 + p], [y0, y0 + size], color="white", linewidth=0.45, alpha=0.6, zorder=3)
        ax.plot([x0, x0 + size], [y0 + p, y0 + p], color="white", linewidth=0.45, alpha=0.6, zorder=3)
    ax.add_patch(Rectangle((x0, y0), size, size, fill=False, edgecolor=AXIS, linewidth=1.0, zorder=4))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)


def encoder_card(key, number, cells, tokens, dims):
    card, label = ENCODER_CARDS[key], ENCODERS[key]["label"]
    grid, n_tokens, token_dim = (tokens[f"slake__{key}"][v] for v in ("grid", "n_tokens", "token_dim"))
    dim, patch = dims[key], 224 // grid
    fig, ax = canvas()
    card_header(ax, f"Frozen encoder {number} of {len(ENCODER_CARDS)}  ·  {card['domain']}", label, card["tagline"])

    y_img, y_txt = 4.42, 3.26
    y_tok, y_pool = y_img + 0.33, y_img - 0.33
    ax.add_patch(FancyBboxPatch((2.78, 2.68), 3.06, 2.44, boxstyle="round,pad=0,rounding_size=0.1",
                                facecolor="white", edgecolor=AXIS, linewidth=1.0, linestyle=(0, (4, 2.5)), zorder=1))
    ax.text(2.95, 4.97, "FROZEN: NOT TRAINED IN THIS PROJECT", fontsize=7.4, color=MUTED, fontweight="bold",
            va="center", zorder=4)
    thumbnail(ax, 0.7, y_img - 0.52, 1.04, grid)
    ax.text(1.22, y_img + 0.65, "image", fontsize=8.8, color=MUTED, ha="center", va="center")
    box(ax, LEFT, 2.2, y_txt, 0.64, "", EXAMPLE_QUESTION, kind="plain", line_size=9.2)
    ax.text((LEFT + 2.2) / 2, y_txt + 0.45, "question", fontsize=8.8, color=MUTED, ha="center", va="center")
    box(ax, 2.98, 5.64, y_img, 0.84, "Image encoder", [card["image"][0], f"{card['image'][1]} million parameters"])
    box(ax, 2.98, 5.64, y_txt, 0.84, "Text encoder", [f"{card['text'][0]}, {card['text'][1]}",
                                                     f"{card['text'][2]} million parameters"])
    arrow(ax, (1.8, y_img), (2.95, y_img))
    arrow(ax, (2.24, y_txt), (2.95, y_txt))
    box(ax, 6.5, 8.8, y_tok, 0.52, "Patch tokens", [f"{n_tokens} tokens of {token_dim} numbers"])
    box(ax, 6.5, 8.8, y_pool, 0.52, "Pooled image vector", [f"{dim} numbers"])
    box(ax, 6.5, 8.8, y_txt, 0.52, "Question vector", [f"{dim} numbers"])
    arrow(ax, (5.68, y_img + 0.14), (6.47, y_tok))
    arrow(ax, (5.68, y_img - 0.14), (6.47, y_pool))
    arrow(ax, (5.68, y_txt), (6.47, y_txt))
    top, low = y_tok + 0.26, y_txt - 0.26
    box(ax, 9.5, RIGHT, (top + low) / 2, top - low, "Answer head", ["trained on each dataset",
                                                                   "linear, MLP or attention"],
        kind="trained", color=step9.BLUE)
    arrow(ax, (8.84, y_tok), (9.47, y_tok), dashed=True)
    arrow(ax, (8.84, y_pool), (9.47, y_pool))
    arrow(ax, (8.84, y_txt), (9.47, y_txt))
    ax.text(6.5, 2.72, "Dashed arrow: the patch tokens are used by the attention heads only.", fontsize=8.4,
            color=MUTED, va="center")

    accuracy = " · ".join(f"{DATASETS[d]['label']} {100 * cells[f'{d}__{key}']['groups']['all']['acc']['mlp']['mean']:.1f}%"
                          for d in MAIN_DATASETS)
    description(ax, LEFT, 5.45, 2.24, card["description"])
    facts(ax, 5.95, RIGHT, 2.32, [
        ("Developed by", card["by"]),
        ("Pre-training data", card["data"]),
        ("Image input", f"224 × 224 pixels, {card['preprocess']}; {n_tokens} patches of {patch} × {patch} pixels "
                        f"({grid} × {grid})"),
        ("Pooled image vector", f"{card['pooling']}; {dim} numbers"),
        ("Accuracy, MLP head", accuracy),
    ])
    check_fit(fig, f"model_{key}")
    save(fig, f"model_{key}")


# ---------------------------------------------------------------------------------------------
# Answer heads
# ---------------------------------------------------------------------------------------------
def answer_head_parameters(in_dim, n_answers, hidden, depth):
    """Parameters of the step-2 AnswerHead as built (hidden layers, classifier and the 128-number projector)."""
    total, d = 0, in_dim
    for _ in range(depth):
        total, d = total + d * hidden + hidden, hidden
    return total + hidden * n_answers + n_answers + hidden * 128 + 128


def millions(values):
    return f"{min(values) / 1e6:.1f} to {max(values) / 1e6:.1f} million"


def accuracy_ranges(cells, keys, head, datasets=MAIN_DATASETS):
    parts = []
    for d in datasets:
        values = [100 * cells[f"{d}__{k}"]["groups"]["all"]["acc"][head]["mean"] for k in keys]
        parts.append(f"{DATASETS[d]['label']} {min(values):.1f}–{max(values):.1f}%")
    return " · ".join(parts) + (" (range over the 4 encoders)" if len(datasets) == 1 else "")


TRAINING = "AdamW, early stopping, up to 400 epochs, 10 seeds"
GRID_TEXT = "1–2 hidden layers (512 or 1024), dropout 0.2 or 0.5"
MLP_LINES = ["1 or 2 hidden layers (512 or 1024)", "ReLU and dropout, then a linear layer"]
VECTOR = "512 or 768 numbers"


def head_card(name, cells, benchmark, keys):
    color, marker = HEAD_STYLE[name]
    all_cells = [(d, k) for d in MAIN_DATASETS for k in keys]
    n_answers = {d: benchmark["cells"][f"{d}__{keys[0]}"]["data"]["answer_vocabulary"] for d in MAIN_DATASETS}
    dim = {k: benchmark["cells"][f"slake__{k}"]["settings"]["embedding_dim"] for k in keys}
    score_lines = ["one per answer in the vocabulary", f"({min(n_answers.values()):,} to "
                   f"{max(n_answers.values()):,} answers by dataset);", "the highest is the prediction"]
    fig, ax = canvas()
    legend_y = 2.72

    if name == "question_only":
        card_header(ax, "Answer head  ·  trained  ·  the reference", "Question-only MLP",
                    "How far does the question alone get? This head never sees the image.", chip=(color, marker))
        box(ax, LEFT, 2.85, 4.75, 0.58, "Pooled image vector", ["not used"], kind="plain", dashed=True,
            text_color=MUTED)
        box(ax, LEFT, 2.85, 3.75, 0.58, "Question vector", [VECTOR])
        box(ax, 4.85, 8.25, 3.75, 1.05, "MLP", MLP_LINES, kind="trained", color=color)
        arrow(ax, (2.89, 3.75), (4.81, 3.75))
        box(ax, 9.0, RIGHT, 3.75, 0.95, "Answer scores", score_lines, kind="plain")
        arrow(ax, (8.29, 3.75), (8.96, 3.75))
        parameters = [answer_head_parameters(dim[k], n_answers[d], net["hidden"], net["depth"])
                      for d, k in all_cells
                      for net in [benchmark["cells"][f"{d}__{k}"]["settings"]["networks"]["question_only"]]]
        text = ("The language-bias reference. It gets only the question vector, so its accuracy is what the wording "
                "of the question alone can reach on each dataset. The gain from the image of every other head is "
                "its accuracy minus the accuracy of this head.")
        rows = [("Input", "question vector only"), ("Size chosen", GRID_TEXT),
                ("Trained parameters", millions(parameters))]
        accuracy_head = "question_only"

    elif name in ("linear", "mlp"):
        if name == "linear":
            card_header(ax, "Answer head  ·  trained  ·  the simplest", "Linear head",
                        "One linear layer on the joined image and question vectors", chip=(color, marker))
            box(ax, 4.85, 8.25, 4.25, 1.05, "One linear layer",
                ["the score of an answer is", "an image part plus a question part"], kind="trained", color=color)
            parameters = [(2 * dim[k] + 1) * n_answers[d] for d, k in all_cells]
            text = ("The simplest head that sees the image. Each answer's score is an image part plus a question "
                    "part, so the head cannot make its reading of the image depend on the question. Comparing it "
                    "with the MLP shows what the hidden layers add.")
            rows = [("Input", "pooled image vector + question vector"),
                    ("Size chosen", "no size to choose; the learning rate is chosen instead"),
                    ("Trained parameters", millions(parameters))]
        else:
            card_header(ax, "Answer head  ·  trained  ·  the main head", "MLP head",
                        "A small network on the joined image and question vectors", chip=(color, marker))
            box(ax, 4.85, 8.25, 4.25, 1.05, "MLP", MLP_LINES, kind="trained", color=color)
            parameters = [cells[f"{d}__{k}"]["mlp_parameters"] for d, k in all_cells]
            text = ("The head named in the proposal. The pooled image vector and the question vector are joined and "
                    "passed through one or two hidden layers. The hidden layers can combine image and question, "
                    "which a single linear layer cannot do.")
            rows = [("Input", "pooled image vector + question vector"),
                    ("Size chosen", GRID_TEXT),
                    ("Trained parameters", millions(parameters))]
        box(ax, LEFT, 2.85, 4.75, 0.58, "Pooled image vector", [VECTOR])
        box(ax, LEFT, 2.85, 3.75, 0.58, "Question vector", [VECTOR])
        box(ax, 3.45, 4.25, 4.25, 0.36, "", ["join"], kind="plain", line_size=9.4)
        arrow(ax, (2.89, 4.75), (3.47, 4.38))
        arrow(ax, (2.89, 3.75), (3.47, 4.12))
        arrow(ax, (4.29, 4.25), (4.81, 4.25))
        box(ax, 9.0, RIGHT, 4.25, 0.95, "Answer scores", score_lines, kind="plain")
        arrow(ax, (8.29, 4.25), (8.96, 4.25))
        accuracy_head = name

    else:   # attention, hybrid
        hybrid = name == "hybrid"
        if hybrid:
            card_header(ax, "Answer head  ·  trained  ·  SLAKE only", "Pooled + attention head",
                        "The attention head, with the pooled image vector as a third input", chip=(color, marker))
        else:
            card_header(ax, "Answer head  ·  trained  ·  sees the patches", "Attention head",
                        "The question decides which image patches the head reads", chip=(color, marker))
        y_tok, y_q = 4.82, 3.92
        box(ax, LEFT, 2.85, y_tok, 0.58, "Patch tokens", ["196 (or 49) tokens of 768 numbers"])
        box(ax, LEFT, 2.85, y_q, 0.58, "Question vector", [VECTOR])
        box(ax, 3.55, 6.35, y_tok, 1.04, "Attention over the patches",
            ["each token: 256 numbers + its position", "4 heads; the question is the query",
             "result: one attended vector (256 numbers)"], kind="trained", color=color)
        arrow(ax, (2.89, y_tok + 0.1), (3.51, y_tok + 0.1))
        arrow(ax, (2.89, y_q + 0.16), (3.51, y_tok - 0.32))
        ax.text(3.3, y_q + 0.27, "query", fontsize=8.4, color=MUTED, ha="left", va="center")
        box(ax, 6.85, 7.65, y_q, 0.36, "", ["join"], kind="plain", line_size=9.4)
        arrow(ax, (6.39, y_tok - 0.3), (7.08, y_q + 0.22))
        arrow(ax, (2.89, y_q - 0.04), (6.81, y_q - 0.04))
        if hybrid:
            box(ax, LEFT, 2.85, 3.1, 0.52, "Pooled image vector", [VECTOR])
            arrow(ax, (2.89, 3.1), (6.9, y_q - 0.22))
            legend_y = 2.6
        box(ax, 8.1, 9.95, y_q, 1.02, "MLP", ["1 or 2 hidden layers", "(512 or 1024),", "then a linear layer"],
            kind="trained", color=color)
        arrow(ax, (7.69, y_q), (8.06, y_q))
        box(ax, 10.4, RIGHT, y_q, 0.9, "Answer\nscores", [], kind="plain")
        arrow(ax, (9.99, y_q), (10.36, y_q))
        if hybrid:
            parameters = [cells[f"slake__{k}"]["training_hybrid"]["n_parameters"] for k in keys]
            text = ("Built to separate two effects: the attention head attends over patches, and it also lacks the "
                    "encoder's pooled image vector. This head keeps the attention part and gets the pooled vector as "
                    "well. On SLAKE it scored about the same as the attention head.")
            rows = [("Input", "patch tokens + pooled image vector + question vector"),
                    ("Size chosen", "MLP on top: " + GRID_TEXT),
                    ("Trained parameters", millions(parameters))]
        else:
            parameters = [cells[f"{d}__{k}"]["training"]["n_parameters"] for d, k in all_cells]
            text = ("Instead of one pooled vector per image, this head gets every patch token. The question sets "
                    "how much weight each patch gets; the weighted sum (the attended vector) and the question then "
                    "go through an MLP. It also shows where the head looks for each question.")
            rows = [("Input", "patch tokens + question vector (no pooled image vector)"),
                    ("Size chosen", "MLP on top: " + GRID_TEXT),
                    ("Trained parameters", millions(parameters))]
        accuracy_head = name

    ax.add_patch(Rectangle((LEFT + 0.02, legend_y - 0.065), 0.14, 0.13, facecolor=FROZEN_FACE, edgecolor=AXIS,
                           linewidth=0.8))
    ax.text(LEFT + 0.25, legend_y, "from the frozen encoder", fontsize=8.4, color=MUTED, va="center")
    ax.add_patch(Rectangle((LEFT + 1.95, legend_y - 0.065), 0.14, 0.13, facecolor=mix(color, 0.87), edgecolor=color,
                           linewidth=1.0))
    ax.text(LEFT + 2.18, legend_y, "trained", fontsize=8.4, color=MUTED, va="center")
    datasets = ("slake",) if name == "hybrid" else MAIN_DATASETS
    rows += [("Training", TRAINING),
             ("Test accuracy", accuracy_ranges(cells, keys, accuracy_head, datasets))]
    description(ax, LEFT, 5.45, 2.24, text)
    facts(ax, 5.95, RIGHT, 2.32, rows)
    check_fit(fig, f"head_{name}")
    save(fig, f"head_{name}")


def main():
    with open(BENCH_DIR / "attention_head_metrics.json", encoding="utf-8") as f:
        cells = json.load(f)["cells"]
    with open(BENCH_DIR / "benchmark_metrics.json", encoding="utf-8") as f:
        benchmark = json.load(f)
    with open(FEATURE_DIR / "token_info.json", encoding="utf-8") as f:
        tokens = json.load(f)
    keys = list(ENCODERS)
    missing = [f"{d}__{k}" for d in MAIN_DATASETS for k in keys if f"{d}__{k}" not in cells]
    assert not missing, f"runs missing from attention_head_metrics.json: {missing}"
    dims = {k: benchmark["cells"][f"slake__{k}"]["settings"]["embedding_dim"] for k in keys}

    print("results of the 12 runs")
    seeds = "Marker: mean test accuracy over 10 training seeds. Line: ±1 SD across the seeds (often hidden by the marker)."
    accuracy_figure(cells, keys, (("all", "All questions"),), "old_style/results_accuracy",
                    "Test accuracy of the four answer heads: 4 frozen encoders × 3 datasets",
                    (seeds, "The question-only MLP never sees the image; the other three heads get the image and "
                            "the question. The axis starts at 30%."),
                    xlim=(30, 90), ticks=list(range(30, 91, 10)), height=5.5)
    accuracy_figure(cells, keys, (("yes/no", "Yes/no questions"), ("other", "Other answers")),
                    "old_style/results_by_answer_type",
                    "Test accuracy by kind of answer: yes/no questions and all other answers",
                    (seeds,), xlim=(0, 100), ticks=list(range(0, 101, 20)), height=8.1)
    forest_figure(cells, keys)

    print("model overviews")
    for number, key in enumerate(keys, start=1):
        encoder_card(key, number, cells, tokens, dims)
    for name in ("question_only", "linear", "mlp", "attention", "hybrid"):
        head_card(name, cells, benchmark, keys)
    print("written to", OUT_DIR)


if __name__ == "__main__":
    main()
