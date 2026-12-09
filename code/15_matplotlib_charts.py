"""
Step 15. Result charts in plain Matplotlib (boxed axes, bars with error bars, the default font).

    chart_accuracy                  test accuracy of the four answer heads, all questions
    chart_accuracy_by_answer_type   the same for yes/no questions and for all other answers
    chart_attention_vs_mlp          attention head minus MLP head with 95% intervals
    chart_errors_<encoder>          one chart per frozen encoder: (a) the kinds of error its MLP head makes on
                                    each dataset, (b) its error rate on SLAKE by question topic
    error_categories.csv            the numbers behind the four error charts
    chart_vqa_med_by_category       only when VQA-Med 2019 is among the datasets: accuracy of the four heads
                                    for its four question categories, one panel per encoder
    vqa_med_by_category.csv         the numbers behind it, with the accuracy under the challenge's own rule
                                    (any of the accepted answers counts)

By default the charts show the three datasets of the first 12 runs. Other choices get their own file names:
    --datasets slake vqa_med path_vqa --suffix _vqa_med

Kinds of error. Every wrong test answer of the MLP head is put into exactly one kind, so the kinds of one
dataset add up to its error rate (1 - accuracy; checked against attention_head_metrics.json). "Shared" means
that the question-only head trained with the same seed gives the same wrong answer, although it never sees
the image. Shares are means over the 10 seeds.
    1. right answer never seen in training   the answer is not among the training answers, so no head can give it
    2. wrong kind of answer                  something else than yes/no for a yes/no question, or yes/no for
                                             another question
    3. yes/no, opposite answer, shared       "yes" for "no" or the reverse; the question-only head does the same
    4. yes/no, opposite answer, not shared   the same mistake, but not made by the question-only head
    5. other, wrong answer, shared           a wrong answer that the question-only head also gives
    6. other, wrong answer, not shared       a wrong answer that the question-only head does not give
The question topics in (b) are the "content_type" labels of SLAKE; the other two datasets have no such labels.

Colours: the Okabe-Ito colour-blind-safe set (orange = question-only, sky blue = linear, blue = MLP,
reddish purple = attention). Written to results\\presentation as PNG (300 dpi) and PDF.

Run from the FinalProject folder (after steps 7, 10 and 12):
    .venv\\Scripts\\python.exe code\\15_matplotlib_charts.py
    .venv\\Scripts\\python.exe code\\15_matplotlib_charts.py --datasets slake vqa_rad vqa_med path_vqa --suffix _4
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bench_common import BENCH_DIR, DATASETS, ENCODERS, FIGURE_DATASETS, MAIN_DATASETS, RESULT_DIR, load_rows

OUT_DIR = RESULT_DIR / "presentation"
PRED_DIR = BENCH_DIR / "cells_long"          # test predictions of the heads trained with the long schedule

ORANGE, SKY, BLUE, PURPLE = "#E69F00", "#56B4E9", "#0072B2", "#CC79A7"
HEADS = (("question_only", ORANGE, "Question-only MLP (no image)"),
         ("linear", SKY, "Linear head"),
         ("mlp", BLUE, "MLP head"),
         ("attention", PURPLE, "Attention head"))

plt.rcdefaults()
plt.rcParams.update({"font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10, "xtick.labelsize": 9,
                     "ytick.labelsize": 9, "legend.fontsize": 9.5, "figure.titlesize": 12,
                     "axes.axisbelow": True, "grid.color": "0.85", "grid.linewidth": 0.6,
                     "savefig.dpi": 300, "pdf.fonttype": 42})
BAR = {"edgecolor": "black", "linewidth": 0.6}
ERR = {"ecolor": "black", "elinewidth": 0.8, "capsize": 2, "capthick": 0.8}


def save(fig, name):
    """Save as PNG and PDF; say so if a text runs out of the figure."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_visible() and text.get_text().strip():
            box = text.get_window_extent(renderer)
            if box.x0 < -1 or box.y0 < -1 or box.x1 > width + 1 or box.y1 > height + 1:
                print(f"   WARNING {name}: text runs out of the figure: {text.get_text()!r}")
    fig.savefig(OUT_DIR / f"{name}.png")
    fig.savefig(OUT_DIR / f"{name}.pdf")
    plt.close(fig)
    print("  ", name)


def tick_name(key):
    return ENCODERS[key]["label"].replace(" (", "\n(")


# =============================================================================================
# Accuracy of the four heads
# =============================================================================================
def figure_width(datasets):
    return 12.0 if len(datasets) <= 3 else 15.6


def accuracy_chart(cells, keys, datasets, groups, name, title, height):
    """Grouped bars: one panel per dataset (and per group of questions), one group of bars per encoder."""
    width_in = figure_width(datasets)
    fig, axes = plt.subplots(len(groups), len(datasets), figsize=(width_in, height), sharey=True, squeeze=False)
    header = 1.2
    fig.subplots_adjust(left=0.744 / width_in, right=1 - 0.144 / width_in, top=1 - header / height,
                        bottom=0.62 / height, wspace=0.05, hspace=0.42)
    x = np.arange(len(keys))
    width = 0.2
    for i, (group, group_name) in enumerate(groups):
        for j, dataset in enumerate(datasets):
            ax = axes[i, j]
            for h, (head, color, label) in enumerate(HEADS):
                acc = [cells[f"{dataset}__{k}"]["groups"][group]["acc"][head] for k in keys]
                ax.bar(x + (h - 1.5) * width, [100 * a["mean"] for a in acc], width,
                       yerr=[100 * a["sd"] for a in acc], color=color, error_kw=ERR, label=label, **BAR)
            n = cells[f"{dataset}__{keys[0]}"]["groups"][group]["n"]
            ax.set_title(f"{DATASETS[dataset]['label']}: {group_name} (n = {n:,})")
            ax.set_xticks(x, [tick_name(k) for k in keys])
            ax.set_ylim(0, 100)
            ax.set_yticks(range(0, 101, 20))
            ax.grid(axis="y")
            if j == 0:
                ax.set_ylabel("Test accuracy (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(title, y=1 - 0.24 / height)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.42 / height), ncol=4)
    save(fig, name)


# =============================================================================================
# Attention head minus MLP head
# =============================================================================================
def difference_chart(cells, keys, datasets, name):
    """Difference in test accuracy with its 95% interval, for all questions, yes/no questions and the rest."""
    groups = (("all", "All questions", "o", "black"), ("yes/no", "Yes/no questions", "s", "white"),
              ("other", "Other answers", "^", "0.6"))
    height, width_in = 4.6, figure_width(datasets)
    fig, axes = plt.subplots(1, len(datasets), figsize=(width_in, height), sharex=True, sharey=True)
    fig.subplots_adjust(left=1.14 / width_in, right=1 - 0.144 / width_in, top=1 - 1.2 / height,
                        bottom=0.62 / height, wspace=0.05)
    ends = [100 * e for d in datasets for k in keys for g, *_ in groups
            for e in cells[f"{d}__{k}"]["groups"][g]["attention_minus_mlp"]["ci95"]]
    first_tick = int(2 * np.floor(min(ends) / 2))
    last = max(6.5, float(np.ceil(max(ends))) + 0.5)
    y = np.arange(len(keys))
    for ax, dataset in zip(axes, datasets):
        for g, (group, label, marker, face) in enumerate(groups):
            d = [cells[f"{dataset}__{k}"]["groups"][group]["attention_minus_mlp"] for k in keys]
            diff = np.array([100 * v["diff"] for v in d])
            low = np.array([100 * v["ci95"][0] for v in d])
            high = np.array([100 * v["ci95"][1] for v in d])
            ax.errorbar(diff, y + (g - 1) * 0.24, xerr=[diff - low, high - diff], fmt=marker, color="black",
                        markerfacecolor=face, markeredgecolor="black", markersize=6.5, elinewidth=1,
                        capsize=3, capthick=1, label=label)
        ax.axvline(0, color="black", linestyle="--", linewidth=0.9)
        ax.set_title(DATASETS[dataset]["label"])
        ax.set_xlim(first_tick - 0.5, last)
        ax.set_xticks(range(first_tick, int(last) + 1, 2))
        ax.set_ylim(len(keys) - 0.45, -0.95)
        ax.set_yticks(y, [ENCODERS[k]["label"] for k in keys])
        ax.grid(axis="x")
        ax.set_xlabel("Difference in test accuracy (percentage points)" if len(datasets) <= 3
                      else "Difference in accuracy (percentage points)")
        ax.text(-0.35, -0.72, "MLP better", ha="right", va="center", fontsize=8.5, style="italic")
        ax.text(0.35, -0.72, "attention better", ha="left", va="center", fontsize=8.5, style="italic")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.suptitle("Attention head minus MLP head: difference in test accuracy "
                 "(points: mean over 10 seeds; bars: 95% interval)", y=1 - 0.24 / height)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.42 / height), ncol=3)
    save(fig, name)


# =============================================================================================
# Kinds of error, one chart per encoder
# =============================================================================================
KINDS = (("yn_shared", "Yes/no: opposite answer, shared\nwith the question-only head"),
         ("yn_own", "Yes/no: opposite answer,\nnot shared"),
         ("other_shared", "Other: wrong answer, shared\nwith the question-only head"),
         ("other_own", "Other: wrong answer,\nnot shared"),
         ("form", "Wrong kind of answer (yes/no for\nanother question, or the reverse)"),
         ("unseen", "Right answer never seen\nin training"))
TOPICS = {"Organ": "Organ", "Position": "Position", "Abnormality": "Abnormality", "KG": "Knowledge graph",
          "Modality": "Modality", "Size": "Size", "Plane": "Plane", "Quantity": "Quantity", "Color": "Colour",
          "Shape": "Shape"}


def percent(per_seed):
    """Mean and SD (over the seeds) of a share, in percent."""
    return 100 * float(np.mean(per_seed)), 100 * float(np.std(per_seed, ddof=1))


def error_numbers(dataset, key):
    """Sort the wrong test answers of the MLP head on one dataset into the six kinds."""
    z = np.load(PRED_DIR / f"{dataset}__{key}.npz", allow_pickle=True)
    vocab = [str(v) for v in z["vocab"]]
    yes_no = (vocab.index("yes"), vocab.index("no"))
    y = z["test_y"].astype(int)
    mlp = z["test_pred__multimodal"].astype(int)            # seeds x questions
    question_only = z["test_pred__question_only"].astype(int)
    assert mlp.shape == question_only.shape and mlp.shape[1] == len(y)

    truth_yes_no = np.isin(y, yes_no)[None]
    unseen = (y >= len(vocab))[None]                         # the right answer is not among the training answers
    answer_yes_no = np.isin(mlp, yes_no)
    wrong = mlp != y[None]
    shared = mlp == question_only
    assert (wrong | ~unseen).all()
    seen_other = ~truth_yes_no & ~unseen
    kinds = {"unseen": wrong & unseen,
             "form": wrong & ((truth_yes_no & ~answer_yes_no) | (seen_other & answer_yes_no)),
             "yn_shared": wrong & truth_yes_no & answer_yes_no & shared,
             "yn_own": wrong & truth_yes_no & answer_yes_no & ~shared,
             "other_shared": wrong & seen_other & ~answer_yes_no & shared,
             "other_own": wrong & seen_other & ~answer_yes_no & ~shared}
    assert (sum(k.astype(int) for k in kinds.values()) == wrong.astype(int)).all(), "kinds must not overlap"
    out = {"n": len(y), "error": percent(wrong.mean(axis=1)),
           "kinds": {name: percent(mask.mean(axis=1)) for name, mask in kinds.items()}}
    if dataset == "slake":
        rows = load_rows("slake")["test"]
        assert [str(r["qid"]) for r in rows] == [str(q) for q in z["test_qid"]]
        topic = np.array([r["content_type"] for r in rows])
        assert set(topic) == set(TOPICS)
        order = sorted(TOPICS, key=lambda t: -int((topic == t).sum()))
        out["topics"] = [{"topic": t, "n": int((topic == t).sum()),
                          "mlp": percent(wrong[:, topic == t].mean(axis=1)),
                          "question_only": percent((question_only != y[None])[:, topic == t].mean(axis=1))}
                         for t in order]
    return out


def error_chart(key, numbers, datasets, file_name, limit):
    """(a) kinds of error on each dataset, (b) error rate on SLAKE by question topic."""
    left, panel, gap = 2.95, 1.72, 0.14
    shift = (len(datasets) - 3) * (panel + gap)   # room for more or fewer dataset panels
    width, height = 13.4 + shift, 5.9
    top, bottom = 4.45, 1.12                    # the axes, in inches from the lower edge
    fig = plt.figure(figsize=(width, height))

    def axes_at(x0, x1):
        return fig.add_axes([x0 / width, bottom / height, (x1 - x0) / width, (top - bottom) / height])

    label = ENCODERS[key]["label"]
    fig.suptitle(f"{label}: errors of the MLP head on the test questions", y=1 - 0.26 / height)

    # (a) one panel per dataset, all on the same scale
    y = np.arange(len(KINDS))
    for j, dataset in enumerate(datasets):
        ax = axes_at(left + j * (panel + gap), left + j * (panel + gap) + panel)
        d = numbers[dataset]
        mean = [d["kinds"][k][0] for k, _ in KINDS]
        sd = [d["kinds"][k][1] for k, _ in KINDS]
        ax.barh(y, mean, 0.62, xerr=sd, color=BLUE, error_kw=ERR, **BAR)
        for yy, m, s in zip(y, mean, sd):
            ax.text(m + s + 0.7, yy, f"{m:.1f}", va="center", ha="left", fontsize=8.5)
        ax.set_title(f"{DATASETS[dataset]['label']}\n{d['error'][0]:.1f}% of {d['n']:,} wrong", fontsize=10)
        ax.set_xlim(0, limit)
        ax.set_xticks(range(0, int(limit) - 2, 10))
        ax.set_ylim(len(KINDS) - 0.4, -0.6)
        ax.set_yticks(y, [name for _, name in KINDS] if j == 0 else [])
        ax.grid(axis="x")
        if len(datasets) % 2 == 1 and j == len(datasets) // 2:
            ax.set_xlabel("Share of the test questions (%)")
    middle = (left + (len(datasets) * panel + (len(datasets) - 1) * gap) / 2) / width
    if len(datasets) % 2 == 0:
        fig.text(middle, (bottom - 0.42) / height, "Share of the test questions (%)", ha="center", va="center",
                 fontsize=plt.rcParams["axes.labelsize"])
    fig.text(middle, (top + 0.72) / height,
             "(a) Kind of error on each dataset", ha="center", va="center", fontsize=11, fontweight="bold")

    # (b) SLAKE by question topic, next to the question-only head
    b0, b1 = 10.5 + shift, 13.2 + shift
    ax = axes_at(b0, b1)
    topics = numbers["slake"]["topics"]
    y = np.arange(len(topics))
    for offset, head, color, name in ((-0.2, "question_only", ORANGE, "Question-only MLP (no image)"),
                                      (0.2, "mlp", BLUE, "MLP head")):
        mean = [t[head][0] for t in topics]
        sd = [t[head][1] for t in topics]
        ax.barh(y + offset, mean, 0.4, xerr=sd, color=color, error_kw=ERR, label=name, **BAR)
        for yy, m, s in zip(y + offset, mean, sd):
            ax.text(m + s + 1.2, yy, f"{m:.1f}", va="center", ha="left", fontsize=7.5)
    ax.set_xlim(0, 80)
    ax.set_xticks(range(0, 81, 20))
    ax.set_ylim(len(topics) - 0.4, -0.6)
    ax.set_yticks(y, [f"{TOPICS[t['topic']]} ({t['n']})" for t in topics])
    ax.grid(axis="x")
    ax.set_xlabel("Error rate (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.36, 1.0), ncol=2, frameon=False, fontsize=8.5,
              handlelength=1.4, columnspacing=1.2)
    fig.text((b0 + b1) / 2 / width - 0.03, (top + 0.72) / height, "(b) SLAKE: error rate by question topic",
             ha="center", va="center", fontsize=11, fontweight="bold")

    fig.text(0.012, 0.3 / height,
             "Bars: mean over 10 training seeds; error bars: ± 1 SD. \"Shared\": the question-only head, which never "
             "sees the image, gives the same wrong answer (same seed).\nIn (a) the bars of one dataset add up to "
             "its error rate. Topics in (b) are the question labels of SLAKE (in brackets: number of test questions)"
             + ("; the other two datasets have no such labels." if tuple(datasets) == FIGURE_DATASETS else "."),
             ha="left", va="center", fontsize=8, linespacing=1.4)
    save(fig, file_name)


def write_error_table(errors, datasets, file_name):
    path = OUT_DIR / f"{file_name}.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["encoder", "panel", "dataset", "category", "head", "n_questions", "mean_percent", "sd_percent"])
        for key, numbers in errors.items():
            for dataset in datasets:
                d = numbers[dataset]
                w.writerow([key, "a", dataset, "all errors", "mlp", d["n"], f"{d['error'][0]:.2f}", f"{d['error'][1]:.2f}"])
                for kind, name in KINDS:
                    w.writerow([key, "a", dataset, name.replace("\n", " "), "mlp", d["n"],
                                f"{d['kinds'][kind][0]:.2f}", f"{d['kinds'][kind][1]:.2f}"])
            for t in numbers["slake"]["topics"]:
                for head in ("mlp", "question_only"):
                    w.writerow([key, "b", "slake", TOPICS[t["topic"]], head, t["n"],
                                f"{t[head][0]:.2f}", f"{t[head][1]:.2f}"])
    print("  ", path.name)


# =============================================================================================
# VQA-Med 2019 by question category
# =============================================================================================
CATEGORIES = ("Modality", "Plane", "Organ", "Abnormality")


def vqa_med_predictions(key):
    """Test predictions of the four heads (seeds x questions), the labels and, per question, every accepted answer."""
    name = f"vqa_med__{key}"
    long = np.load(PRED_DIR / f"{name}.npz", allow_pickle=True)
    linear = np.load(BENCH_DIR / "linear_head" / f"{name}.npz", allow_pickle=True)
    attention = np.load(BENCH_DIR / "attention_head" / f"{name}.npz", allow_pickle=True)
    for other in (linear, attention):
        assert (other["test_qid"] == long["test_qid"]).all() and (other["test_y"] == long["test_y"]).all()
    rows = load_rows("vqa_med")["test"]
    assert [str(r["qid"]) for r in rows] == [str(q) for q in long["test_qid"]]
    vocab = {str(v): i for i, v in enumerate(long["vocab"])}
    y = long["test_y"].astype(int)
    accepted = [{vocab[a] for a in r["answer_alternatives"] if a in vocab} | {int(label)} for r, label in zip(rows, y)]
    preds = {"question_only": long["test_pred__question_only"], "linear": linear["test_pred__multimodal"],
             "mlp": long["test_pred__multimodal"], "attention": attention["test_pred__attention"]}
    return {h: p.astype(int) for h, p in preds.items()}, y, accepted, np.array([r["content_type"] for r in rows])


def vqa_med_chart(cells, keys, name):
    """Accuracy of the four heads by question category, one panel per encoder; also written as a table."""
    width_in, height = 15.6, 4.7
    fig, axes = plt.subplots(1, len(keys), figsize=(width_in, height), sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.744 / width_in, right=1 - 0.144 / width_in, top=1 - 1.2 / height,
                        bottom=0.62 / height, wspace=0.05)
    groups = CATEGORIES + ("All",)
    x, bar = np.arange(len(groups)), 0.2
    table = []
    for ax, key in zip(axes[0], keys):
        preds, y, accepted, category = vqa_med_predictions(key)
        for h, (head, color, label) in enumerate(HEADS):
            right = preds[head] == y[None]
            any_accepted = np.array([[p in a for p, a in zip(seed, accepted)] for seed in preds[head]])
            stored = cells[f"vqa_med__{key}"]["groups"]["all"]["acc"][head]["mean"]
            assert abs(right.mean() - stored) < 1e-9, (key, head, right.mean(), stored)
            mean, sd = [], []
            for g in groups:
                pick = np.ones(len(y), bool) if g == "All" else category == g
                m, s = percent(right[:, pick].mean(axis=1))
                mean.append(m)
                sd.append(s)
                table.append([key, g, head, int(pick.sum()), f"{m:.2f}", f"{s:.2f}",
                              f"{100 * any_accepted[:, pick].mean():.2f}"])
            ax.bar(x + (h - 1.5) * bar, mean, bar, yerr=sd, color=color, error_kw=ERR, label=label, **BAR)
        ax.set_title(ENCODERS[key]["label"])
        ax.set_xticks(x, [f"{g}\n(n = {int((category == g).sum()) if g != 'All' else len(y)})" for g in groups],
                      fontsize=8.5)
        ax.axvline(len(CATEGORIES) - 0.5, color="0.5", linewidth=0.8, linestyle=":")
        ax.set_ylim(0, 100)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="y")
    axes[0, 0].set_ylabel("Test accuracy (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle("VQA-Med 2019: test accuracy by question category "
                 "(bars: mean over 10 training seeds; error bars: ± 1 SD)", y=1 - 0.24 / height)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1 - 0.42 / height), ncol=4)
    save(fig, name)
    path = OUT_DIR / "vqa_med_by_category.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["encoder", "category", "head", "n_questions", "mean_percent", "sd_percent",
                    "mean_percent_any_accepted_answer"])
        w.writerows(table)
    print("  ", path.name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=list(FIGURE_DATASETS), choices=MAIN_DATASETS,
                        help="datasets to show, in this order (default: the three of the first 12 runs)")
    parser.add_argument("--suffix", default="", help="added to every file name, e.g. _vqa_med")
    args = parser.parse_args()
    datasets, suffix = tuple(args.datasets), args.suffix
    with open(BENCH_DIR / "attention_head_metrics.json", encoding="utf-8") as f:
        cells = json.load(f)["cells"]
    keys = list(ENCODERS)
    missing = [f"{d}__{k}" for d in datasets for k in keys if f"{d}__{k}" not in cells]
    assert not missing, f"runs missing from attention_head_metrics.json: {missing}"

    print("accuracy")
    note = "(bars: mean over 10 training seeds; error bars: ± 1 SD)"
    accuracy_chart(cells, keys, datasets, (("all", "all questions"),), f"chart_accuracy{suffix}",
                   f"Test accuracy of the four answer heads on the four frozen encoders {note}", height=4.7)
    accuracy_chart(cells, keys, datasets, (("yes/no", "yes/no questions"), ("other", "other answers")),
                   f"chart_accuracy_by_answer_type{suffix}",
                   f"Test accuracy for yes/no questions and for all other answers {note}", height=7.6)
    difference_chart(cells, keys, datasets, f"chart_attention_vs_mlp{suffix}")

    print("kinds of error")
    errors = {}
    for key in keys:
        # SLAKE is always read, because panel (b) of the error charts shows its question topics
        errors[key] = {dataset: error_numbers(dataset, key) for dataset in dict.fromkeys(datasets + ("slake",))}
        for dataset in datasets:           # the kinds add up to 1 - accuracy of the MLP head, as reported before
            stored = 100 * (1 - cells[f"{dataset}__{key}"]["groups"]["all"]["acc"]["mlp"]["mean"])
            d = errors[key][dataset]
            assert abs(d["error"][0] - stored) < 1e-6, (key, dataset, d["error"][0], stored)
            assert abs(sum(v[0] for v in d["kinds"].values()) - stored) < 1e-6
    longest = max(m + s for numbers in errors.values() for d in numbers.values() for m, s in d["kinds"].values())
    limit = max(34, 10 * int(np.ceil(longest / 10)) + 4)              # one scale for the four encoder charts
    for key in keys:
        error_chart(key, errors[key], datasets, f"chart_errors_{key}{suffix}", limit)
    write_error_table(errors, datasets, f"error_categories{suffix}")

    if "vqa_med" in datasets:
        print("VQA-Med 2019 by category")
        vqa_med_chart(cells, keys, "chart_vqa_med_by_category")
    print("written to", OUT_DIR)


if __name__ == "__main__":
    main()
