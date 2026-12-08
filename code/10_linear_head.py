"""
Step 10. Ablation: what does the hidden layer of the answer head add?

The answer head of steps 2 and 7 is an MLP: one or two hidden layers between the frozen embeddings and
the answer scores. Here the question-only and the multimodal head are trained again with NO hidden
layer, so the head is one linear layer. Everything else is the training code of step 2 itself (it is
imported, not copied).

Why the comparison says something. The multimodal head sees [image embedding, question embedding]. With
one linear layer the score of an answer is
        (a part that depends only on the image) + (a part that depends only on the question).
The question can then narrow down the kind of answer and the image can pick among them, but what the
image means cannot depend on what was asked. A hidden layer removes that restriction.

Settings of the linear head:
  * the longer schedule of step 7 (up to 400 epochs, patience 40), so it is compared with the MLP heads
    of results\\benchmark\\cells_long, which were trained on the same schedule;
  * a linear layer has no size to choose, so its learning rate is chosen instead: on the validation
    split, with the three tuning seeds of step 2, from LEARNING_RATES. If the largest value wins, the
    values of LARGER_RATES are tried one by one until the chosen value is no longer the largest tried;
  * 10 training seeds, same seeds and same batch order as the MLP heads.

Results:  results\\benchmark\\linear_head\\<dataset>__<encoder>.json / .npz   (one cell)
          results\\benchmark\\linear_head_metrics.json, linear_head_summary.md (--summarize)

Run from the FinalProject folder (after step 7 with and without --long):
    .venv\\Scripts\\python.exe code\\10_linear_head.py --encoder all --dataset all
    .venv\\Scripts\\python.exe code\\10_linear_head.py --summarize
"""
import argparse
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import BENCH_DIR, DATASETS, ENCODERS, MAIN_DATASETS, load_rows


def load_step7():
    """Import 07_run_benchmark.py as a module (its file name starts with a digit)."""
    spec = importlib.util.spec_from_file_location("step7", Path(__file__).with_name("07_run_benchmark.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load_step7()               # load_cell, the folders of the finished cells, the longer schedule
exp = bench.exp                    # the training code of step 2
LINEAR_DIR = BENCH_DIR / "linear_head"
LEARNING_RATES = [1e-3, 3e-3, 1e-2, 3e-2]          # 1e-3 is the learning rate of the MLP heads
LARGER_RATES = [1e-1, 3e-1]                        # tried only while the largest value tried so far is the best
ARMS = {"question_only": "question", "multimodal": "both"}
GROUPS = ("all", "yes/no", "other")                # all test questions / answer is yes or no / any other answer


# ---------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------
def train_cell(dataset, encoder, device, n_seeds):
    """Train the linear heads of one cell and store their test predictions."""
    start = time.time()
    IMG, QST, data, vocab = bench.load_cell(dataset, encoder, device)
    te = data["test"]
    info = {"train_settings": None, "n_seeds": n_seeds,
            "learning_rate": {}, "tuning": [], "val_acc": {}, "best_epochs": {}}
    predictions = {}
    standard_lr = exp.TRAIN["lr"]
    for arm, kind in ARMS.items():
        in_dim = exp.make_inputs(kind, IMG[:1], QST[:1]).shape[1]
        # depth 0: the body of AnswerHead is empty, so its classifier is one linear layer on the embeddings
        net = {"hidden": in_dim, "depth": 0, "dropout": 0.0}
        best, rates, larger = None, list(LEARNING_RATES), list(LARGER_RATES)
        while rates:
            lr = rates.pop(0)
            exp.TRAIN["lr"] = lr
            accs = [exp.train_model(kind, net, s, IMG, QST, data, len(vocab))[1] for s in exp.TUNE_SEEDS]
            info["tuning"].append({"arm": arm, "lr": lr, "mean_val_acc": float(np.mean(accs)),
                                   "sd_val_acc": float(np.std(accs, ddof=1))})
            # of equal values the first (smallest) is taken; the margin keeps float rounding from deciding a tie
            if best is None or np.mean(accs) > best[0] + 1e-6:
                best = (float(np.mean(accs)), lr)
            if not rates and best[1] == lr and larger:        # the largest value tried is the best: go on
                rates.append(larger.pop(0))
        exp.TRAIN["lr"] = best[1]
        info["learning_rate"][arm] = best[1]
        val_acc, best_epoch, test_pred = [], [], []
        for seed in range(n_seeds):
            model, acc, epoch = exp.train_model(kind, net, seed, IMG, QST, data, len(vocab))
            val_acc.append(acc); best_epoch.append(epoch)
            test_pred.append(exp.predict(model, exp.make_inputs(kind, IMG[te["img"]], QST[te["q"]])).cpu().numpy())
        predictions[arm] = np.array(test_pred)
        info["val_acc"][arm] = exp.mean_sd(val_acc)
        info["best_epochs"][arm] = [int(e) for e in best_epoch]
        exp.TRAIN["lr"] = standard_lr
    info["train_settings"] = {k: v for k, v in exp.TRAIN.items() if k != "lr"}
    info["seconds"] = round(time.time() - start)
    LINEAR_DIR.mkdir(parents=True, exist_ok=True)
    (LINEAR_DIR / f"{dataset}__{encoder}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    np.savez_compressed(                   # raw predictions, so every number can be recomputed independently
        LINEAR_DIR / f"{dataset}__{encoder}.npz", vocab=np.array(vocab), test_y=te["y"].cpu().numpy(),
        test_img=te["img"].cpu().numpy(), test_q=te["q"].cpu().numpy(),
        test_qid=np.array([str(r["qid"]) for r in te["rows"]]),
        **{f"test_pred__{arm}": p.astype(np.int16) for arm, p in predictions.items()})
    acc = {arm: 100 * (p == te["y"].cpu().numpy()[None]).mean() for arm, p in predictions.items()}
    print(f"{dataset:9s} {encoder:11s} linear head: question-only {acc['question_only']:.1f}  "
          f"multimodal {acc['multimodal']:.1f}  learning rates {info['learning_rate']}  {info['seconds']} s",
          flush=True)


# ---------------------------------------------------------------------------------------------
# Scoring (from the stored predictions only)
# ---------------------------------------------------------------------------------------------
def combination_ci(terms, clusters, seed=0):
    """95% interval of a signed sum of mean accuracies, e.g. [(+1, a), (-1, b)] for mean(a) - mean(b).

    Same method as bootstrap_ci() of step 2: test images are resampled (all questions of one image
    together, the same draw for every term) and the training seeds of every term are resampled on
    their own. With the terms [(+1, a), (-1, b)] it returns exactly what bootstrap_ci(a, clusters, b) does.
    """
    _, inv = np.unique(clusters, return_inverse=True)
    n_img = inv.max() + 1
    counts = np.bincount(inv, minlength=n_img)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n_img, np.full(n_img, 1.0 / n_img), size=exp.N_BOOT)       # how often each image is drawn
    boot = np.zeros(exp.N_BOOT)
    for sign, x in terms:
        sums = np.stack([np.bincount(inv, weights=row, minlength=n_img) for row in x])            # [seeds, images]
        v = rng.multinomial(len(x), np.full(len(x), 1.0 / len(x)), size=exp.N_BOOT) / len(x)      # seed weights
        boot += sign * ((v @ sums) * w).sum(1) / (w @ counts)
    return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def score_cell(dataset, encoder):
    """Linear head against the MLP head of the same cell, for all questions and by kind of answer."""
    name = f"{dataset}__{encoder}"
    with np.load(LINEAR_DIR / f"{name}.npz") as f:
        y, clusters, qid = f["test_y"], f["test_img"], f["test_qid"]
        pred = {"linear": {arm: f[f"test_pred__{arm}"].astype(np.int64) for arm in ARMS}}
    rules = {}
    for head, folder in (("mlp", bench.LONG_DIR), ("mlp_standard", bench.CELL_DIR)):
        with np.load(folder / f"{name}.npz") as f:
            # the same test rows in the same order in all three files
            assert (np.array_equal(f["test_y"], y) and np.array_equal(f["test_img"], clusters)
                    and np.array_equal(f["test_qid"], qid)), name
            pred[head] = {arm: f[f"test_pred__{arm}"].astype(np.int64) for arm in ARMS}
            if head == "mlp_standard":         # the two rules without training do not depend on the schedule
                rules = {arm: (f[f"test_pred__{arm}"].astype(np.int64) == y[None]).astype(float)
                         for arm in ("question_prior_lookup", "nearest_neighbour")}
    correct = {head: {arm: (p == y[None]).astype(float) for arm, p in arms.items()} for head, arms in pred.items()}

    # the stored cells must give the same accuracy here as in the benchmark tables
    stored = {"mlp": json.loads((bench.LONG_DIR / f"{name}.json").read_text(encoding="utf-8")),
              "mlp_standard": json.loads((bench.CELL_DIR / f"{name}.json").read_text(encoding="utf-8"))}
    for head, cell in stored.items():
        for arm in ARMS:
            assert abs(correct[head][arm].mean() - cell["arms"][arm]["test_acc"]["mean"]) < 1e-9, (name, head, arm)

    rows = load_rows(dataset)["test"]
    assert [str(r["qid"]) for r in rows] == qid.tolist(), name
    yes_no = np.array([r["answer"] in ("yes", "no") for r in rows])        # the rule of step 7
    assert int(yes_no.sum()) == stored["mlp"]["arms"]["multimodal"]["by_group"]["answer: yes/no"]["n"], name
    masks = {"all": np.ones(len(y), bool), "yes/no": yes_no, "other": ~yes_no}

    def diff(terms, mask):
        value = sum(sign * x[:, mask].mean() for sign, x in terms)
        return {"diff": float(value),
                "ci95": combination_ci([(sign, x[:, mask]) for sign, x in terms], clusters[mask])}

    groups, c = {}, correct
    for group, mask in masks.items():
        g = {"n": int(mask.sum()), "n_images": int(len(np.unique(clusters[mask])))}
        for head in c:
            g[head] = {arm: {**exp.mean_sd(c[head][arm][:, mask].mean(1)),
                             "ci95": combination_ci([(1, c[head][arm][:, mask])], clusters[mask])} for arm in ARMS}
        # what the hidden layer adds: MLP minus linear head, same schedule
        g["hidden_layer_adds"] = {arm: diff([(1, c["mlp"][arm]), (-1, c["linear"][arm])], mask) for arm in ARMS}
        # what the image adds, for each kind of head
        g["gain_from_image"] = {head: diff([(1, c[head]["multimodal"]), (-1, c[head]["question_only"])], mask)
                                for head in c}
        # how much more the image adds with a hidden layer
        g["gain_difference"] = diff([(1, c["mlp"]["multimodal"]), (-1, c["mlp"]["question_only"]),
                                     (-1, c["linear"]["multimodal"]), (1, c["linear"]["question_only"])], mask)
        # the two rules without training, and each multimodal head against the nearest-neighbour rule
        g["rules"] = {arm: float(x[:, mask].mean()) for arm, x in rules.items()}
        g["minus_nearest_neighbour"] = {head: diff([(1, c[head]["multimodal"]), (-1, rules["nearest_neighbour"])], mask)
                                        for head in ("linear", "mlp")}
        groups[group] = g

    # the helper must agree with the interval function of step 2
    a, b = correct["mlp"]["multimodal"], correct["linear"]["multimodal"]
    assert groups["all"]["hidden_layer_adds"]["multimodal"]["ci95"] == exp.bootstrap_ci(a, clusters, b), name

    info = json.loads((LINEAR_DIR / f"{name}.json").read_text(encoding="utf-8"))
    limit = info["train_settings"]["max_epochs"] - info["train_settings"]["patience"]
    return {"dataset": dataset, "encoder": encoder, "groups": groups,
            "mlp_settings": {"networks": {arm: stored["mlp"]["settings"]["networks"][arm] for arm in ARMS},
                             "train": stored["mlp"]["settings"]["train"]},
            "linear_training": {**info, "runs_at_the_limit": {arm: int(sum(e > limit for e in info["best_epochs"][arm]))
                                                              for arm in ARMS}}}


def first_run():
    """Test accuracy and learning rates of the first run, which tried only LEARNING_RATES (read from its log)."""
    path, out = BENCH_DIR / "logs" / "linear_head.log", {}
    pattern = re.compile(r"^(\w+)\s+(\w+)\s+linear head: question-only ([\d.]+)\s+multimodal ([\d.]+)\s+"
                         r"learning rates \{'question_only': ([\d.e-]+), 'multimodal': ([\d.e-]+)\}")
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            m = pattern.match(line)
            if m:
                out[f"{m[1]}__{m[2]}"] = {"question_only": {"acc": float(m[3]), "lr": float(m[5])},
                                          "multimodal": {"acc": float(m[4]), "lr": float(m[6])}}
    return out


# ---------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------
def summarize():
    num, ci = bench.num, bench.ci
    cells = {}
    for dataset in MAIN_DATASETS:
        for encoder in ENCODERS:
            name = f"{dataset}__{encoder}"
            if all((folder / f"{name}.npz").exists() for folder in (LINEAR_DIR, bench.LONG_DIR, bench.CELL_DIR)):
                cells[name] = score_cell(dataset, encoder)
    if not cells:
        print("no finished cell")
        return
    earlier = first_run()
    (BENCH_DIR / "linear_head_metrics.json").write_text(
        json.dumps({"learning_rates": LEARNING_RATES, "larger_learning_rates": LARGER_RATES, "cells": cells,
                    "first_run_with_four_learning_rates": earlier}, indent=2), encoding="utf-8")

    pm = lambda a: f"{100 * a['mean']:.1f} ± {100 * a['sd']:.1f}"
    dci = lambda d: f"{num(100 * d['diff'], sign=True)} {ci(d['ci95'])}"
    label = lambda c: f"| {DATASETS[c['dataset']]['label']} | {ENCODERS[c['encoder']]['label']} |"
    first = next(iter(cells.values()))
    sched = first["linear_training"]["train_settings"]
    L = ["# Ablation: the answer head without its hidden layer", "",
         "The answer head of the benchmark is an MLP (one or two hidden layers). Here the question-only and the "
         "multimodal head are trained again as ONE linear layer from the embeddings to the answer scores. "
         "Everything else is unchanged: frozen embeddings, the training code of step 2, 10 seeds, exact-match "
         "scoring. Values are test accuracy in percent, mean ± SD over 10 seeds; 95% intervals resample test "
         "images and training seeds.", "",
         f"Both kinds of head use the longer schedule (up to {sched['max_epochs']} epochs, patience "
         f"{sched['patience']}). MLP = the heads of step 7 with that schedule (section 10 of "
         "benchmark_summary.md). The learning rate of the linear head is chosen on the validation split from "
         f"{', '.join(f'{x:g}' for x in LEARNING_RATES)}; where the largest value wins, "
         f"{' and then '.join(f'{x:g}' for x in LARGER_RATES)} are tried as well (section 4). The MLP heads keep "
         "their learning rate of 0.001 and have their size chosen instead.", "",
         "Why a linear layer is a meaningful comparison. With one linear layer on [image embedding, question "
         "embedding] the score of every answer is a part that depends only on the image plus a part that depends "
         "only on the question. The question can narrow down the kind of answer and the image can pick among "
         "them. For a yes/no question the head compares the score of \"yes\" with the score of \"no\", and "
         "the image part of that comparison is the same whatever is asked. The image can therefore only push "
         "every yes/no question about it the same way; it cannot support yes for one question and no for "
         "another. A hidden layer removes that restriction.", "",
         "What this does and does not imply. The image can still move all yes/no answers of one image together, "
         "so a gain of exactly zero is not implied; how much is left is a result (section 2a). The same "
         "restriction holds between any two answers, not only yes and no; the tables show what it costs for "
         "each kind of answer. And a hidden layer is not the only way around it: a rule that is not a sum of an "
         "image part and a question part, such as the nearest-neighbour rule, is not restricted either "
         "(section 3).", "",
         "## 1. All test questions", "",
         "| Dataset | Encoder | Question-only: linear | Question-only: MLP | Multimodal: linear | Multimodal: MLP | "
         "Hidden layer adds, multimodal (95% CI) | Hidden layer adds, question-only (95% CI) | "
         "Gain from the image: linear (95% CI) | Gain from the image: MLP (95% CI) | "
         "Difference of the two gains (95% CI) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells.values():
        g = c["groups"]["all"]
        L.append(f"{label(c)} {pm(g['linear']['question_only'])} | {pm(g['mlp']['question_only'])} | "
                 f"{pm(g['linear']['multimodal'])} | {pm(g['mlp']['multimodal'])} | "
                 f"{dci(g['hidden_layer_adds']['multimodal'])} | {dci(g['hidden_layer_adds']['question_only'])} | "
                 f"{dci(g['gain_from_image']['linear'])} | {dci(g['gain_from_image']['mlp'])} | "
                 f"{dci(g['gain_difference'])} |")
    L += ["", "Difference of the two gains = gain from the image with the MLP minus gain from the image with the "
          "linear head. It equals what the hidden layer adds to the multimodal head minus what it adds to the "
          "question-only head."]

    titles = {"yes/no": "## 2a. Questions whose answer is yes or no",
              "other": "## 2b. Questions with any other answer"}
    for group, title in titles.items():
        L += ["", title, "",
              "| Dataset | Encoder | Questions / images | Question-only: linear | Question-only: MLP | "
              "Multimodal: linear | Multimodal: MLP | Hidden layer adds, multimodal (95% CI) | "
              "Hidden layer adds, question-only (95% CI) | "
              "Gain from the image: linear (95% CI) | Gain from the image: MLP (95% CI) | "
              "Difference of the two gains (95% CI) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in cells.values():
            g = c["groups"][group]
            L.append(f"{label(c)} {g['n']} / {g['n_images']} | "
                     f"{pm(g['linear']['question_only'])} | {pm(g['mlp']['question_only'])} | "
                     f"{pm(g['linear']['multimodal'])} | {pm(g['mlp']['multimodal'])} | "
                     f"{dci(g['hidden_layer_adds']['multimodal'])} | {dci(g['hidden_layer_adds']['question_only'])} | "
                     f"{dci(g['gain_from_image']['linear'])} | {dci(g['gain_from_image']['mlp'])} | "
                     f"{dci(g['gain_difference'])} |")
    L += ["", "The two groups are defined by the reference answer of the test question. The intervals resample "
          "test images (second number of the third column), not questions."]

    L += ["", "## 3. Against two rules without training", "",
          "Per-question lookup = the most frequent training answer for exactly this question. Nearest neighbour "
          "= the answer of the most similar training example (image similarity + question similarity). Both are "
          "the rules of benchmark_summary.md. The last column is the MLP of the main benchmark tables, trained "
          "with the standard schedule."]
    for group, title in (("all", "All test questions"), ("yes/no", "Questions whose answer is yes or no")):
        L += ["", f"{title}:", "",
              "| Dataset | Encoder | Per-question lookup | Nearest neighbour | Multimodal: linear | Multimodal: MLP | "
              "Linear - nearest neighbour (95% CI) | MLP - nearest neighbour (95% CI) | "
              "Multimodal: MLP, standard schedule |", "|---|---|---|---|---|---|---|---|---|"]
        for c in cells.values():
            g = c["groups"][group]
            L.append(f"{label(c)} {100 * g['rules']['question_prior_lookup']:.1f} | "
                     f"{100 * g['rules']['nearest_neighbour']:.1f} | {pm(g['linear']['multimodal'])} | "
                     f"{pm(g['mlp']['multimodal'])} | {dci(g['minus_nearest_neighbour']['linear'])} | "
                     f"{dci(g['minus_nearest_neighbour']['mlp'])} | {pm(g['mlp_standard']['multimodal'])} |")
    L += ["", "Where the nearest-neighbour rule is as good as the MLP, the comparison with the linear head shows "
          "what a head that only adds an image part to a question part cannot do. It does not show that the "
          "hidden layer does more than copy the answer of the most similar training example."]

    L += ["", "## 4. Training of the linear head", "",
          "Runs at the limit = runs (of 10) whose best epoch is among the last "
          f"{sched['patience']} allowed. Validation accuracy: mean of the three tuning seeds, each at its best "
          "epoch on the split that also stops training, so these values are optimistic.", "",
          "| Dataset | Encoder | Learning rate chosen: question-only / multimodal | "
          "Mean best epoch: question-only / multimodal | Runs at the limit: question-only / multimodal | "
          "Validation accuracy by learning rate, question-only head | "
          "Validation accuracy by learning rate, multimodal head |", "|---|---|---|---|---|---|---|"]
    for c in cells.values():
        t = c["linear_training"]
        tried = lambda arm: ", ".join(f"{row['lr']:g}: {100 * row['mean_val_acc']:.1f}"
                                      for row in t["tuning"] if row["arm"] == arm)
        L.append(f"{label(c)} {t['learning_rate']['question_only']:g} / {t['learning_rate']['multimodal']:g} | "
                 f"{np.mean(t['best_epochs']['question_only']):.0f} / {np.mean(t['best_epochs']['multimodal']):.0f} | "
                 f"{t['runs_at_the_limit']['question_only']} / {t['runs_at_the_limit']['multimodal']} | "
                 f"{tried('question_only')} | {tried('multimodal')} |")
    # heads whose learning rate is not the one of the first run, which tried only the four values
    moved = [(c, arm, earlier[name][arm]) for name, c in cells.items() if name in earlier for arm in ARMS
             if earlier[name][arm]["lr"] != c["linear_training"]["learning_rate"][arm]]
    largest_move = 0.0
    if earlier:
        L += ["", "How the rule for the learning rate came about. A first run tried only the four values "
              f"{', '.join(f'{x:g}' for x in LEARNING_RATES)} (log: logs\\linear_head.log). Every VQA-RAD head "
              f"then chose the largest of them, so {' and '.join(f'{x:g}' for x in LARGER_RATES)} were added "
              "and all cells were trained again. The test accuracies of the first run had been seen when the "
              "rule was extended."]
        if moved:
            parts = []
            for c, arm, old in moved:
                new = 100 * c["groups"]["all"]["linear"][arm]["mean"]
                largest_move = max(largest_move, abs(new - old["acc"]))
                parts.append(f"{DATASETS[c['dataset']]['label']} / {ENCODERS[c['encoder']]['label']} / "
                             f"{arm.replace('_', '-')} {old['acc']:.1f} -> {new:.1f}")
            L += ["", "Heads whose learning rate changed, test accuracy first run -> final: " + "; ".join(parts) + "."]

    at_top = [f"{DATASETS[c['dataset']]['label']} / {ENCODERS[c['encoder']]['label']} / {arm.replace('_', '-')}"
              for c in cells.values() for arm in ARMS if c["linear_training"]["learning_rate"][arm] == LARGER_RATES[-1]]
    nets = [c["mlp_settings"]["networks"] for c in cells.values()]
    deep = {arm: sum(n[arm]["depth"] == 2 for n in nets) for arm in ARMS}
    dropouts = sorted({n[arm]["dropout"] for n in nets for arm in ARMS})
    L += ["", "## 5. Limits", "",
          "- The two kinds of head are not tuned in the same way: the MLP has its size chosen (8 settings, "
          "learning rate 0.001), the linear head has its learning rate chosen (4 values, up to 6 where the "
          "largest wins). Each is chosen on the validation split with the same three tuning seeds. The MLP sizes "
          "were chosen with the standard schedule and reused for the longer one; the learning rate of the linear "
          "head was chosen with the longer schedule.",
          "- The MLP differs from the linear head in more than one hidden layer: it uses dropout ("
          f"{' or '.join(f'{x:g}' for x in dropouts)}), and {deep['question_only']} of {len(nets)} question-only "
          f"and {deep['multimodal']} of {len(nets)} multimodal heads have two hidden layers.",
          "- The intervals cover test images and training seeds, not the choice of learning rate or network size."
          + (f" On VQA-RAD the choice of learning rate alone moved the test accuracy of a linear head by up to "
             f"{largest_move:.1f} points (section 4), as much as the differences between the heads there."
             if largest_move else ""),
          "- Many intervals are shown and none is adjusted for their number. One interval that just excludes 0, "
          "or just includes it, is weak evidence.",
          *([f"- For {len(at_top)} linear head{'s' if len(at_top) > 1 else ''} the largest learning rate tried "
             f"({LARGER_RATES[-1]:g}) is the one chosen ({'; '.join(at_top)}), so a still larger value was not "
             "ruled out."] if at_top else []),
          "- The linear head is one linear layer on the two embeddings put side by side. Other heads without a "
          "hidden layer are possible, for example one that first multiplies the two embeddings; they are not "
          "tested, so the result is about this head.",
          "- The nearest-neighbour rule needs no training and no hidden layer and is not restricted like the "
          "linear head (section 3). The ablation shows what the linear head cannot do, not that the MLP has "
          "learned more than such a rule.",
          "- Only the question-only and the multimodal head are repeated, not the image-only head and not the "
          "contrastive head.",
          "- VQA-RAD is small (63 test images); its intervals are wide.",
          "- As everywhere in this benchmark, the encoders are frozen and give one embedding per image and per "
          "question. The comparison shows what the hidden layer adds on top of these embeddings, not what a "
          "larger fusion module on patch-level features would add."]
    (BENCH_DIR / "linear_head_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", BENCH_DIR / "linear_head_summary.md", f"({len(cells)} cells)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", help="one of " + ", ".join(MAIN_DATASETS) + ", or all")
    parser.add_argument("--encoder", default="all", help="one of " + ", ".join(ENCODERS) + ", or all")
    parser.add_argument("--seeds", type=int, default=10, help="number of training seeds for the final runs")
    parser.add_argument("--force", action="store_true", help="run a cell again even if its result exists")
    parser.add_argument("--summarize", action="store_true", help="only write the tables over all finished cells")
    args = parser.parse_args()
    if args.summarize:
        summarize()
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True, warn_only=True)
    exp.TRAIN.update(bench.LONG_SCHEDULE)
    for dataset in (MAIN_DATASETS if args.dataset == "all" else [args.dataset]):
        for encoder in (ENCODERS if args.encoder == "all" else [args.encoder]):
            if (LINEAR_DIR / f"{dataset}__{encoder}.npz").exists() and not args.force:
                continue
            train_cell(dataset, encoder, device, args.seeds)


if __name__ == "__main__":
    main()
