"""
Step 7. The wider benchmark: the same probe for every encoder and dataset, plus the pair test.

One "cell" is one encoder on one dataset. For every cell this script repeats exactly what step 2 does
for BiomedCLIP on SLAKE, with the training code of step 2 itself (it is imported, not copied):

  * network size chosen per model on the validation split (same grid, same three tuning seeds);
  * image-only, question-only and multimodal answer heads, 10 training seeds each;
  * reference baselines without training (majority answer, per-question lookup, nearest neighbour);
  * on SLAKE also the multimodal head with the same-question contrastive loss (weight 0.1).

New in this step is the PAIR TEST. Take two test questions that are word-for-word the same, asked about
two different images, with two different correct answers. The pair counts only if the model answers
both correctly. A model that ignores the image gives both images the same answer, so it scores exactly
0 on this test no matter how good its guesses are. Ordinary accuracy cannot separate the two.

--long repeats the final training of every finished cell with a four times longer schedule (same
network sizes) to show how much the numbers depend on when training stops.

Results:  results\\benchmark\\cells\\<dataset>__<encoder>.json / .npz        (one cell)
          results\\benchmark\\cells_long\\<dataset>__<encoder>.json / .npz   (--long)
          results\\benchmark\\near_copies\\<dataset>.json                    (image check, made once)
          results\\benchmark\\benchmark_metrics.json, benchmark_summary.md  (--summarize)

Run from the FinalProject folder (after step 6):
    .venv\\Scripts\\python.exe code\\07_run_benchmark.py --encoder all --dataset all
    .venv\\Scripts\\python.exe code\\07_run_benchmark.py --encoder all --dataset all --long
    .venv\\Scripts\\python.exe code\\07_run_benchmark.py --summarize
"""
import argparse
import importlib.util
import itertools
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic GPU runs

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import (BENCH_DIR, DATASETS, ENCODERS, FEATURE_DIR, MAIN_DATASETS, PREPARED_DIR, RESULT_DIR,
                          feature_file, image_path, load_rows)


def load_step2():
    """Import 02_run_experiments.py as a module (its file name starts with a digit)."""
    spec = importlib.util.spec_from_file_location("step2", Path(__file__).with_name("02_run_experiments.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


exp = load_step2()                 # train_model, predict, make_inputs, bootstrap_ci, mean_sd, GRID, ...
CONTRASTIVE_LAMBDA = 0.1           # the weight shown in the first part of the project
CELL_DIR = BENCH_DIR / "cells"
LONG_DIR = BENCH_DIR / "cells_long"
LONG_SCHEDULE = {"max_epochs": 400, "patience": 40}   # --long: four times the epochs of step 2
NEAR_COPY = 0.98                   # two images are "near copies" if their thumbnails correlate above this
SPLITS = ("train", "validate", "test")


# ---------------------------------------------------------------------------------------------
# Data of one cell
# ---------------------------------------------------------------------------------------------
def load_cell(dataset, encoder, device):
    """Same as load_data() of step 2, for any dataset and encoder."""
    feats = np.load(feature_file(dataset, encoder))
    image_row = {name: i for i, name in enumerate(feats["image_names"].tolist())}
    question_row = {q: i for i, q in enumerate(feats["questions"].tolist())}
    IMG = F.normalize(torch.tensor(feats["image_emb"]), dim=1).to(device)
    QST = F.normalize(torch.tensor(feats["question_emb"]), dim=1).to(device)

    rows = load_rows(dataset)
    vocab = sorted({r["answer"] for r in rows["train"]})      # answer vocabulary = training answers
    answer_id = {a: i for i, a in enumerate(vocab)}
    unseen = {}   # answers that never occur in training can never be predicted and always count as wrong
    data = {}
    for split in SPLITS:
        y = [answer_id[r["answer"]] if r["answer"] in answer_id
             else len(vocab) + unseen.setdefault(r["answer"], len(unseen)) for r in rows[split]]
        data[split] = {
            "rows": rows[split],
            "img": torch.tensor([image_row[r["img_name"]] for r in rows[split]], device=device),
            "q": torch.tensor([question_row[r["question"]] for r in rows[split]], device=device),
            "y": torch.tensor(y, device=device),
        }
    return IMG, QST, data, vocab


def near_copies(dataset):
    """For every test image: its highest thumbnail correlation with any training image.

    Counting identical files misses neighbouring slices of one scan that sit on both sides of a split.
    Here every image is reduced to a 32 x 32 grey thumbnail and compared with every training image.
    The result is computed once per dataset and stored.
    """
    path = BENCH_DIR / "near_copies" / f"{dataset}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    from PIL import Image
    rows = load_rows(dataset)
    names = {split: sorted({r["img_name"] for r in rows[split]}) for split in ("train", "test")}

    def thumbnails(image_names):
        out = []
        for name in image_names:
            with Image.open(image_path(dataset, name)) as im:
                v = np.asarray(im.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float64).ravel()
            v = v - v.mean()
            out.append(v / max(np.linalg.norm(v), 1e-9))
        return np.array(out)

    corr = thumbnails(names["test"]) @ thumbnails(names["train"]).T
    best = {name: {"correlation": float(c.max()), "train_image": names["train"][int(c.argmax())]}
            for name, c in zip(names["test"], corr)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(best, indent=1), encoding="utf-8")
    return best


def repeats(rows):
    """Rows that say the same thing twice, and image-question combinations with several answers."""
    exact, answers = Counter(), defaultdict(Counter)
    for r in rows:
        exact[(r["img_name"], r["question"], r["answer"])] += 1
        answers[(r["img_name"], r["question"])][r["answer"]] += 1
    return sum(n - 1 for n in exact.values()), sum(len(c) > 1 for c in answers.values()), answers


# ---------------------------------------------------------------------------------------------
# Pair test
# ---------------------------------------------------------------------------------------------
def build_partners(test):
    """partner[i, j] = 1 if test items i and j ask the same question about different images
    and their correct answers differ."""
    q, img, y = test["q"], test["img"], test["y"]
    return ((q[:, None] == q[None, :]) & (img[:, None] != img[None, :]) & (y[:, None] != y[None, :])).float()


def pair_bootstrap(correct, partner, clusters, seed=0):
    """Resampled values of the pair accuracy. correct: [seeds, items] tensor of 0/1.

    Test images and training seeds are resampled, as everywhere else. A drawn image counts in both
    roles of a pair. Every item spreads a fixed weight of 1 over its partners, so each resampled value
    is a ratio of two weighted sums over pairs, and an item whose partners were not drawn simply adds
    nothing to either sum. The same seed gives the same draws, so the values of two models can be
    subtracted to get the interval of their difference.
    """
    device = partner.device
    n_seeds = len(correct)
    degree = partner.sum(1)
    rng = np.random.default_rng(seed)
    _, inv = np.unique(clusters, return_inverse=True)
    n_img = inv.max() + 1
    inv_t = torch.tensor(inv, device=device)
    weight_t = (partner / degree.clamp(min=1)[:, None]).T          # weight_t[j, i] = weight of partner j for item i
    boot = []
    for _ in range(exp.N_BOOT // 200):
        w = torch.tensor(rng.multinomial(n_img, np.full(n_img, 1.0 / n_img), size=200), device=device).float()
        u = torch.tensor(rng.multinomial(n_seeds, np.full(n_seeds, 1.0 / n_seeds), size=200) / n_seeds,
                         device=device).float()
        W = w[:, inv_t]                                   # how often each item is drawn   [200, items]
        den = (W * (W @ weight_t)).sum(1)                 # drawn pairs, weighted
        num = torch.zeros_like(den)
        for s in range(n_seeds):
            Wc = W * correct[s][None]                     # drawn items that are answered correctly
            num += u[:, s] * (Wc * (Wc @ weight_t)).sum(1)
        boot.append((num / den.clamp(min=1e-9)).cpu().numpy())
    return np.concatenate(boot)


def pair_test(pred, y, partner, clusters, seed=0):
    """Scores of one model on the pair test. pred: [seeds, items] answer ids (numpy).

    pair accuracy : share of an item's partners for which BOTH answers are right, averaged over the
                    items that have a partner
    same answer   : share of an item's partners that get the same answer as the item itself
                    (at least one of the two is then wrong)
    """
    device = partner.device
    pred_t = torch.tensor(pred, device=device)
    correct = (pred_t == torch.tensor(y, device=device)[None]).float()          # [seeds, items]
    degree = partner.sum(1)
    has = degree > 0
    both = correct * (correct @ partner)                                         # partners with both right
    pair_acc = (both[:, has] / degree[has]).mean(1).cpu().numpy()
    same = torch.stack([((pred_t[s][:, None] == pred_t[s][None, :]).float() * partner).sum(1)
                        for s in range(len(pred))])
    same_rate = (same[:, has] / degree[has]).mean(1).cpu().numpy()
    single = correct[:, has].mean(1).cpu().numpy()
    boot = pair_bootstrap(correct, partner, clusters, seed)
    return {"pair_accuracy": exp.mean_sd(pair_acc),
            "pair_accuracy_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "same_answer_for_both_images": exp.mean_sd(same_rate),
            "accuracy_on_these_items": exp.mean_sd(single)}


# ---------------------------------------------------------------------------------------------
# One cell
# ---------------------------------------------------------------------------------------------
def tune_cell(IMG, QST, data, n_answers):
    """Network size per model, chosen on validation accuracy exactly as in step 2
    (highest mean over the tuning seeds; of equal values the first in grid order)."""
    selected, table = {}, []
    for arm, kind in exp.INPUTS.items():
        best = None
        for hidden, depth, dropout in itertools.product(exp.GRID["hidden"], exp.GRID["depth"], exp.GRID["dropout"]):
            net = {"hidden": hidden, "depth": depth, "dropout": dropout}
            accs = [exp.train_model(kind, net, s, IMG, QST, data, n_answers)[1] for s in exp.TUNE_SEEDS]
            table.append({"arm": arm, **net, "mean_val_acc": float(np.mean(accs)),
                          "sd_val_acc": float(np.std(accs, ddof=1))})
            if best is None or np.mean(accs) > best[0]:
                best = (float(np.mean(accs)), net)
        selected[arm] = best[1]
    return selected, table


def train_cell(dataset, encoder, device, n_seeds, networks=None, cell_dir=CELL_DIR):
    """Train the answer heads of one cell and store their test predictions.

    networks=None tunes the network sizes first; --long passes the sizes of the finished standard cell.
    """
    start = time.time()
    IMG, QST, data, vocab = load_cell(dataset, encoder, device)
    te = data["test"]
    selected, tuning = tune_cell(IMG, QST, data, len(vocab)) if networks is None else (networks, [])
    arms = [(arm, kind, selected[arm], 0.0, None) for arm, kind in exp.INPUTS.items()]
    if dataset == "slake":
        pairs = exp.build_same_question_pairs(data["train"], device)
        arms.append(("contrastive", "both", selected["multimodal"], CONTRASTIVE_LAMBDA, pairs))
    training = {"networks": selected, "n_seeds": n_seeds, "train_settings": dict(exp.TRAIN),
                "val_acc": {}, "best_epoch": {}, "best_epochs": {}, "tuning": tuning}
    predictions = {}
    for arm, kind, net, lam, pairs in arms:
        val_acc, best_epoch, test_pred = [], [], []
        for seed in range(n_seeds):
            model, acc, epoch = exp.train_model(kind, net, seed, IMG, QST, data, len(vocab), lam, pairs)
            val_acc.append(acc); best_epoch.append(epoch)
            test_pred.append(exp.predict(model, exp.make_inputs(kind, IMG[te["img"]], QST[te["q"]])).cpu().numpy())
        predictions[arm] = np.array(test_pred)
        training["val_acc"][arm] = exp.mean_sd(val_acc)
        training["best_epoch"][arm] = exp.mean_sd(best_epoch)
        training["best_epochs"][arm] = [int(e) for e in best_epoch]
    training["seconds"] = round(time.time() - start)
    cell_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cell_dir / f"{dataset}__{encoder}.npz",
                        **{f"test_pred__{arm}": p.astype(np.int16) for arm, p in predictions.items()})
    return training


def score_cell(dataset, encoder, device, training=None, cell_dir=CELL_DIR):
    """All numbers of one cell, computed from the stored test predictions of its trained heads.

    training=None scores a finished cell again without any training (--rescore).
    """
    json_path, npz_path = cell_dir / f"{dataset}__{encoder}.json", cell_dir / f"{dataset}__{encoder}.npz"
    if training is None:
        training = json.loads(json_path.read_text(encoding="utf-8"))["training"]
    with np.load(npz_path) as saved:
        results = {arm: saved[f"test_pred__{arm}"].astype(np.int64)
                   for arm in (*exp.INPUTS, "contrastive") if f"test_pred__{arm}" in saved}
    learned = list(results)
    n_seeds = training["n_seeds"]
    IMG, QST, data, vocab = load_cell(dataset, encoder, device)
    tr, te = data["train"], data["test"]
    y = te["y"].cpu().numpy()
    clusters = te["img"].cpu().numpy()                     # bootstrap unit = test image
    test_q = te["q"].cpu().numpy()

    # ---- reference baselines without training ----
    answer_id = {a: i for i, a in enumerate(vocab)}
    majority = Counter(r["answer"] for r in tr["rows"]).most_common(1)[0][0]
    # per-question lookup: the most frequent training answer for exactly this question (as in step 2)
    by_question = defaultdict(Counter)
    for r in tr["rows"]:
        by_question[r["question"]][r["answer"]] += 1
    by_question = dict(by_question)
    seen = np.array([r["question"] in by_question for r in te["rows"]])
    prior = np.array([answer_id[by_question[r["question"]].most_common(1)[0][0]] if r["question"] in by_question
                      else answer_id[majority] for r in te["rows"]])
    # nearest neighbour: copy the answer of the most similar training example, where similarity is the
    # cosine similarity of the two images plus the cosine similarity of the two questions
    nearest = []
    for i in range(0, len(y), 2048):
        sim = IMG[te["img"][i:i + 2048]] @ IMG[tr["img"]].T + QST[te["q"][i:i + 2048]] @ QST[tr["q"]].T
        nearest.append(tr["y"][sim.argmax(1)])
    results["majority_answer"] = np.full((1, len(y)), answer_id[majority])
    results["question_prior_lookup"] = prior[None]
    results["nearest_neighbour"] = torch.cat(nearest).cpu().numpy()[None]

    # ---- groups of test questions ----
    correct = {arm: (pred == y[None]).astype(float) for arm, pred in results.items()}
    labels = np.unique(y)
    yes_no = np.array([r["answer"] in ("yes", "no") for r in te["rows"]])      # same rule for every dataset
    # how consistently the same question was answered in training (uses training data only)
    top_share = np.array([max(by_question[r["question"]].values()) / sum(by_question[r["question"]].values())
                          if r["question"] in by_question else -1.0 for r in te["rows"]])
    copies = near_copies(dataset)
    copy_corr = np.array([copies[r["img_name"]]["correlation"] for r in te["rows"]])
    groups = {"answer: yes/no": yes_no, "answer: other": ~yes_no,
              "training answers: always the same": top_share == 1.0,
              "training answers: top answer 50 to 99%": (top_share >= 0.5) & (top_share < 1.0),
              "training answers: top answer below 50%": (top_share >= 0.0) & (top_share < 0.5),
              "prior: question not in training set": ~seen,
              # these two use the test answer itself, so they are descriptive only
              "prior: training answer for this question is correct": seen & (prior == y),
              "prior: training answer for this question is wrong": seen & (prior != y),
              "image: near copy of a training image": copy_corr > NEAR_COPY,
              "image: no near copy of a training image": copy_corr <= NEAR_COPY}
    if dataset == "slake":
        for value in ("CLOSED", "OPEN"):       # SLAKE's own label; CLOSED also holds a few either-or questions
            groups[f"slake label: {value}"] = np.array([r["answer_type"] == value for r in te["rows"]])
        for value in sorted({r["content_type"] for r in te["rows"]}):
            groups[f"content: {value}"] = np.array([r["content_type"] == value for r in te["rows"]])

    # ---- pair test ----
    partner = build_partners(te)
    degree = partner.sum(1).cpu().numpy()
    has_partner = degree > 0
    pair_info = {"items_with_partner": int(has_partner.sum()), "pairs": int(degree.sum() // 2),
                 "distinct_questions": int(len(np.unique(test_q[has_partner]))),
                 "images": int(len(np.unique(clusters[has_partner])))}
    # Reference-answer rule: always give the most frequent reference answer of the image-question
    # combination. No model can beat it on accuracy. On the pair test it is close to the maximum; where
    # reference answers conflict, another choice among them can score slightly higher.
    same_item = defaultdict(Counter)
    for i in range(len(y)):
        same_item[(clusters[i], test_q[i])][y[i]] += 1
    oracle = np.array([same_item[(clusters[i], test_q[i])].most_common(1)[0][0] for i in range(len(y))])
    if has_partner.any():
        best = pair_test(oracle[None], y, partner, clusters)
        pair_info["reference_answer_rule"] = {"pair_accuracy": best["pair_accuracy"]["mean"],
                                              "accuracy_on_these_items": best["accuracy_on_these_items"]["mean"]}
        per_question = Counter()
        for i in np.flatnonzero(has_partner):
            per_question[test_q[i]] += degree[i] / 2
        text = {test_q[i]: te["rows"][i]["question"] for i in range(len(y))}
        pair_info["most_frequent_questions"] = [
            {"question": text[q], "share_of_pairs": float(n / (degree.sum() / 2)),
             "share_of_items": float((has_partner & (test_q == q)).sum() / has_partner.sum())}
            for q, n in per_question.most_common(2)]

    # ---- metrics ----
    summary = {}
    for arm, pred in results.items():
        summary[arm] = {
            "val_acc": training["val_acc"].get(arm), "best_epoch": training["best_epoch"].get(arm),
            "test_acc": exp.mean_sd(correct[arm].mean(1)),
            "test_acc_ci95": exp.bootstrap_ci(correct[arm], clusters),
            # macro-F1 over the answer classes that occur in the test split (stored, not used in the tables)
            "macro_f1": exp.mean_sd([f1_score(y, p, labels=labels, average="macro", zero_division=0) for p in pred]),
            "by_group": {name: {"n": int(mask.sum()), "acc": exp.mean_sd(correct[arm][:, mask].mean(1))}
                         for name, mask in groups.items() if mask.any()},
            "pair_test": pair_test(pred, y, partner, clusters) if has_partner.any() else None,
        }
    to_compare = [("multimodal", "question_only"), ("multimodal", "image_only"),
                  ("multimodal", "question_prior_lookup"), ("question_only", "question_prior_lookup"),
                  ("multimodal", "nearest_neighbour")]
    if "contrastive" in results:
        to_compare.append(("contrastive", "multimodal"))
    differences = {f"{a} - {b}": {"accuracy_diff": float(correct[a].mean() - correct[b].mean()),
                                  "accuracy_diff_ci95": exp.bootstrap_ci(correct[a], clusters, correct[b])}
                   for a, b in to_compare}
    if "contrastive" in results and has_partner.any():
        boot = [pair_bootstrap(torch.tensor(correct[arm], device=device, dtype=torch.float32), partner, clusters)
                for arm in ("contrastive", "multimodal")]
        differences["contrastive - multimodal"].update({
            "pair_accuracy_diff": summary["contrastive"]["pair_test"]["pair_accuracy"]["mean"]
                                  - summary["multimodal"]["pair_test"]["pair_accuracy"]["mean"],
            "pair_accuracy_diff_ci95": [float(np.percentile(boot[0] - boot[1], 2.5)),
                                        float(np.percentile(boot[0] - boot[1], 97.5))]})

    train_images = set(tr["img"].tolist())
    image_corr = np.array([c["correlation"] for c in copies.values()])
    repeated, several = {}, {}
    for split in SPLITS:
        repeated[split], several[split], answers = repeats(data[split]["rows"])
    # "answers" now holds the test split: best accuracy of any model that gives one answer per image and question
    n_test = len(y)
    cell = {
        "dataset": dataset, "encoder": encoder,
        "data": {
            "n_questions": {s: len(data[s]["rows"]) for s in SPLITS},
            "n_images": {s: int(len(torch.unique(data[s]["img"]))) for s in SPLITS},
            "answer_vocabulary": len(vocab), "n_test_answer_classes": int(len(labels)),
            "test_answers_outside_vocabulary": int((y >= len(vocab)).sum()),
            "test_yes_no_share": float(yes_no.mean()),
            "test_questions_seen_in_train": float(seen.mean()),
            "test_images_also_in_train": int(sum(i in train_images for i in set(clusters.tolist()))),
            "test_images_near_copy_in_train": {f"correlation_above_{t}": int((image_corr > t).sum())
                                               for t in (0.95, NEAR_COPY, 0.99)},
            "repeated_rows": repeated, "image_question_with_several_answers": several,
            "best_possible_test_acc": {
                "any_answer": sum(max(c.values()) for c in answers.values()) / n_test,
                "training_answers_only": sum(max([n for a, n in c.items() if a in answer_id], default=0)
                                             for c in answers.values()) / n_test},
            "pair_test": pair_info,
        },
        "settings": {"train": training.get("train_settings", exp.TRAIN), "grid": exp.GRID,
                     "tune_seeds": exp.TUNE_SEEDS, "networks": training["networks"],
                     "contrastive_lambda": CONTRASTIVE_LAMBDA if "contrastive" in results else None,
                     "n_seeds": n_seeds, "n_boot": exp.N_BOOT, "embedding_dim": int(IMG.shape[1]),
                     "near_copy_threshold": NEAR_COPY, "torch": torch.__version__,
                     "device": torch.cuda.get_device_name(0) if IMG.is_cuda else "cpu"},
        "arms": summary, "differences": differences,
    }

    # Built-in consistency check: this cell repeats the audited first part of the project.
    if (cell_dir == CELL_DIR and dataset == "slake" and encoder == "biomedclip"
            and (RESULT_DIR / "predictions.npz").exists()):
        old = np.load(RESULT_DIR / "predictions.npz")
        names = {"image_only": "image_only", "question_only": "question_only", "multimodal": "multimodal",
                 "contrastive": f"contrastive_lambda_{CONTRASTIVE_LAMBDA}"}
        cell["agreement_with_step_2_predictions"] = {
            arm: float((results[arm] == old[f"test_pred__{old_name}"][:n_seeds]).mean())
            for arm, old_name in names.items() if arm in results}
    cell["training"] = training            # network sizes, validation accuracy, tuning table, run time

    json_path.write_text(json.dumps(cell, indent=2), encoding="utf-8")
    np.savez_compressed(                   # raw predictions, so every number can be recomputed independently
        npz_path, vocab=np.array(vocab), test_y=y, test_img=clusters, test_q=test_q,
        test_qid=np.array([str(r["qid"]) for r in te["rows"]]), learned_arms=np.array(learned),
        **{f"test_pred__{arm}": pred.astype(np.int16) for arm, pred in results.items()})
    a = summary
    print(f"{dataset:17s} {encoder:11s} question-only {100 * a['question_only']['test_acc']['mean']:.1f}  "
          f"image-only {100 * a['image_only']['test_acc']['mean']:.1f}  "
          f"multimodal {100 * a['multimodal']['test_acc']['mean']:.1f}  "
          f"nearest neighbour {100 * a['nearest_neighbour']['test_acc']['mean']:.1f}", flush=True)


# ---------------------------------------------------------------------------------------------
# Tables over all cells
# ---------------------------------------------------------------------------------------------
def pct(stat):
    return f"{100 * stat['mean']:.1f} ± {100 * stat['sd']:.1f}"


def num(x, sign=False):
    """One decimal; a value that rounds to zero is written 0.0, never -0.0 or +0.0."""
    text = f"{x:+.1f}" if sign else f"{x:.1f}"
    return "0.0" if text in ("-0.0", "+0.0") else text


def ci(pair):
    return f"[{num(100 * pair[0])}, {num(100 * pair[1])}]"


def diff_ci(d, value="accuracy_diff"):
    return f"{num(100 * d[value], sign=True)} {ci(d[value + '_ci95'])}"


def encoder_differences():
    """Multimodal accuracy of one encoder minus another on the same test questions, with an interval.
    Test images are resampled together for both encoders; their training seeds are resampled separately."""
    out = {}
    for dataset in MAIN_DATASETS:
        correct, clusters = {}, None
        for encoder in ENCODERS:
            path = CELL_DIR / f"{dataset}__{encoder}.npz"
            if path.exists():
                with np.load(path) as saved:
                    correct[encoder] = (saved["test_pred__multimodal"] == saved["test_y"][None]).astype(float)
                    clusters = saved["test_img"]
        for a, b in itertools.combinations(correct, 2):
            out[f"{dataset}: {a} - {b}"] = {
                "accuracy_diff": float(correct[a].mean() - correct[b].mean()),
                "accuracy_diff_ci95": exp.bootstrap_ci(correct[a], clusters, correct[b])}
    return out


def summarize():
    cells, long_cells = {}, {}
    for dataset in DATASETS:
        for encoder in ENCODERS:
            for folder, store in ((CELL_DIR, cells), (LONG_DIR, long_cells)):
                path = folder / f"{dataset}__{encoder}.json"
                if path.exists():
                    store[f"{dataset}__{encoder}"] = json.loads(path.read_text(encoding="utf-8"))
    between = encoder_differences()
    extraction = json.loads((FEATURE_DIR / "extraction_info_benchmark.json").read_text(encoding="utf-8"))
    prepared = {name: json.loads((PREPARED_DIR / f"{name}.json").read_text(encoding="utf-8"))["info"]
                for name in DATASETS if name != "slake"}

    def without_tuning(group):
        return {k: {**v, "training": {kk: vv for kk, vv in v["training"].items() if kk != "tuning"}}
                for k, v in group.items()}

    (BENCH_DIR / "benchmark_metrics.json").write_text(
        json.dumps({"cells": without_tuning(cells), "cells_longer_training": without_tuning(long_cells),
                    "encoder_differences": between, "extraction": extraction, "prepared_datasets": prepared,
                    "encoders": {k: {kk: vv for kk, vv in v.items() if kk != "files"} for k, v in ENCODERS.items()},
                    "datasets": DATASETS}, indent=2), encoding="utf-8")

    def cell(dataset, encoder):
        return cells.get(f"{dataset}__{encoder}")

    def arrow(c, group, arms=("question_only", "multimodal"), digits=1, with_n=True):
        """'question-only -> multimodal (n)' for one group of test questions."""
        g = [c["arms"][arm]["by_group"].get(group) for arm in arms]
        if g[0] is None:
            return "none"
        text = " -> ".join(f"{100 * x['acc']['mean']:.{digits}f}" for x in g)
        return f"{text} ({g[0]['n']})" if with_n else text

    first = {d: next((cell(d, e) for e in ENCODERS if cell(d, e)), None) for d in DATASETS}
    L = [f"# Wider benchmark: 4 frozen encoders x {len(MAIN_DATASETS)} Med-VQA datasets", "",
         "Every number is test accuracy in percent, mean ± SD over 10 training seeds of the answer head. "
         "95% intervals resample test images and training seeds, so they describe the average of the 10 heads, "
         "not one single head. The encoders are never trained. An answer counts as right only if it is exactly "
         "the reference answer (after lower-casing); answers outside the training vocabulary always count as "
         "wrong. SLAKE: English questions only.", "",
         "## 1. Datasets", "",
         "| Dataset | Questions train / val / test | Images train / val / test | Test images that are exact copies "
         "of a training image | Test images with a near copy in training | Answer classes | Test answers the head "
         "can give | Best possible accuracy: any answer / training answers only | Test questions seen in train | "
         "Yes/no share of test | Repeated test rows |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in DATASETS:
        c = first[d]
        if c is None:
            continue
        x = c["data"]
        n_te = x["n_questions"]["test"]
        L.append(f"| {DATASETS[d]['label']} | {' / '.join(str(x['n_questions'][s]) for s in SPLITS)} | "
                 f"{' / '.join(str(x['n_images'][s]) for s in SPLITS)} | {x['test_images_also_in_train']} | "
                 f"{x['test_images_near_copy_in_train'][f'correlation_above_{NEAR_COPY}']} | "
                 f"{x['answer_vocabulary']} | {100 * (1 - x['test_answers_outside_vocabulary'] / n_te):.1f} | "
                 f"{100 * x['best_possible_test_acc']['any_answer']:.1f} / "
                 f"{100 * x['best_possible_test_acc']['training_answers_only']:.1f} | "
                 f"{100 * x['test_questions_seen_in_train']:.1f} | {100 * x['test_yes_no_share']:.1f} | "
                 f"{x['repeated_rows']['test']} |")
    notes = ["", f"Near copy: the 32 x 32 grey thumbnail of the test image correlates above {NEAR_COPY} with a "
             "training image (the counts move a little with how the thumbnail is made). Best possible accuracy: what a model reaches that gives one answer per image and "
             "question; it is below 100 where a dataset holds several reference answers for the same image and "
             "question."]
    if first["slake"]:
        n = first["slake"]["data"]["test_images_near_copy_in_train"]
        notes += ["", "SLAKE is split by image, not by patient or scan: neighbouring slices of one scan are on both "
                  f"sides of the split. Of its {first['slake']['data']['n_images']['test']} test images, "
                  f"{n['correlation_above_0.95']} / {n[f'correlation_above_{NEAR_COPY}']} / "
                  f"{n['correlation_above_0.99']} have a training image with thumbnail correlation above "
                  f"0.95 / {NEAR_COPY} / 0.99 (section 9 looks at what that does to the scores)."]
    if first["vqa_rad"]:
        notes += ["", "VQA-RAD: the split distributed with the dataset shares almost every test image with training, "
                  f"so the main rows use this project's own split by image ({prepared['vqa_rad']['split']}). It is "
                  "one random split with a small test set; the distributed split is kept as a comparison."]
    if first["path_vqa"]:
        x = first["path_vqa"]["data"]
        notes += ["", "PathVQA is used as distributed. It repeats rows: "
                  f"{x['repeated_rows']['train']} / {x['repeated_rows']['validate']} / {x['repeated_rows']['test']} "
                  "rows (train / val / test) are exact repeats of another row, and "
                  f"{x['image_question_with_several_answers']['train']} / "
                  f"{x['image_question_with_several_answers']['validate']} / "
                  f"{x['image_question_with_several_answers']['test']} image-question combinations have more than "
                  "one reference answer. Only "
                  f"{prepared['path_vqa']['validation_questions_removed_because_image_is_in_train']} validation rows "
                  "were removed, because their image is also in training."]
    if first.get("vqa_med"):
        p = prepared["vqa_med"]
        notes += ["", "VQA-Med 2019 (added on 2026-12-08) is used as distributed. Its questions come from templates "
                  "and have four categories (modality, plane, organ system, abnormality), "
                  f"{p['questions_by_category']['test']['Modality']} test questions each. The test file accepts "
                  f"several answers for {p['test_questions_with_several_accepted_answers']} test questions "
                  "(alternatives, or a part that may be left out). The benchmark scores one answer per question, so "
                  "one accepted answer is the label: the first that also occurs as a training answer, otherwise "
                  "the first. This is slightly stricter than the scoring of the challenge."]
    L += notes

    L += ["", "## 2. Encoders", "",
          "| Encoder | Trained on | Architecture and image preparation | Embedding size | Text limit (tokens) | "
          "Zero-shot CT / MRI / X-ray on SLAKE | Questions at the text limit ("
          + " / ".join(DATASETS[d]["label"] for d in MAIN_DATASETS) + ") |",
          "|---|---|---|---|---|---|---|"]
    for e, enc in ENCODERS.items():
        ex = [extraction.get(f"{d}__{e}") for d in MAIN_DATASETS]
        if ex[0] is None:
            continue
        L.append(f"| {enc['label']} | {enc['training_data']} | {enc['architecture']} | {ex[0]['embedding_dim']} | "
                 f"{enc['context_length']} | {100 * ex[0]['zero_shot_modality_accuracy']:.1f} | "
                 f"{' / '.join(str(x['questions_at_text_limit']) + ' of ' + str(x['n_questions']) for x in ex if x)} |")
    L += ["", "The four encoders differ in more than what they were trained on (patch size, text tower, embedding "
          "size, image preparation), so a difference between two of them is not the effect of biomedical training "
          "alone."]

    for d in DATASETS:
        if first[d] is None:
            continue
        base = first[d]["arms"]
        L += ["", f"## 3{'abcde'[list(DATASETS).index(d)]}. Accuracy on {DATASETS[d]['label']}", "",
              f"Without training: majority answer {100 * base['majority_answer']['test_acc']['mean']:.1f}, "
              f"per-question lookup {100 * base['question_prior_lookup']['test_acc']['mean']:.1f} "
              f"{ci(base['question_prior_lookup']['test_acc_ci95'])}. Nearest neighbour = copy the answer of the "
              "most similar training example (image similarity + question similarity), also without training.", "",
              "| Encoder | Image-only | Question-only | Multimodal | 95% CI multimodal | Gain from the image "
              "(multimodal - question-only) | Yes/no answers: question-only -> multimodal | Other answers: "
              "question-only -> multimodal | Nearest neighbour | Multimodal - nearest neighbour |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        moved = []
        for e, enc in ENCODERS.items():
            c = cell(d, e)
            if c is None:
                continue
            a, diff = c["arms"], c["differences"]
            L.append(f"| {enc['label']} | {pct(a['image_only']['test_acc'])} | {pct(a['question_only']['test_acc'])} | "
                     f"{pct(a['multimodal']['test_acc'])} | {ci(a['multimodal']['test_acc_ci95'])} | "
                     f"{diff_ci(diff['multimodal - question_only'])} | "
                     f"{arrow(c, 'answer: yes/no', with_n=False)} | {arrow(c, 'answer: other', with_n=False)} | "
                     f"{100 * a['nearest_neighbour']['test_acc']['mean']:.1f} | "
                     f"{diff_ci(diff['multimodal - nearest_neighbour'])} |")
            longer = long_cells.get(f"{d}__{e}")
            if longer:
                g = longer["differences"]["multimodal - question_only"]
                if abs(g["accuracy_diff"] - diff["multimodal - question_only"]["accuracy_diff"]) > 0.015:
                    moved.append(f"{enc['label']} {diff_ci(g)}")
        if moved:
            L += ["", "With four times longer training (section 10) the gain from the image changes by more than "
                  "1.5 points for: " + "; ".join(moved) + ". The standard schedule stopped the question-only heads "
                  "of these cells too early, so every column of their rows in this table is affected, not only "
                  "the gain. An interval that ends at 0.0 does not show that the image lowers accuracy."]
        if d not in MAIN_DATASETS:
            L += ["", "This split is a comparison for this accuracy table only. It is left out of the pair test "
                  "and of the grouping by training answers below."]

    L += ["", "## 4. Differences between encoders (multimodal accuracy)", "",
          "Percentage points with a 95% interval; the same resampled test images are used for both encoders.", "",
          "| Comparison | " + " | ".join(DATASETS[d]["label"] for d in MAIN_DATASETS) + " |",
          "|---|" + "---|" * len(MAIN_DATASETS)]
    for a, b in itertools.combinations(ENCODERS, 2):
        cols = [diff_ci(between[f"{d}: {a} - {b}"]) if f"{d}: {a} - {b}" in between else "n/a" for d in MAIN_DATASETS]
        L.append(f"| {ENCODERS[a]['label']} - {ENCODERS[b]['label']} | " + " | ".join(cols) + " |")

    L += ["", "## 5. Pair test", "",
          "Same question, two different test images, two different correct answers. A pair counts only if both "
          "answers are right. Question-only models score 0 by construction. VQA-RAD has too few such pairs "
          "(its questions are rarely repeated word for word), so its rows are shown only for completeness.", "",
          "What the pairs are made of. Reference-answer rule = the score of always giving the most frequent "
          "reference answer of the image-question combination. No model can do better on accuracy. On the pair "
          "test the rule is close to the best possible score; where a dataset holds conflicting reference answers "
          "the exact maximum can be slightly higher.", "",
          "| Dataset | Items with a partner | Pairs | Distinct questions | Images | Most frequent question "
          "(share of pairs / share of items) | Reference-answer rule: pair accuracy | Reference-answer rule: "
          "accuracy on these items |",
          "|---|---|---|---|---|---|---|---|"]
    for d in MAIN_DATASETS:
        c = first[d]
        if c is None or "reference_answer_rule" not in c["data"]["pair_test"]:
            continue
        n = c["data"]["pair_test"]
        top = n["most_frequent_questions"][0]
        L.append(f"| {DATASETS[d]['label']} | {n['items_with_partner']} | {n['pairs']} | {n['distinct_questions']} | "
                 f"{n['images']} | \"{top['question']}\" ({100 * top['share_of_pairs']:.1f} / "
                 f"{100 * top['share_of_items']:.1f}) | {100 * n['reference_answer_rule']['pair_accuracy']:.1f} | "
                 f"{100 * n['reference_answer_rule']['accuracy_on_these_items']:.1f} |")
    L += ["", "Scores of the multimodal head. If independent = the square of the accuracy on these items: the pair "
          "accuracy to expect if being right on one image said nothing about being right on the other.", "",
          "| Dataset | Encoder | Accuracy on these items | Pair accuracy | 95% CI | If independent | "
          "Same answer for both images | Pair accuracy (image-only) | Pair accuracy (question-only) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for d in MAIN_DATASETS:
        for e, enc in ENCODERS.items():
            c = cell(d, e)
            if c is None or c["arms"]["multimodal"]["pair_test"] is None:
                continue
            p = {arm: c["arms"][arm]["pair_test"] for arm in ("multimodal", "image_only", "question_only")}
            L.append(f"| {DATASETS[d]['label']} | {enc['label']} | "
                     f"{pct(p['multimodal']['accuracy_on_these_items'])} | {pct(p['multimodal']['pair_accuracy'])} | "
                     f"{ci(p['multimodal']['pair_accuracy_ci95'])} | "
                     f"{100 * p['multimodal']['accuracy_on_these_items']['mean'] ** 2:.1f} | "
                     f"{pct(p['multimodal']['same_answer_for_both_images'])} | "
                     f"{pct(p['image_only']['pair_accuracy'])} | {pct(p['question_only']['pair_accuracy'])} |")

    L += ["", "## 6. Contrastive loss on SLAKE, for every encoder (weight 0.1)", "",
          "| Encoder | Multimodal | Multimodal + contrastive | Difference (95% CI) | Pair accuracy: multimodal | "
          "Pair accuracy: + contrastive | Difference in pair accuracy (95% CI) |", "|---|---|---|---|---|---|---|"]
    for e, enc in ENCODERS.items():
        c = cell("slake", e)
        if c is None or "contrastive" not in c["arms"]:
            continue
        a, diff = c["arms"], c["differences"]["contrastive - multimodal"]
        L.append(f"| {enc['label']} | {pct(a['multimodal']['test_acc'])} | {pct(a['contrastive']['test_acc'])} | "
                 f"{diff_ci(diff)} | {pct(a['multimodal']['pair_test']['pair_accuracy'])} | "
                 f"{pct(a['contrastive']['pair_test']['pair_accuracy'])} | {diff_ci(diff, 'pair_accuracy_diff')} |")

    L += ["", "## 7. Where does the image help?", "",
          "Test questions are grouped by how the same question was answered in training. Only training data "
          "decides the group. Values: question-only -> multimodal (number of test questions). Groups with few "
          "questions (VQA-RAD) are too small to read much into.", "",
          "| Dataset | Encoder | Training answer always the same | Top training answer 50 to 99% | "
          "Top training answer below 50% | Question never seen in training |", "|---|---|---|---|---|---|"]
    keys = ["training answers: always the same", "training answers: top answer 50 to 99%",
            "training answers: top answer below 50%", "prior: question not in training set"]
    for d in MAIN_DATASETS:
        for e, enc in ENCODERS.items():
            c = cell(d, e)
            if c is not None:
                L.append(f"| {DATASETS[d]['label']} | {enc['label']} | " + " | ".join(arrow(c, k) for k in keys) + " |")
    L += ["", "The same questions grouped by whether the per-question lookup is right on the test item. This "
          "grouping looks at the test answer, and the question-only head behaves much like the lookup, so most of "
          "the contrast in the question-only numbers is built in. It is listed for reference only.", "",
          "| Dataset | Encoder | Lookup is right | Lookup is wrong |", "|---|---|---|---|"]
    keys = ["prior: training answer for this question is correct", "prior: training answer for this question is wrong"]
    for d in MAIN_DATASETS:
        for e, enc in ENCODERS.items():
            c = cell(d, e)
            if c is not None:
                L.append(f"| {DATASETS[d]['label']} | {enc['label']} | " + " | ".join(arrow(c, k) for k in keys) + " |")

    done = [e for e in ENCODERS if cell("slake", e)]
    if done:
        types = [k for k in cell("slake", done[0])["arms"]["multimodal"]["by_group"]
                 if k.startswith(("content: ", "slake label: "))]
        L += ["", "## 8. SLAKE question types, for every encoder", "",
              "Values: question-only -> multimodal. CLOSED / OPEN is SLAKE's own label (CLOSED also holds some "
              "either-or questions whose answer is not yes or no).", "",
              "| Question type | n | " + " | ".join(ENCODERS[e]["label"] for e in done) + " |",
              "|---|---|" + "---|" * len(done)]
        for k in types:
            cols = [arrow(cell("slake", e), k, digits=0, with_n=False) for e in done]
            n = cell("slake", done[0])["arms"]["multimodal"]["by_group"][k]["n"]
            L.append(f"| {k.replace('content: ', '').replace('slake label: ', 'SLAKE label ')} | {n} | "
                     + " | ".join(cols) + " |")

    L += ["", "## 9. Test images with a near copy in training", "",
          "Does the multimodal head, or the nearest-neighbour baseline, do better on test images that have a near "
          "copy in training? Values: multimodal / nearest neighbour (number of test questions). Shown where both "
          "groups hold at least 50 questions.", "",
          "| Dataset | Encoder | Image has a near copy in training | Image has no near copy |", "|---|---|---|---|"]
    keys = ["image: near copy of a training image", "image: no near copy of a training image"]
    for d in MAIN_DATASETS:
        for e, enc in ENCODERS.items():
            c = cell(d, e)
            if c is None:
                continue
            groups = c["arms"]["multimodal"]["by_group"]
            if all(k in groups and groups[k]["n"] >= 50 for k in keys):
                L.append(f"| {DATASETS[d]['label']} | {enc['label']} | " + " | ".join(
                    arrow(c, k, arms=("multimodal", "nearest_neighbour")).replace(" -> ", " / ") for k in keys) + " |")

    if long_cells:
        std = next(iter(cells.values()))["settings"]["train"]
        lng = next(iter(long_cells.values()))["settings"]["train"]
        L += ["", "## 10. Sensitivity: four times longer training", "",
              f"The standard schedule (the one of step 2) stops after {std['max_epochs']} epochs, or after "
              f"{std['patience']} epochs without a better validation accuracy. Here every head is trained again with "
              f"the same network sizes, up to {lng['max_epochs']} epochs and with a patience of {lng['patience']}. "
              "Values: standard -> longer. Runs at the limit = runs (of 10) of the longer multimodal head whose "
              f"best epoch is among the last {lng['patience']} allowed.", "",
              "| Dataset | Encoder | Question-only | Multimodal | Gain from the image, standard | "
              "Gain from the image, longer | Mean best epoch of the multimodal head | Runs at the limit |",
              "|---|---|---|---|---|---|---|---|"]
        for d in DATASETS:
            for e, enc in ENCODERS.items():
                c, g = cell(d, e), long_cells.get(f"{d}__{e}")
                if c is None or g is None:
                    continue
                two = lambda arm: (f"{100 * c['arms'][arm]['test_acc']['mean']:.1f} -> "
                                   f"{100 * g['arms'][arm]['test_acc']['mean']:.1f}")
                epochs = g["training"]["best_epochs"]["multimodal"]
                L.append(f"| {DATASETS[d]['label']} | {enc['label']} | {two('question_only')} | {two('multimodal')} | "
                         f"{diff_ci(c['differences']['multimodal - question_only'])} | "
                         f"{diff_ci(g['differences']['multimodal - question_only'])} | "
                         f"{c['training']['best_epoch']['multimodal']['mean']:.0f} -> {np.mean(epochs):.0f} | "
                         f"{sum(x > lng['max_epochs'] - lng['patience'] for x in epochs)} |")
        rows = [(enc["label"], cell("slake", e), long_cells.get(f"slake__{e}")) for e, enc in ENCODERS.items()]
        rows = [r for r in rows if r[1] and r[2] and "contrastive - multimodal" in r[2]["differences"]]
        if rows:
            L += ["", "Contrastive head minus multimodal head on SLAKE, standard -> longer: " + "; ".join(
                f"{label} {diff_ci(c['differences']['contrastive - multimodal'])} -> "
                f"{diff_ci(g['differences']['contrastive - multimodal'])}" for label, c, g in rows) + "."]

    check = cell("slake", "biomedclip")
    if check and "agreement_with_step_2_predictions" in check:
        L += ["", "## 11. Consistency with the first part of the project", "",
              "The BiomedCLIP x SLAKE cell repeats step 2. Share of its test predictions (all seeds) that are "
              "identical to the stored predictions of step 2: " +
              ", ".join(f"{arm} {100 * v:.2f}%" for arm, v in check["agreement_with_step_2_predictions"].items()) +
              f". Largest difference between the re-extracted and the stored BiomedCLIP embeddings: "
              f"{extraction['slake__biomedclip'].get('max_abs_difference_to_step_1', float('nan')):.1e}."]

    L += ["", "## 12. Limits", "",
          "- The probe is a small answer head on frozen, pooled embeddings. It shows what these embeddings make "
          "easy to read out, not what a fine-tuned or generative Med-VQA model would do.",
          "- Scoring is exact match over the answers seen in training. A correct answer in other words counts as "
          "wrong, and so does every answer that never occurs in training.",
          "- VQA-RAD is small (63 test images in one random split). No effect of the image is detectable there, "
          "which is not the same as showing that there is none.",
          "- SLAKE is split by image, so near copies of test images are in training (sections 1 and 9), and the "
          "nearest-neighbour baseline without any training comes close to the trained head there.",
          "- PathVQA repeats rows and holds conflicting reference answers (section 1); they are kept as distributed.",
          "- The encoders differ in architecture as well as in training data (section 2).",
          "- Whether any of the encoders saw images of these benchmarks during its own training is not known.",
          "- Network sizes are chosen by the highest mean validation accuracy; of equal values the first in grid "
          "order is taken. The standard schedule stops some heads early (section 10)."]
    (BENCH_DIR / "benchmark_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", BENCH_DIR / "benchmark_summary.md", f"({len(cells)} cells, {len(long_cells)} with longer training)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", help="one of " + ", ".join(DATASETS) + ", or all")
    parser.add_argument("--encoder", default="all", help="one of " + ", ".join(ENCODERS) + ", or all")
    parser.add_argument("--seeds", type=int, default=10, help="number of training seeds for the final runs")
    parser.add_argument("--force", action="store_true", help="run a cell again even if its result exists")
    parser.add_argument("--summarize", action="store_true", help="only write the tables over all finished cells")
    parser.add_argument("--rescore", action="store_true",
                        help="compute the numbers of the finished cells again from their stored predictions")
    parser.add_argument("--long", action="store_true",
                        help="train the heads of the finished cells again with the longer schedule (same network sizes)")
    args = parser.parse_args()
    if args.summarize:
        summarize()
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True, warn_only=True)
    cell_dir = LONG_DIR if args.long else CELL_DIR
    if args.long:
        exp.TRAIN.update(LONG_SCHEDULE)
    for dataset in (DATASETS if args.dataset == "all" else [args.dataset]):
        for encoder in (ENCODERS if args.encoder == "all" else [args.encoder]):
            done = (cell_dir / f"{dataset}__{encoder}.json").exists()
            if args.rescore:
                if done:
                    score_cell(dataset, encoder, device, cell_dir=cell_dir)
                continue
            if done and not args.force:
                continue
            networks = None
            if args.long:       # same network sizes as the finished standard cell
                standard = CELL_DIR / f"{dataset}__{encoder}.json"
                if not standard.exists():
                    continue
                networks = json.loads(standard.read_text(encoding="utf-8"))["training"]["networks"]
            training = train_cell(dataset, encoder, device, args.seeds, networks, cell_dir)
            score_cell(dataset, encoder, device, training, cell_dir)


if __name__ == "__main__":
    main()
