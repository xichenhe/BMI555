"""
Step 2. Train small answer classifiers on the frozen BiomedCLIP embeddings and run the four
experiments of the proposal on the official SLAKE test split.

  1. Baseline             question-only vs. multimodal (plus simple reference baselines)
  2. Image shuffling      replace each test image by other test images of the same modality
  3. Contrastive variant  multimodal + a contrastive loss over same-question pairs
  4. Question types       accuracy per content type, OPEN/CLOSED and knowledge-based vs. not

The validation split is used only to stop training and to choose hyperparameters.
The test split is used only for the final numbers.

Run from the FinalProject folder (step 1 must have been run first):
    .venv\\Scripts\\python.exe code\\02_run_experiments.py --tune    # choose hyperparameters on validation
    .venv\\Scripts\\python.exe code\\02_run_experiments.py           # 10 seeds + test-set evaluation
"""
import argparse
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from slake_common import FEATURE_DIR, RESULT_DIR, SPLITS, load_english_rows

# ---------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------
TRAIN = {"lr": 1e-3, "weight_decay": 1e-2, "batch_size": 128, "max_epochs": 100, "patience": 15}
DEFAULT_NET = {"hidden": 512, "depth": 1, "dropout": 0.5}      # used if --tune was never run
GRID = {"hidden": [512, 1024], "depth": [1, 2], "dropout": [0.2, 0.5]}
LAMBDAS = [0.1, 0.3, 1.0]        # weight of the contrastive loss
TAU = 0.1                        # contrastive temperature
N_NEG = 8                        # negatives drawn per anchor
TUNE_SEEDS = [100, 101, 102]     # kept separate from the final seeds 0..9
N_BOOT = 10000                   # bootstrap resamples (test images are resampled)

# which embeddings each learned model sees
INPUTS = {"image_only": "image", "question_only": "question", "multimodal": "both"}


# ---------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------
def load_data(device):
    """Load the saved embeddings and turn every QA row into (image row, question row, answer id)."""
    feats = np.load(FEATURE_DIR / "slake_biomedclip_features.npz")
    image_row = {name: i for i, name in enumerate(feats["image_names"].tolist())}
    question_row = {q: i for i, q in enumerate(feats["questions"].tolist())}
    # unit-length embeddings, as CLIP models are normally used
    IMG = F.normalize(torch.tensor(feats["image_emb"]), dim=1).to(device)
    QST = F.normalize(torch.tensor(feats["question_emb"]), dim=1).to(device)

    rows = {split: load_english_rows(split) for split in SPLITS}
    vocab = sorted({r["answer"] for r in rows["train"]})      # answer vocabulary = training answers
    answer_id = {a: i for i, a in enumerate(vocab)}
    unseen = {}   # answers that never occur in training get ids after the vocabulary,
                  # so the classifier can never output them and they always count as wrong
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


def make_inputs(kind, img_vecs, q_vecs):
    """Build the classifier input from image and/or question embeddings."""
    if kind == "image":
        return img_vecs
    if kind == "question":
        return q_vecs
    return torch.cat([img_vecs, q_vecs], dim=1)


def build_same_question_pairs(train, device):
    """For every training sample list its partners that ask the SAME question.

    positives: same question, same answer, different image
    negatives: same question, different answer
    The question embedding is identical inside such a group, so only the image part of the input
    can tell positives and negatives apart. This is the pair type named in the proposal.
    """
    q = train["q"].tolist(); y = train["y"].tolist(); img = train["img"].tolist()
    by_question = defaultdict(list)
    for i, qi in enumerate(q):
        by_question[qi].append(i)
    pos = [[j for j in by_question[q[i]] if y[j] == y[i] and img[j] != img[i]] for i in range(len(q))]
    neg = [[j for j in by_question[q[i]] if y[j] != y[i]] for i in range(len(q))]

    def pad(lists):
        table = torch.zeros(len(lists), max(1, max(len(l) for l in lists)), dtype=torch.long)
        for i, l in enumerate(lists):
            table[i, :len(l)] = torch.tensor(l, dtype=torch.long)
        return table.to(device), torch.tensor([len(l) for l in lists], device=device)

    pos_table, pos_n = pad(pos)
    neg_table, neg_n = pad(neg)
    return {"pos": pos_table, "pos_n": pos_n, "neg": neg_table, "neg_n": neg_n,
            "usable": (pos_n > 0) & (neg_n > 0)}


def sample_partners(table, count, anchors, k):
    """Draw k random partners for each anchor from its padded partner list."""
    r = torch.rand(len(anchors), k, device=anchors.device)
    col = (r * count[anchors].unsqueeze(1)).long()
    return table[anchors].gather(1, col)


# ---------------------------------------------------------------------------------------------
# Model and training
# ---------------------------------------------------------------------------------------------
class AnswerHead(nn.Module):
    """MLP that maps frozen embeddings to a score for every answer in the vocabulary."""

    def __init__(self, in_dim, n_answers, hidden, depth, dropout):
        super().__init__()
        layers, d = [], in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        self.body = nn.Sequential(*layers)
        self.classifier = nn.Linear(hidden, n_answers)
        self.projector = nn.Linear(hidden, 128)   # only used by the contrastive loss

    def forward(self, x):
        h = self.body(x)
        return self.classifier(h), h


@torch.no_grad()
def predict(model, x):
    model.eval()
    return torch.cat([model(x[i:i + 8192])[0].argmax(1) for i in range(0, len(x), 8192)])


def train_model(kind, net, seed, IMG, QST, data, n_answers, lam=0.0, pairs=None):
    """Train one answer head. Returns the model at its best validation epoch.

    kind : "image", "question" or "both"
    lam  : weight of the same-question contrastive loss (0 = plain cross-entropy)
    """
    device = IMG.device
    torch.manual_seed(seed)
    order_rng = torch.Generator().manual_seed(seed)       # same batch order for every arm
    tr, va = data["train"], data["validate"]
    x_tr = make_inputs(kind, IMG[tr["img"]], QST[tr["q"]])
    x_va = make_inputs(kind, IMG[va["img"]], QST[va["q"]])
    model = AnswerHead(x_tr.shape[1], n_answers, **net).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN["lr"], weight_decay=TRAIN["weight_decay"])

    best_acc, best_state, best_epoch, waited = -1.0, None, 0, 0
    for epoch in range(1, TRAIN["max_epochs"] + 1):
        model.train()
        order = torch.randperm(len(x_tr), generator=order_rng).to(device)
        for start in range(0, len(order), TRAIN["batch_size"]):
            idx = order[start:start + TRAIN["batch_size"]]
            logits, h = model(x_tr[idx])
            loss = F.cross_entropy(logits, tr["y"][idx])
            if lam > 0:
                use = pairs["usable"][idx]          # anchors that have a positive and a negative
                if use.any():
                    a = idx[use]
                    p = sample_partners(pairs["pos"], pairs["pos_n"], a, 1).squeeze(1)
                    n = sample_partners(pairs["neg"], pairs["neg_n"], a, N_NEG)
                    z_a = F.normalize(model.projector(h[use]), dim=1)
                    z_p = F.normalize(model.projector(model.body(x_tr[p])), dim=1)
                    z_n = F.normalize(model.projector(model.body(x_tr[n.reshape(-1)])), dim=1)
                    z_n = z_n.view(len(a), N_NEG, -1)
                    # InfoNCE: the positive (column 0) must score higher than the negatives
                    sim = torch.cat([(z_a * z_p).sum(1, keepdim=True),
                                     torch.einsum("ad,akd->ak", z_a, z_n)], dim=1) / TAU
                    target = torch.zeros(len(a), dtype=torch.long, device=device)
                    loss = loss + lam * F.cross_entropy(sim, target)
            opt.zero_grad()
            loss.backward()
            opt.step()

        val_acc = (predict(model, x_va) == va["y"]).float().mean().item()
        if val_acc > best_acc:
            best_acc, best_epoch, waited = val_acc, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= TRAIN["patience"]:
                break
    model.load_state_dict(best_state)
    return model, best_acc, best_epoch


# ---------------------------------------------------------------------------------------------
# Image-replacement test (the "image shuffling" experiment)
# ---------------------------------------------------------------------------------------------
def build_replacements(test):
    """Pair every test question with EVERY other test image of the same modality.

    Averaging over all these pairs gives the expected result of a random same-modality shuffle,
    without the noise of drawing one particular shuffle.
    For each pair we also look up what the replacement image's own answer to the same question is
    (if SLAKE asks that question about it): 0 = same answer, 1 = different answer, 2 = not asked.
    """
    rows = test["rows"]
    img = test["img"].tolist(); q = test["q"].tolist(); y = test["y"].tolist()
    info = {}        # image row -> (modality, location)
    answer_of = {}   # (image row, question row) -> answer id
    for i, r in enumerate(rows):
        info[img[i]] = (r["modality"], r["location"])
        answer_of.setdefault((img[i], q[i]), y[i])
    item, new_img, same_region, kind, new_y = [], [], [], [], []
    for i in range(len(rows)):
        for j, (modality, location) in info.items():
            if j == img[i] or modality != info[img[i]][0]:
                continue
            other = answer_of.get((j, q[i]))
            item.append(i); new_img.append(j)
            same_region.append(location == info[img[i]][1])
            kind.append(2 if other is None else int(other != y[i]))
            new_y.append(-1 if other is None else other)
    return {"item": np.array(item), "img": np.array(new_img), "same_region": np.array(same_region),
            "kind": np.array(kind), "new_y": np.array(new_y)}


def per_item_mean(values, item, mask, n_items):
    """Average a per-pair quantity over the pairs of each test item (NaN if the item has none)."""
    total = np.bincount(item[mask], weights=values[mask].astype(float), minlength=n_items)
    count = np.bincount(item[mask], minlength=n_items)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan)


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------
def mean_sd(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0}


def bootstrap_ci(a, clusters, b=None, seed=0):
    """95% interval of mean(a), or of mean(a) - mean(b), resampling test images AND training seeds.

    a, b : arrays [seeds, items]. All questions of one image are resampled together. The seeds of
    the two arms are resampled independently. Items that are NaN (no replacement pair) are left out.
    """
    keep = ~np.isnan(a[0]) if b is None else ~np.isnan(a[0]) & ~np.isnan(b[0])
    _, inv = np.unique(clusters[keep], return_inverse=True)
    n_img = inv.max() + 1
    counts = np.bincount(inv, minlength=n_img)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(n_img, np.full(n_img, 1.0 / n_img), size=N_BOOT)          # how often each image is drawn

    def resampled_mean(x):
        sums = np.stack([np.bincount(inv, weights=row[keep], minlength=n_img) for row in x])   # [seeds, images]
        v = rng.multinomial(len(x), np.full(len(x), 1.0 / len(x)), size=N_BOOT) / len(x)       # seed weights
        return ((v @ sums) * w).sum(1) / (w @ counts)

    boot = resampled_mean(a) - (resampled_mean(b) if b is not None else 0.0)
    return [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]


def summarize(res, y, rep, clusters):
    """All numbers for one arm. res["test_pred"] is [seeds, items], res["pair_pred"] is [seeds, pairs]."""
    pred, pair_pred = res["test_pred"], res["pair_pred"]
    n_seeds, n_items = pred.shape
    correct = (pred == y[None]).astype(float)
    labels = np.unique(y)        # F1 is averaged over the answer classes that occur in the test set
    out = {
        "n_seeds": n_seeds,
        "val_acc": mean_sd(res["val_acc"]),
        "best_epoch": mean_sd(res["best_epoch"]),
        "test_acc": mean_sd(correct.mean(1)),
        "test_acc_ci95": bootstrap_ci(correct, clusters),
        "macro_f1": mean_sd([f1_score(y, p, labels=labels, average="macro", zero_division=0) for p in pred]),
        "weighted_f1": mean_sd([f1_score(y, p, labels=labels, average="weighted", zero_division=0) for p in pred]),
        "replacement": {}, "replacement_by_kind": {},
    }
    item = rep["item"]
    keeps = pair_pred == y[item][None]            # prediction for the replaced image still = original answer
    changed = pair_pred != pred[:, item]          # prediction differs from the one for the original image
    follows = pair_pred == rep["new_y"][None]     # prediction = the replacement image's own answer
    # the two body-region subsets are compared on the same test items (those that have both kinds of pair)
    has_same = np.bincount(item[rep["same_region"]], minlength=n_items) > 0
    has_other = np.bincount(item[~rep["same_region"]], minlength=n_items) > 0
    both = (has_same & has_other)[item]
    subsets = {"same_modality": np.ones(len(item), bool),
               "answer_known": rep["kind"] < 2,          # SLAKE asks this question of the new image too
               "same_region": rep["same_region"] & both,
               "other_region": ~rep["same_region"] & both}
    drops = {}
    for name, mask in subsets.items():
        acc_new = np.stack([per_item_mean(keeps[s], item, mask, n_items) for s in range(n_seeds)])
        flip = np.stack([per_item_mean(changed[s], item, mask, n_items) for s in range(n_seeds)])
        has = ~np.isnan(acc_new[0])
        drops[name] = correct - acc_new        # per seed and item: original - replaced (NaN = no pair)
        out["replacement"][name] = {
            "n_items": int(has.sum()), "n_pairs": int(mask.sum()),
            "acc_original": mean_sd(correct[:, has].mean(1)),
            "acc_replaced": mean_sd(acc_new[:, has].mean(1)),
            "sensitivity": mean_sd(drops[name][:, has].mean(1)),
            "sensitivity_ci95": bootstrap_ci(drops[name], clusters),
            "prediction_change_rate": mean_sd(flip[:, has].mean(1)),
        }
    for code, name in enumerate(["new_image_same_answer", "new_image_different_answer", "question_not_asked"]):
        mask = rep["kind"] == code
        keep_i = np.stack([per_item_mean(keeps[s], item, mask, n_items) for s in range(n_seeds)])
        follow_i = np.stack([per_item_mean(follows[s], item, mask, n_items) for s in range(n_seeds)])
        has = ~np.isnan(keep_i[0])
        out["replacement_by_kind"][name] = {
            "n_items": int(has.sum()), "n_pairs": int(mask.sum()),
            "gives_original_answer": mean_sd(keep_i[:, has].mean(1)),
            "gives_new_image_answer": mean_sd(follow_i[:, has].mean(1)) if code < 2 else None,
        }
    return out, correct, drops["same_modality"]


# ---------------------------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------------------------
def tune(IMG, QST, data, vocab, pairs):
    """Choose the network size per arm and the contrastive weight, using validation accuracy only."""
    lines, selected = ["arm,hidden,depth,dropout,lambda,mean_val_acc,sd_val_acc"], {}
    for arm, kind in INPUTS.items():
        best = None
        for hidden, depth, dropout in itertools.product(GRID["hidden"], GRID["depth"], GRID["dropout"]):
            net = {"hidden": hidden, "depth": depth, "dropout": dropout}
            accs = [train_model(kind, net, s, IMG, QST, data, len(vocab))[1] for s in TUNE_SEEDS]
            lines.append(f"{arm},{hidden},{depth},{dropout},0,{np.mean(accs):.4f},{np.std(accs, ddof=1):.4f}")
            if best is None or np.mean(accs) > best[0]:
                best = (float(np.mean(accs)), net)
        selected[arm] = best[1]
        print(f"{arm:14s} best validation accuracy {best[0]:.4f} with {best[1]}")
    net, best = selected["multimodal"], None
    for lam in LAMBDAS:   # the contrastive arm keeps the multimodal network and only adds the loss
        accs = [train_model("both", net, s, IMG, QST, data, len(vocab), lam, pairs)[1] for s in TUNE_SEEDS]
        lines.append(f"contrastive,{net['hidden']},{net['depth']},{net['dropout']},{lam},"
                     f"{np.mean(accs):.4f},{np.std(accs, ddof=1):.4f}")
        print(f"contrastive lambda={lam}: validation accuracy {np.mean(accs):.4f}")
        if best is None or np.mean(accs) > best[0]:
            best = (float(np.mean(accs)), lam)
    selected["contrastive_lambda"] = best[1]
    (RESULT_DIR / "tuning_validation.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RESULT_DIR / "selected_config.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")


def final(IMG, QST, data, vocab, pairs, n_seeds):
    cfg_path = RESULT_DIR / "selected_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else \
        {**{arm: DEFAULT_NET for arm in INPUTS}, "contrastive_lambda": LAMBDAS[0]}
    te, tr = data["test"], data["train"]
    y = te["y"].cpu().numpy()
    clusters = te["img"].cpu().numpy()                 # bootstrap unit = test image
    rep = build_replacements(te)
    rep_img = torch.tensor(rep["img"], device=IMG.device)
    rep_q = te["q"][torch.tensor(rep["item"], device=IMG.device)]

    # ---- learned arms ----
    arms = [(arm, kind, cfg[arm], 0.0) for arm, kind in INPUTS.items()]
    arms += [(f"contrastive_lambda_{lam}", "both", cfg["multimodal"], lam) for lam in LAMBDAS]
    results = {}
    for arm, kind, net, lam in arms:
        res = {"val_acc": [], "best_epoch": [], "test_pred": [], "pair_pred": []}
        for seed in range(n_seeds):
            model, val_acc, epoch = train_model(kind, net, seed, IMG, QST, data, len(vocab), lam, pairs)
            res["val_acc"].append(val_acc); res["best_epoch"].append(epoch)
            res["test_pred"].append(predict(model, make_inputs(kind, IMG[te["img"]], QST[te["q"]])).cpu().numpy())
            res["pair_pred"].append(predict(model, make_inputs(kind, IMG[rep_img], QST[rep_q])).cpu().numpy())
        results[arm] = {k: np.array(v) for k, v in res.items()}
        print(f"{arm:24s} val {np.mean(res['val_acc']):.4f}  "
              f"test {np.mean([(p == y).mean() for p in res['test_pred']]):.4f}")

    # ---- reference baselines that need no training ----
    train_rows, test_rows = tr["rows"], te["rows"]
    answer_id = {a: i for i, a in enumerate(vocab)}
    majority = Counter(r["answer"] for r in train_rows).most_common(1)[0][0]
    # per-question lookup: the most frequent training answer for exactly this question
    # (ties go to the answer that appears first in train.json)
    by_question = defaultdict(Counter)
    for r in train_rows:
        by_question[r["question"]][r["answer"]] += 1
    seen = np.array([r["question"] in by_question for r in test_rows])
    prior = np.array([answer_id[by_question[r["question"]].most_common(1)[0][0]] if r["question"] in by_question
                      else answer_id[majority] for r in test_rows])
    for arm, p in [("majority_answer", np.full(len(y), answer_id[majority])), ("question_prior_lookup", prior)]:
        results[arm] = {"val_acc": np.array([np.nan]), "best_epoch": np.array([0]),
                        "test_pred": p[None], "pair_pred": p[rep["item"]][None]}   # they ignore the image

    # ---- summaries ----
    summary, correct, drop = {}, {}, {}
    for arm, res in results.items():
        summary[arm], correct[arm], drop[arm] = summarize(res, y, rep, clusters)
    selected = f"contrastive_lambda_{cfg['contrastive_lambda']}"

    # differences between arms on the same test items; intervals resample images and seeds
    def difference(a, b):
        return {"accuracy_diff": float(correct[a].mean() - correct[b].mean()),
                "accuracy_diff_ci95": bootstrap_ci(correct[a], clusters, correct[b]),
                "sensitivity_diff": float(drop[a].mean() - drop[b].mean()),
                "sensitivity_diff_ci95": bootstrap_ci(drop[a], clusters, drop[b])}
    pairs_to_compare = [("multimodal", "question_only"), ("multimodal", "image_only"),
                        ("multimodal", "question_prior_lookup"), ("question_only", "question_prior_lookup")]
    pairs_to_compare += [(f"contrastive_lambda_{lam}", "multimodal") for lam in LAMBDAS]
    differences = {f"{a} - {b}": difference(a, b) for a, b in pairs_to_compare}

    # question-type groups (in SLAKE the content type "KG" is exactly the knowledge-based questions)
    groups = {}
    for value in sorted({r["content_type"] for r in test_rows}):
        name = "content: KG (knowledge-based)" if value == "KG" else f"content: {value}"
        groups[name] = np.array([r["content_type"] == value for r in test_rows])
    groups["content: all except KG"] = np.array([r["content_type"] != "KG" for r in test_rows])
    for value in ("CLOSED", "OPEN"):
        groups[f"answer type: {value}"] = np.array([r["answer_type"] == value for r in test_rows])
    groups["prior: training answer for this question is correct"] = seen & (prior == y)
    groups["prior: training answer for this question is wrong"] = seen & (prior != y)
    groups["prior: question not in training set"] = ~seen
    by_group = {}
    for name, mask in groups.items():
        by_group[name] = {"n": int(mask.sum())}
        for arm in results:
            by_group[name][arm] = {
                "acc": mean_sd(correct[arm][:, mask].mean(1)),
                "sensitivity_same_modality": float(drop[arm].mean(0)[mask].mean()),
            }

    # Ceiling of the replacement test: a model that always gives the right answer for the image it is
    # shown loses exactly the pairs whose answer changes. Computable only where that answer is known.
    known = rep["kind"] < 2
    perfect = per_item_mean(rep["kind"] == 1, rep["item"], known, len(y))
    n_usable = int(pairs["usable"].sum().item())
    metrics = {
        "data": {
            "n_train": len(train_rows), "n_validate": len(data["validate"]["rows"]), "n_test": len(test_rows),
            "n_test_images": int(len(np.unique(clusters))), "answer_vocabulary": len(vocab),
            "n_test_answer_classes": int(len(np.unique(y))),
            "perfect_model_sensitivity_answer_known": float(np.nanmean(perfect)),
            "test_answers_outside_vocabulary": int((y >= len(vocab)).sum()),
            "train_samples_usable_as_contrastive_anchor": n_usable,
            "replacement_pairs": int(len(rep["item"])),
            "replacement_pair_kinds": {"new_image_same_answer": int((rep["kind"] == 0).sum()),
                                       "new_image_different_answer": int((rep["kind"] == 1).sum()),
                                       "question_not_asked": int((rep["kind"] == 2).sum())},
        },
        "settings": {"train": TRAIN, "networks": {a: cfg[a] for a in INPUTS}, "lambdas": LAMBDAS, "tau": TAU,
                     "n_neg": N_NEG, "selected_contrastive": selected, "n_seeds": n_seeds, "n_boot": N_BOOT,
                     "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if IMG.is_cuda else "cpu"},
        "arms": summary, "differences": differences, "by_group": by_group,
    }
    (RESULT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # raw predictions, so every number above can be recomputed independently
    np.savez_compressed(
        RESULT_DIR / "predictions.npz",
        vocab=np.array(vocab), test_y=y, test_img=clusters, test_q=te["q"].cpu().numpy(),
        test_qid=np.array([r["qid"] for r in test_rows]),
        pair_item=rep["item"], pair_img=rep["img"], pair_same_region=rep["same_region"],
        pair_kind=rep["kind"], pair_new_y=rep["new_y"],
        **{f"test_pred__{arm}": res["test_pred"].astype(np.int16) for arm, res in results.items()},
        **{f"pair_pred__{arm}": res["pair_pred"].astype(np.int16) for arm, res in results.items()},
        **{f"val_acc__{arm}": res["val_acc"] for arm, res in results.items()})
    write_summary(metrics)


# ---------------------------------------------------------------------------------------------
# Plain-text tables
# ---------------------------------------------------------------------------------------------
def pct(stat):
    return f"{100 * stat['mean']:.1f} ± {100 * stat['sd']:.1f}"


def ci(pair):
    return f"[{100 * pair[0]:.1f}, {100 * pair[1]:.1f}]"


NAMES = {"majority_answer": "Majority answer", "question_prior_lookup": "Question-prior lookup",
         "image_only": "Image-only MLP", "question_only": "Question-only MLP", "multimodal": "Multimodal MLP"}


def label(arm):
    if arm.startswith("contrastive_lambda_"):
        return f"Multimodal + contrastive (λ={arm.rsplit('_', 1)[1]})"
    return NAMES[arm]


def write_summary(m):
    shown = m["settings"]["selected_contrastive"]     # the contrastive weight shown outside section 3
    main = ["majority_answer", "question_prior_lookup", "image_only", "question_only", "multimodal", shown]
    a, d = m["arms"], m["data"]
    L = ["# SLAKE (English) results, frozen BiomedCLIP + MLP", "",
         f"Test split: {d['n_test']} questions on {d['n_test_images']} images. {m['settings']['n_seeds']} training "
         "seeds; values are mean ± SD over seeds, in percent. 95% intervals resample test images and training seeds.",
         "",
         "Definitions. Sensitivity = accuracy with the original image minus accuracy after the image is replaced "
         f"(it is not recall). Macro-F1 is averaged over the {d['n_test_answer_classes']} answer classes that occur "
         "in the test set. Validation accuracy is the value at the best epoch on the split that is also used for "
         "early stopping, so it is optimistic.", "",
         "## 1. Baseline", "",
         "| Model | Val. acc. (best epoch) | Test acc. | 95% CI | Macro-F1 | Weighted-F1 |", "|---|---|---|---|---|---|"]
    for arm in main:
        val = "n/a" if np.isnan(a[arm]["val_acc"]["mean"]) else pct(a[arm]["val_acc"])
        L.append(f"| {label(arm)} | {val} | {pct(a[arm]['test_acc'])} | {ci(a[arm]['test_acc_ci95'])} | "
                 f"{pct(a[arm]['macro_f1'])} | {pct(a[arm]['weighted_f1'])} |")
    L += ["", "Differences in test accuracy (percentage points, same test items):", ""]
    for name, diff in m["differences"].items():
        first, second = name.split(" - ")
        L.append(f"- {label(first)} minus {label(second)}: {100 * diff['accuracy_diff']:+.1f} "
                 f"{ci(diff['accuracy_diff_ci95'])}")

    L += ["", "## 2. Image replacement (every other test image of the same modality)", "",
          "Each test question is paired with every other test image of its modality. The average over these pairs "
          "is the expected result of a random same-modality shuffle.", "",
          "| Model | Acc. original | Acc. replaced | Sensitivity | 95% CI | Predictions changed |",
          "|---|---|---|---|---|---|"]
    for arm in main[2:]:
        r = a[arm]["replacement"]["same_modality"]
        L.append(f"| {label(arm)} | {pct(r['acc_original'])} | {pct(r['acc_replaced'])} | {pct(r['sensitivity'])} | "
                 f"{ci(r['sensitivity_ci95'])} | {pct(r['prediction_change_rate'])} |")
    k, s, o = (a["multimodal"]["replacement"][name] for name in ("answer_known", "same_region", "other_region"))
    L += ["", "Sensitivity on subsets of the replacement pairs:", "",
          f"| Model | New image's own answer is known ({k['n_items']} items) | Same body region ({s['n_items']} "
          f"items) | Other body region (same {o['n_items']} items) |", "|---|---|---|---|"]
    for arm in main[2:]:
        r = a[arm]["replacement"]
        L.append(f"| {label(arm)} | {pct(r['answer_known']['sensitivity'])} | {pct(r['same_region']['sensitivity'])} | "
                 f"{pct(r['other_region']['sensitivity'])} |")
    L += ["", f"Ceiling: on the {k['n_items']} items where SLAKE asks the same question of the replacement image, a "
          "model that always answered correctly for the image it is shown would have a sensitivity of "
          f"{100 * d['perfect_model_sensitivity_answer_known']:.1f}, because many replacement images have the same "
          "answer."]
    L += ["", "What the model answers after replacement, split by the replacement image's own answer to the "
          "same question:", "",
          "| Model | Same answer: still gives it | Different answer: keeps original | Different answer: gives "
          "new image's answer | Question not asked of new image: keeps original |", "|---|---|---|---|---|"]
    for arm in main[2:]:
        kind = a[arm]["replacement_by_kind"]
        L.append(f"| {label(arm)} | {pct(kind['new_image_same_answer']['gives_original_answer'])} | "
                 f"{pct(kind['new_image_different_answer']['gives_original_answer'])} | "
                 f"{pct(kind['new_image_different_answer']['gives_new_image_answer'])} | "
                 f"{pct(kind['question_not_asked']['gives_original_answer'])} |")
    kinds = d["replacement_pair_kinds"]
    L += ["", f"Pairs: {d['replacement_pairs']} in total; same answer {kinds['new_image_same_answer']}, "
          f"different answer {kinds['new_image_different_answer']}, not asked {kinds['question_not_asked']}."]

    L += ["", "## 3. Contrastive variant vs. standard multimodal", "",
          "All three contrastive weights are shown. On validation they were within noise of each other and of the "
          f"standard model, so the weight used in the other sections (λ={shown.rsplit('_', 1)[1]}) is not a tuned "
          "choice.", "",
          "| Model | Val. acc. (best epoch) | Test acc. | Macro-F1 | Sensitivity | Acc. diff. vs multimodal (95% CI) | "
          "Sensitivity diff. (95% CI) |", "|---|---|---|---|---|---|---|"]
    for arm in ["multimodal"] + [f"contrastive_lambda_{lam}" for lam in m["settings"]["lambdas"]]:
        diff = m["differences"].get(f"{arm} - multimodal")
        dacc = "" if diff is None else f"{100 * diff['accuracy_diff']:+.1f} {ci(diff['accuracy_diff_ci95'])}"
        dsens = "" if diff is None else f"{100 * diff['sensitivity_diff']:+.1f} {ci(diff['sensitivity_diff_ci95'])}"
        L.append(f"| {label(arm)} | {pct(a[arm]['val_acc'])} | {pct(a[arm]['test_acc'])} | {pct(a[arm]['macro_f1'])} | "
                 f"{pct(a[arm]['replacement']['same_modality']['sensitivity'])} | {dacc} | {dsens} |")

    L += ["", "## 4. Question types (test accuracy; S = sensitivity to same-modality replacement)", "",
          f"| Group | n | Prior lookup | Question-only | Image-only | Multimodal | Contrastive (λ="
          f"{shown.rsplit('_', 1)[1]}) | S multimodal | S contrastive |", "|---|---|---|---|---|---|---|---|---|"]
    for name, g in m["by_group"].items():
        L.append(f"| {name} | {g['n']} | {100 * g['question_prior_lookup']['acc']['mean']:.1f} | "
                 f"{pct(g['question_only']['acc'])} | {pct(g['image_only']['acc'])} | {pct(g['multimodal']['acc'])} | "
                 f"{pct(g[shown]['acc'])} | {100 * g['multimodal']['sensitivity_same_modality']:.1f} | "
                 f"{100 * g[shown]['sensitivity_same_modality']:.1f} |")
    (RESULT_DIR / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="choose hyperparameters on the validation split")
    parser.add_argument("--seeds", type=int, default=10, help="number of training seeds for the final runs")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True, warn_only=True)
    RESULT_DIR.mkdir(exist_ok=True)
    IMG, QST, data, vocab = load_data(device)
    pairs = build_same_question_pairs(data["train"], device)
    start = time.time()
    if args.tune:
        tune(IMG, QST, data, vocab, pairs)
    else:
        final(IMG, QST, data, vocab, pairs, args.seeds)
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
