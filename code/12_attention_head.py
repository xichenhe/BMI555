"""
Step 12. A third answer head: the question attends over the patch tokens of the image.

Steps 7 and 10 give the answer head one pooled vector per image. Here the head gets the encoder's 196
patch tokens (49 for PubMedCLIP) from step 11 and decides itself, for every question, which patches to
look at. Three heads can then be compared on the same frozen encoders:

    linear      one linear layer on [image vector, question vector]                     (step 10)
    MLP         hidden layer(s) on [image vector, question vector]                      (step 7, longer schedule)
    attention   the question vector attends over the patch tokens; the attended vector and the question
                vector then go through the same kind of MLP                             (this step)
    pooled + attention ("hybrid")  the same attention part, but the MLP on top also gets the pooled image
                vector that the linear head and the MLP get                             (this step, SLAKE)

The pooled + attention head separates two things that differ between the MLP and the attention head: the
attention itself, and the loss of the encoder's pooled image vector.

The attention part, for one question and one image with patch tokens t_1 .. t_n (768 numbers each):

    x_j   = W_e LayerNorm(t_j) + p_j          p_j = a learned vector per patch position (where the patch is)
    query = W_q question vector
    for each of 4 heads h:  weight_hj = softmax_j( (W_k x_j)_h . query_h / sqrt(64) )
                            pooled_h  = sum_j weight_hj (W_v x_j)_h
    answer scores = MLP([pooled_1 .. pooled_4, question vector])

The attention weights say how much each patch contributes to the answer, so they can be compared with
the SLAKE boxes (step 13).

Settings. The attention part has fixed sizes (256 numbers, 4 heads). The MLP on top has its size chosen
with the grid, tuning seeds and rule of step 7 (highest mean validation accuracy), but under the longer
schedule; the MLP heads of cells_long reuse the sizes chosen under the standard schedule. Training is the code of step 2 (AdamW, learning rate 0.001, weight decay 0.01, batches of 128,
the same seeds and batch order) with the longer schedule of step 7 (up to 400 epochs, patience 40), so the
head is compared with the MLP heads of results\\benchmark\\cells_long. Only the multimodal head is new:
without an image there is nothing to attend to, so the question-only head of cells_long is the reference.

Results:  results\\benchmark\\attention_head\\<dataset>__<encoder>.json / .npz   (one cell)
          results\\benchmark\\attention_head\\models\\slake__<encoder>.pt     (trained heads, used by step 13)
          results\\benchmark\\hybrid_head\\...                                (the same for pooled + attention)
          results\\benchmark\\attention_head_metrics.json, attention_head_summary.md  (--summarize)

Run from the FinalProject folder (after steps 7, 10 and 11):
    .venv\\Scripts\\python.exe code\\12_attention_head.py --encoder all --dataset all
    .venv\\Scripts\\python.exe code\\12_attention_head.py --variant hybrid --dataset slake
    .venv\\Scripts\\python.exe code\\12_attention_head.py --summarize
"""
import argparse
import importlib.util
import itertools
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # needed for deterministic GPU runs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import BENCH_DIR, DATASETS, ENCODERS, MAIN_DATASETS, load_rows

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def load_module(file_name, name):
    """Import a step whose file name starts with a digit."""
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file_name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load_module("07_run_benchmark.py", "step7")          # load_cell, pair test, folders, LONG_SCHEDULE
exp = bench.exp                                              # the training code of step 2
step10 = load_module("10_linear_head.py", "step10")          # combination_ci, LINEAR_DIR
step11 = load_module("11_extract_patch_tokens.py", "step11")  # token_file

ATT_DIR = BENCH_DIR / "attention_head"
HYB_DIR = BENCH_DIR / "hybrid_head"       # pooled image vector + attended patches
VARIANT_DIR = {"attention": ATT_DIR, "hybrid": HYB_DIR}
D_ATT = 256                 # size of the attention part
N_HEADS = 4                 # attention heads, 64 numbers each
PRED_BATCH = 512            # rows per batch when predicting


# ---------------------------------------------------------------------------------------------
# The head
# ---------------------------------------------------------------------------------------------
class AttentionHead(nn.Module):
    """Question-guided attention over patch tokens, followed by the MLP of step 2 (AnswerHead). With
    img_dim > 0 (the pooled + attention head) the MLP also gets the pooled image vector."""

    def __init__(self, token_dim, n_tokens, q_dim, n_answers, hidden, depth, dropout, img_dim=0):
        super().__init__()
        self.norm = nn.LayerNorm(token_dim)
        self.embed = nn.Linear(token_dim, D_ATT)
        self.position = nn.Parameter(torch.zeros(n_tokens, D_ATT))     # learned, one vector per patch position
        self.query = nn.Linear(q_dim, D_ATT)
        self.key = nn.Linear(D_ATT, D_ATT)
        self.value = nn.Linear(D_ATT, D_ATT)
        self.img_dim = img_dim
        self.answer = exp.AnswerHead(D_ATT + img_dim + q_dim, n_answers, hidden, depth, dropout)

    def attend(self, tokens, q):
        """tokens [B, n, token_dim] (any float type), q [B, q_dim]. Returns pooled [B, D_ATT], weights [B, heads, n]."""
        x = self.embed(self.norm(tokens.float())) + self.position
        b, n, d = x.shape
        e = d // N_HEADS
        k = self.key(x).view(b, n, N_HEADS, e)
        v = self.value(x).view(b, n, N_HEADS, e)
        query = self.query(q).view(b, N_HEADS, e)
        weights = torch.softmax(torch.einsum("bnhe,bhe->bhn", k, query) / math.sqrt(e), dim=2)
        pooled = torch.einsum("bhn,bnhe->bhe", weights, v).reshape(b, d)
        return pooled, weights

    def forward(self, tokens, q, img=None):
        assert (img is None) == (self.img_dim == 0)
        pooled, _ = self.attend(tokens, q)
        parts = [pooled, q] if img is None else [pooled, img, q]
        return self.answer(torch.cat(parts, 1))              # (answer scores, hidden layer) as AnswerHead


def load_tokens(dataset, encoder, device, n_images):
    """Patch tokens of step 11 as a float16 tensor on the device, rows in the order of the step 6 features."""
    tokens = np.load(step11.token_file(dataset, encoder))
    assert tokens.shape[0] == n_images, (dataset, encoder, tokens.shape)
    return torch.from_numpy(tokens).to(device)


@torch.no_grad()
def scores(model, TOK, QST, split, probabilities=False, IMG=None):
    """Answer ids (or answer probabilities) of one split, in batches. IMG only for the pooled + attention head."""
    model.eval()
    out = []
    for i in range(0, len(split["y"]), PRED_BATCH):
        img = split["img"][i:i + PRED_BATCH]
        logits = model(TOK[img], QST[split["q"][i:i + PRED_BATCH]], None if IMG is None else IMG[img])[0]
        out.append(F.softmax(logits, dim=1) if probabilities else logits.argmax(1))
    return torch.cat(out)


def train_attention(net, seed, TOK, QST, data, n_answers, IMG=None):
    """Train one attention head (with IMG: one pooled + attention head). Same loop as train_model() of
    step 2: returns the model at its best validation epoch, its validation accuracy and that epoch."""
    device = TOK.device
    torch.manual_seed(seed)
    order_rng = torch.Generator().manual_seed(seed)       # same batch order as the other heads
    tr, va = data["train"], data["validate"]
    model = AttentionHead(TOK.shape[2], TOK.shape[1], QST.shape[1], n_answers, **net,
                          img_dim=0 if IMG is None else IMG.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=exp.TRAIN["lr"], weight_decay=exp.TRAIN["weight_decay"])
    best_acc, best_state, best_epoch, waited = -1.0, None, 0, 0
    for epoch in range(1, exp.TRAIN["max_epochs"] + 1):
        model.train()
        order = torch.randperm(len(tr["y"]), generator=order_rng).to(device)
        for start in range(0, len(order), exp.TRAIN["batch_size"]):
            idx = order[start:start + exp.TRAIN["batch_size"]]
            img = tr["img"][idx]
            logits, _ = model(TOK[img], QST[tr["q"][idx]], None if IMG is None else IMG[img])
            loss = F.cross_entropy(logits, tr["y"][idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        val_acc = (scores(model, TOK, QST, va, IMG=IMG) == va["y"]).float().mean().item()
        if val_acc > best_acc:
            best_acc, best_epoch, waited = val_acc, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= exp.TRAIN["patience"]:
                break
    model.load_state_dict(best_state)
    return model, best_acc, best_epoch


# ---------------------------------------------------------------------------------------------
# Training of one cell
# ---------------------------------------------------------------------------------------------
def train_cell(dataset, encoder, device, n_seeds, variant="attention"):
    start = time.time()
    IMG, QST, data, vocab = bench.load_cell(dataset, encoder, device)
    TOK = load_tokens(dataset, encoder, device, IMG.shape[0])
    te = data["test"]
    pooled = IMG if variant == "hybrid" else None     # the pooled image vector, only for pooled + attention
    out_dir = VARIANT_DIR[variant]

    # the size of the MLP on top: same grid, seeds and rule as step 7 (a tie goes to the first in grid order)
    best, tuning = None, []
    for hidden, depth, dropout in itertools.product(exp.GRID["hidden"], exp.GRID["depth"], exp.GRID["dropout"]):
        net = {"hidden": hidden, "depth": depth, "dropout": dropout}
        accs = [train_attention(net, s, TOK, QST, data, len(vocab), pooled)[1] for s in exp.TUNE_SEEDS]
        tuning.append({**net, "mean_val_acc": float(np.mean(accs)), "sd_val_acc": float(np.std(accs, ddof=1))})
        if best is None or np.mean(accs) > best[0] + 1e-6:
            best = (float(np.mean(accs)), net)
    net = best[1]

    val_acc, best_epochs, test_pred, states = [], [], [], []
    for seed in range(n_seeds):
        model, acc, epoch = train_attention(net, seed, TOK, QST, data, len(vocab), pooled)
        val_acc.append(acc)
        best_epochs.append(int(epoch))
        test_pred.append(scores(model, TOK, QST, te, IMG=pooled).cpu().numpy())
        if dataset == "slake":                  # kept for the masking test of step 13
            states.append({k: v.detach().cpu() for k, v in model.state_dict().items()})
    img_dim = 0 if pooled is None else int(pooled.shape[1])
    info = {"variant": variant, "network": net, "image_vector": img_dim,
            "attention": {"size": D_ATT, "heads": N_HEADS, "tokens": int(TOK.shape[1]),
                          "token_dim": int(TOK.shape[2])},
            "train_settings": dict(exp.TRAIN), "n_seeds": n_seeds, "tuning": tuning,
            "val_acc": exp.mean_sd(val_acc), "best_epochs": best_epochs,
            "n_parameters": int(sum(p.numel() for p in model.parameters())),
            "seconds": round(time.time() - start)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{dataset}__{encoder}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    np.savez_compressed(                   # raw predictions, so every number can be recomputed independently
        out_dir / f"{dataset}__{encoder}.npz", vocab=np.array(vocab), test_y=te["y"].cpu().numpy(),
        test_img=te["img"].cpu().numpy(), test_q=te["q"].cpu().numpy(),
        test_qid=np.array([str(r["qid"]) for r in te["rows"]]),
        **{f"test_pred__{variant}": np.array(test_pred).astype(np.int16)})
    if states:
        (out_dir / "models").mkdir(exist_ok=True)
        torch.save({"network": net, "n_answers": len(vocab), "token_shape": list(TOK.shape[1:]),
                    "q_dim": int(QST.shape[1]), "img_dim": img_dim, "states": states},
                   out_dir / "models" / f"{dataset}__{encoder}.pt")
    acc = 100 * (np.array(test_pred) == te["y"].cpu().numpy()[None]).mean()
    print(f"{dataset:9s} {encoder:11s} {variant} head: multimodal {acc:.1f}  network {net}  "
          f"mean best epoch {np.mean(best_epochs):.0f}  {info['seconds']} s", flush=True)


def build_model(saved, state=None, device="cpu"):
    """An attention head (or pooled + attention head) as stored by train_cell (for step 13)."""
    n_tokens, token_dim = saved["token_shape"]
    model = AttentionHead(token_dim, n_tokens, saved["q_dim"], saved["n_answers"], **saved["network"],
                          img_dim=saved.get("img_dim", 0))
    if state is not None:
        model.load_state_dict(state)
    return model.to(device).eval()


# ---------------------------------------------------------------------------------------------
# Scoring (from the stored predictions only)
# ---------------------------------------------------------------------------------------------
HEADS = ("linear", "mlp", "attention")


def score_cell(dataset, encoder, device):
    name = f"{dataset}__{encoder}"
    files = {"attention": ATT_DIR, "mlp": bench.LONG_DIR, "linear": step10.LINEAR_DIR, "standard": bench.CELL_DIR}
    hybrid = (HYB_DIR / f"{name}.npz").exists()          # pooled + attention head (SLAKE only)
    if hybrid:
        files["hybrid"] = HYB_DIR
    heads = HEADS + (("hybrid",) if hybrid else ())
    loaded = {k: np.load(folder / f"{name}.npz") for k, folder in files.items()}
    y, clusters, qid, test_q = (loaded["attention"][k] for k in ("test_y", "test_img", "test_qid", "test_q"))
    for k, f in loaded.items():             # the same test rows in the same order in every file
        assert np.array_equal(f["test_y"], y) and np.array_equal(f["test_img"], clusters), (name, k)
        assert np.array_equal(f["test_qid"], qid), (name, k)
    pred = {"attention": loaded["attention"]["test_pred__attention"],
            "mlp": loaded["mlp"]["test_pred__multimodal"], "linear": loaded["linear"]["test_pred__multimodal"],
            "question_only": loaded["mlp"]["test_pred__question_only"],
            "nearest_neighbour": loaded["standard"]["test_pred__nearest_neighbour"]}
    if hybrid:
        pred["hybrid"] = loaded["hybrid"]["test_pred__hybrid"]
    correct = {k: (p.astype(np.int64) == y[None]).astype(float) for k, p in pred.items()}
    cells_long = json.loads((bench.LONG_DIR / f"{name}.json").read_text(encoding="utf-8"))
    assert abs(correct["mlp"].mean() - cells_long["arms"]["multimodal"]["test_acc"]["mean"]) < 1e-9, name

    rows = load_rows(dataset)["test"]
    assert [str(r["qid"]) for r in rows] == qid.tolist(), name
    yes_no = np.array([r["answer"] in ("yes", "no") for r in rows])
    by_question = defaultdict(Counter)                   # how the same question was answered in training
    for r in load_rows(dataset)["train"]:
        by_question[r["question"]][r["answer"]] += 1
    top = np.array([max(by_question[r["question"]].values()) / sum(by_question[r["question"]].values())
                    if r["question"] in by_question else -1.0 for r in rows])
    groups = {"all": np.ones(len(y), bool), "yes/no": yes_no, "other": ~yes_no,
              "training answers: always the same": top == 1.0,
              "training answers: top answer 50 to 99%": (top >= 0.5) & (top < 1.0),
              "training answers: top answer below 50%": (top >= 0.0) & (top < 0.5),
              "question not in training set": top < 0}

    def diff(a, b, mask):
        return {"diff": float(correct[a][:, mask].mean() - correct[b][:, mask].mean()),
                "ci95": step10.combination_ci([(1, correct[a][:, mask]), (-1, correct[b][:, mask])], clusters[mask])}

    out = {}
    for group, mask in groups.items():
        if not mask.any():
            continue
        out[group] = {"n": int(mask.sum()), "n_images": int(len(np.unique(clusters[mask]))),
                      "acc": {k: exp.mean_sd(c[:, mask].mean(1)) for k, c in correct.items()},
                      "attention_minus_mlp": diff("attention", "mlp", mask),
                      "attention_minus_linear": diff("attention", "linear", mask),
                      "attention_minus_nearest_neighbour": diff("attention", "nearest_neighbour", mask),
                      "gain_from_image": {h: diff(h, "question_only", mask) for h in heads}}
        if hybrid:
            out[group].update({"hybrid_minus_mlp": diff("hybrid", "mlp", mask),
                               "hybrid_minus_attention": diff("hybrid", "attention", mask),
                               "hybrid_minus_linear": diff("hybrid", "linear", mask)})
    # must agree with the interval function of step 2
    assert out["all"]["attention_minus_mlp"]["ci95"] == exp.bootstrap_ci(correct["attention"], clusters, correct["mlp"])

    # pair test: same question, two images, two different correct answers
    te = {"q": torch.tensor(test_q, device=device), "img": torch.tensor(clusters, device=device),
          "y": torch.tensor(y, device=device)}
    partner = bench.build_partners(te)
    pair = None
    if partner.sum() > 0:
        pair_heads = [h for h in ("mlp", "attention", "hybrid") if h in pred]
        pair = {h: bench.pair_test(pred[h].astype(np.int64), y, partner, clusters) for h in pair_heads}
        # the same draws of test images and seeds for every head (pair_bootstrap with the same seed)
        boot = {h: bench.pair_bootstrap(torch.tensor(correct[h], device=device, dtype=torch.float32), partner, clusters)
                for h in pair_heads}
        for a, b in (("attention", "mlp"), ("hybrid", "mlp"), ("hybrid", "attention")):
            if a in boot:
                pair[f"{a}_minus_{b}"] = {
                    "diff": pair[a]["pair_accuracy"]["mean"] - pair[b]["pair_accuracy"]["mean"],
                    "ci95": [float(np.percentile(boot[a] - boot[b], 2.5)),
                             float(np.percentile(boot[a] - boot[b], 97.5))]}
        pair["n_items"] = int((partner.sum(1) > 0).sum())
    del partner
    info = json.loads((ATT_DIR / f"{name}.json").read_text(encoding="utf-8"))
    limit = info["train_settings"]["max_epochs"] - info["train_settings"]["patience"]
    # parameters of the MLP head it is compared with (built the same way as in step 2, all parameters counted)
    feats = np.load(bench.feature_file(dataset, encoder))
    in_dim = feats["image_emb"].shape[1] + feats["question_emb"].shape[1]
    mlp_net = cells_long["settings"]["networks"]["multimodal"]
    n_mlp = sum(p.numel() for p in exp.AnswerHead(in_dim, len(loaded["attention"]["vocab"]), **mlp_net).parameters())
    result = {"dataset": dataset, "encoder": encoder, "groups": out, "pair_test": pair,
              "mlp_network": mlp_net, "mlp_parameters": int(n_mlp),
              "training": {**{k: v for k, v in info.items() if k != "tuning"}, "tuning": info["tuning"],
                           "runs_at_the_limit": int(sum(e > limit for e in info["best_epochs"]))}}
    if hybrid:
        h_info = json.loads((HYB_DIR / f"{name}.json").read_text(encoding="utf-8"))
        assert h_info["train_settings"] == info["train_settings"], name
        result["training_hybrid"] = {**h_info,
                                     "runs_at_the_limit": int(sum(e > limit for e in h_info["best_epochs"]))}
    return result


def summarize(device):
    num, ci = bench.num, bench.ci
    cells = {}
    for dataset in MAIN_DATASETS:
        for encoder in ENCODERS:
            name = f"{dataset}__{encoder}"
            needed = (ATT_DIR, bench.LONG_DIR, step10.LINEAR_DIR, bench.CELL_DIR)
            if all((folder / f"{name}.npz").exists() for folder in needed):
                cells[name] = score_cell(dataset, encoder, device)
    if not cells:
        print("no finished cell")
        return
    (BENCH_DIR / "attention_head_metrics.json").write_text(json.dumps({"cells": cells}, indent=2), encoding="utf-8")

    pm = lambda a: f"{100 * a['mean']:.1f} ± {100 * a['sd']:.1f}"
    dci = lambda d: f"{num(100 * d['diff'], sign=True)} {ci(d['ci95'])}"
    label = lambda c: f"| {DATASETS[c['dataset']]['label']} | {ENCODERS[c['encoder']]['label']} |"
    first = next(iter(cells.values()))
    sched = first["training"]["train_settings"]
    L = ["# A third answer head: attention over the patch tokens", "",
         "The linear head and the MLP see one pooled vector per image. The attention head sees the encoder's "
         "patch tokens (196 per image; 49 for PubMedCLIP) and the question decides which patches it looks at "
         "(4 attention heads of 64 numbers, a learned vector per patch position). The attended vector and the "
         "question vector then go through an MLP whose size is chosen with the grid and rule of the MLP head. Encoders "
         "stay frozen. Values are test accuracy in percent, mean ± SD over 10 seeds; 95% intervals resample "
         "test images and training seeds.", "",
         f"All three heads use the longer schedule (up to {sched['max_epochs']} epochs, patience "
         f"{sched['patience']}). MLP = the multimodal heads of step 7 with that schedule (cells_long); linear = "
         "step 10; question-only = the question-only MLP of cells_long, the reference for every gain from the "
         "image. The attention head and the MLP use the same learning rate (0.001) and the same grid for the "
         "size of their MLP (chosen under the longer schedule for the attention head, under the standard one for "
         "the MLP).", "",
         "## 1. Accuracy of the three heads", "",
         "| Dataset | Encoder | Question-only | Linear | MLP | Attention | Attention - MLP (95% CI) | "
         "Attention - linear (95% CI) | Gain from the image: MLP (95% CI) | Gain from the image: attention (95% CI) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells.values():
        g = c["groups"]["all"]
        L.append(f"{label(c)} {pm(g['acc']['question_only'])} | {pm(g['acc']['linear'])} | {pm(g['acc']['mlp'])} | "
                 f"{pm(g['acc']['attention'])} | {dci(g['attention_minus_mlp'])} | {dci(g['attention_minus_linear'])} | "
                 f"{dci(g['gain_from_image']['mlp'])} | {dci(g['gain_from_image']['attention'])} |")

    for group, title in (("yes/no", "## 2a. Questions whose answer is yes or no"),
                         ("other", "## 2b. Questions with any other answer")):
        L += ["", title, "",
              "| Dataset | Encoder | Questions / images | Question-only | Linear | MLP | Attention | "
              "Attention - MLP (95% CI) | Gain from the image: attention (95% CI) |", "|---|---|---|---|---|---|---|---|---|"]
        for c in cells.values():
            g = c["groups"][group]
            L.append(f"{label(c)} {g['n']} / {g['n_images']} | {pm(g['acc']['question_only'])} | "
                     f"{pm(g['acc']['linear'])} | {pm(g['acc']['mlp'])} | {pm(g['acc']['attention'])} | "
                     f"{dci(g['attention_minus_mlp'])} | {dci(g['gain_from_image']['attention'])} |")

    groups = ["training answers: always the same", "training answers: top answer 50 to 99%",
              "training answers: top answer below 50%", "question not in training set"]
    L += ["", "## 3. Where does the attention head differ from the MLP?", "",
          "Test questions grouped by how the same question was answered in training (training data only), as in "
          "section 7 of benchmark_summary.md. Values: MLP -> attention, and attention - MLP (95% CI); n = "
          "test questions.", "",
          "| Dataset | Encoder | " + " | ".join(g[0].upper() + g[1:] for g in groups) + " |",
          "|---|---|" + "---|" * len(groups)]
    for c in cells.values():
        parts = []
        for name in groups:
            g = c["groups"].get(name)
            parts.append("-" if g is None else
                         f"{100 * g['acc']['mlp']['mean']:.1f} -> {100 * g['acc']['attention']['mean']:.1f}, "
                         f"{dci(g['attention_minus_mlp'])} (n = {g['n']})")
        L.append(f"{label(c)} " + " | ".join(parts) + " |")

    L += ["", "## 4. Pair test and the rule without training", "",
          "Pair test: same question, two test images, two different correct answers; a pair counts only if "
          "both answers are right (section 5 of benchmark_summary.md). VQA-RAD has too few pairs to read. "
          "Nearest neighbour = the answer of the most similar training example, without training.", "",
          "| Dataset | Encoder | Pair accuracy: MLP | Pair accuracy: attention | Attention - MLP, pair accuracy (95% CI) | "
          "Nearest neighbour | Attention - nearest neighbour (95% CI) |", "|---|---|---|---|---|---|---|"]
    for c in cells.values():
        g, p = c["groups"]["all"], c["pair_test"]
        pair = ("- | - | -" if p is None else
                f"{pm(p['mlp']['pair_accuracy'])} {ci(p['mlp']['pair_accuracy_ci95'])} | "
                f"{pm(p['attention']['pair_accuracy'])} {ci(p['attention']['pair_accuracy_ci95'])} | "
                f"{dci(p['attention_minus_mlp'])}")
        L.append(f"{label(c)} {pair} | {100 * g['acc']['nearest_neighbour']['mean']:.1f} | "
                 f"{dci(g['attention_minus_nearest_neighbour'])} |")

    L += ["", "## 5. Training of the attention head", "",
          f"Runs at the limit = runs (of 10) whose best epoch is among the last {sched['patience']} allowed. "
          "Validation accuracy: mean of the three tuning seeds at their best epoch, on the split that also stops "
          "training (optimistic).", "",
          "| Dataset | Encoder | Patch tokens | MLP size chosen (hidden, depth, dropout) | Size of the MLP head of step 7 | "
          "Mean best epoch | Runs at the limit | Validation accuracy over the 8 sizes (lowest - highest) | "
          "Parameters: attention / MLP | Minutes |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells.values():
        t, n, m = c["training"], c["training"]["network"], c["mlp_network"]
        vals = [row["mean_val_acc"] for row in t["tuning"]]
        L.append(f"{label(c)} {t['attention']['tokens']} | {n['hidden']}, {n['depth']}, {n['dropout']:g} | "
                 f"{m['hidden']}, {m['depth']}, {m['dropout']:g} | {np.mean(t['best_epochs']):.0f} | "
                 f"{t['runs_at_the_limit']} | {100 * min(vals):.1f} - {100 * max(vals):.1f} | "
                 f"{t['n_parameters']:,} / {c['mlp_parameters']:,} | {t['seconds'] / 60:.0f} |")

    hyb = [c for c in cells.values() if "training_hybrid" in c]
    if hyb:
        L += ["", "## 6. Pooled vector + attended patches", "",
              "The attention head differs from the MLP in two ways: it attends over the patch tokens, and it does "
              "not get the encoder's pooled image vector. The pooled + attention head keeps the attention part "
              "unchanged and gives the MLP on top the pooled image vector as well: MLP([attended vector, pooled "
              "image vector, question vector]). Same training, grid and rule as the attention head. Trained on "
              "SLAKE only.", "",
              "| Dataset | Encoder | MLP | Attention | Pooled + attention | Pooled + attention - MLP (95% CI) | "
              "Pooled + attention - attention (95% CI) | Gain from the image: pooled + attention (95% CI) |",
              "|---|---|---|---|---|---|---|---|"]
        for c in hyb:
            g = c["groups"]["all"]
            L.append(f"{label(c)} {pm(g['acc']['mlp'])} | {pm(g['acc']['attention'])} | {pm(g['acc']['hybrid'])} | "
                     f"{dci(g['hybrid_minus_mlp'])} | {dci(g['hybrid_minus_attention'])} | "
                     f"{dci(g['gain_from_image']['hybrid'])} |")
        L += ["", "By kind of answer (values: MLP / attention / pooled + attention, then pooled + attention - MLP).", "",
              "| Dataset | Encoder | Yes/no | Yes/no: pooled + attention - MLP (95% CI) | Other answers | "
              "Other answers: pooled + attention - MLP (95% CI) |", "|---|---|---|---|---|---|"]
        for c in hyb:
            parts = []
            for group in ("yes/no", "other"):
                g = c["groups"][group]
                parts.append(f"{100 * g['acc']['mlp']['mean']:.1f} / {100 * g['acc']['attention']['mean']:.1f} / "
                             f"{100 * g['acc']['hybrid']['mean']:.1f} | {dci(g['hybrid_minus_mlp'])}")
            L.append(f"{label(c)} " + " | ".join(parts) + " |")
        L += ["", "Pair test and training of the pooled + attention head (runs at the limit and validation accuracy "
              "as in section 5).", "",
              "| Dataset | Encoder | Pair accuracy: pooled + attention | Pooled + attention - MLP, pair accuracy (95% CI) | "
              "MLP size chosen (hidden, depth, dropout) | Mean best epoch | Runs at the limit | "
              "Parameters: pooled + attention / attention / MLP | Minutes |", "|---|---|---|---|---|---|---|---|---|"]
        for c in hyb:
            t, p = c["training_hybrid"], c["pair_test"]
            n = t["network"]
            pair = ("- | -" if p is None else f"{pm(p['hybrid']['pair_accuracy'])} {ci(p['hybrid']['pair_accuracy_ci95'])} | "
                    f"{dci(p['hybrid_minus_mlp'])}")
            L.append(f"{label(c)} {pair} | {n['hidden']}, {n['depth']}, {n['dropout']:g} | "
                     f"{np.mean(t['best_epochs']):.0f} | {t['runs_at_the_limit']} | "
                     f"{t['n_parameters']:,} / {c['training']['n_parameters']:,} / {c['mlp_parameters']:,} | "
                     f"{t['seconds'] / 60:.0f} |")

    L += ["", f"## {7 if hyb else 6}. Limits", "",
          "- The attention part has fixed sizes (256 numbers, 4 heads) and the learning rate of the MLP (0.001); "
          "only the size of the MLP on top is chosen on the validation split. Other choices could do better.",
          "- The patch tokens come from the encoder's last layer, which already mixes information across the "
          "whole image. A patch token is therefore not a pure description of its own patch, and attention to a "
          "patch is not proof that the answer rests on what that patch shows.",
          "- The two heads do not see the same image information. The MLP gets the encoder's pooled image vector: "
          "the class token (BiomedCLIP, CLIP, PubMedCLIP) or the attention pooling of SigLIP 2, passed through the "
          "encoder's projection where it has one; pooling and projection were trained together with the text "
          "encoder. The attention head gets only the patch tokens: no class token and none of the encoder's "
          "pooling or projection, which it has to "
          "replace with what it learns from the training questions (4,919 on SLAKE, 1,351 on VQA-RAD, 19,654 on "
          "PathVQA). Attention - MLP is therefore the effect of attention together with the loss of the pooled "
          "vector. " + ("Section 6 adds a head that gets both the pooled vector and the attended patches "
                       "(SLAKE only), meant to separate the two." if hyb else "A head that gets both the pooled "
                       "vector and the attended patches would separate the two; it was not run."),
          "- Section 5 gives the parameters of both heads (all parameters of the step-2 answer head counted, as "
          "built). Neither head has more parameters in every cell.",
          "- The size of the MLP on top of the attention part was chosen under the longer schedule; the MLP heads "
          "of cells_long reuse the sizes chosen under the standard schedule. This favours the attention head.",
          "- The tokens are stored as float16 (rounding at most the value given in features\\token_info.json).",
          "- Only the multimodal head is new. Its gain from the image is measured against the question-only MLP, "
          "a different kind of head; a negative gain (as for some encoders on VQA-RAD, and on the yes/no "
          "questions of PathVQA) can come from the "
          "difference between the heads rather than from the image.",
          "- VQA-RAD is small (63 test images); its intervals are wide."]
    (BENCH_DIR / "attention_head_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", BENCH_DIR / "attention_head_summary.md", f"({len(cells)} cells)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="all", help="one of " + ", ".join(MAIN_DATASETS) + ", or all")
    parser.add_argument("--encoder", default="all", help="one of " + ", ".join(ENCODERS) + ", or all")
    parser.add_argument("--seeds", type=int, default=10, help="number of training seeds for the final runs")
    parser.add_argument("--force", action="store_true", help="run a cell again even if its result exists")
    parser.add_argument("--summarize", action="store_true", help="only write the tables over all finished cells")
    parser.add_argument("--variant", default="attention", choices=sorted(VARIANT_DIR),
                        help="attention (patch tokens only) or hybrid (pooled image vector + attended patches)")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.summarize:
        summarize(device)
        return
    torch.use_deterministic_algorithms(True, warn_only=True)
    exp.TRAIN.update(bench.LONG_SCHEDULE)
    for dataset in (MAIN_DATASETS if args.dataset == "all" else [args.dataset]):
        for encoder in (ENCODERS if args.encoder == "all" else [args.encoder]):
            if (VARIANT_DIR[args.variant] / f"{dataset}__{encoder}.npz").exists() and not args.force:
                continue
            train_cell(dataset, encoder, device, args.seeds, args.variant)


if __name__ == "__main__":
    main()
