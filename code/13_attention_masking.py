"""
Step 13. Grounding of the attention head (SLAKE test split).

Two questions about the attention head of step 12.

1. Masking (the test of step 8). Does the answer depend more on the region the question names than on a
   control region of the same size elsewhere? Same masked images, same questions, same statistics as in
   step 8, for three heads on the same frozen encoder:
       MLP, standard schedule   the heads of step 8, trained again; they must reproduce masking_metrics.json,
                                which checks this script against step 8
       MLP, longer schedule     the heads of cells_long (up to 400 epochs, patience 40)
       attention                the heads of step 12 (same longer schedule), loaded from disk
       pooled + attention       the pooled + attention ("hybrid") heads of step 12, where they exist
   The masked images are encoded once; the MLP heads get the pooled embedding, the attention head the
   patch tokens of the same forward pass (rounded to float16, as its training tokens), the pooled +
   attention head both.

2. Where does the attention head look (and that of the pooled + attention head)? For every test question whose question or answer names a boxed
   region: the share of its attention (mean of the 4 attention heads, original image) that falls on the
   patches of that region. A patch counts with the share of its pixels inside the named boxes. Compared with
       other questions   the mean share that the OTHER questions about the same image put on the same region
                         (does a question about a region look at it more than other questions do?)
       other boxes       the share the same question puts on the other boxed organs and lesions of its image,
                         per patch covered (does it look at this region more than at the rest of the anatomy?)
   Split by where the region is named: in the question text, or only in the answer (e.g. "Which organ is
   the largest?" -> "Liver"). The query of the attention comes from the question alone, so only the first
   can show the question text moving the attention; the second shows attention landing on the answer's region.

Results:  results\\benchmark\\attention_masking_metrics.json, attention_masking_summary.md
          results\\benchmark\\attention_masking\\slake__<encoder>.npz   (per-question values, attention maps)

Run from the FinalProject folder (after steps 8 and 12 have finished the SLAKE cells):
    .venv\\Scripts\\python.exe code\\13_attention_masking.py
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import BENCH_DIR, ENCODERS, use_project_hf_cache

use_project_hf_cache()
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def load_module(file_name, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file_name))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load_module("07_run_benchmark.py", "step7")      # load_cell, folders, LONG_SCHEDULE
exp = bench.exp                                          # the training code of step 2
step8 = load_module("08_masking_test.py", "step8")       # masked images and statistics
step11 = load_module("11_extract_patch_tokens.py", "step11")
step12 = load_module("12_attention_head.py", "step12")

STANDARD = dict(exp.TRAIN)                               # the schedule of step 2 (100 epochs, patience 15)
FILLS = step8.FILLS
N_CONTROL, N_BLOCKS = step8.N_CONTROL, step8.N_BLOCKS
N_VERSIONS = 1 + N_CONTROL * N_BLOCKS                    # version 0 = named region masked, 1.. = controls
HEADS = {"mlp_standard": "MLP, standard schedule", "mlp_long": "MLP, longer schedule", "attention": "Attention",
         "hybrid": "Pooled + attention"}
TOKEN_DIRS = {"attention": step12.ATT_DIR, "hybrid": step12.HYB_DIR}     # heads that read the patch tokens
OUT_DIR = BENCH_DIR / "attention_masking"


# ---------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------
def patch_coverage(s, grid, other_boxes=False):
    """Share of every patch (grid x grid, row by row) that lies inside the named boxes of one region, or
    (other_boxes=True) inside the boxes of the other organs and lesions of the same image, without the
    pixels of the named boxes."""
    height, width = s["pixels"].shape[:2]
    # square images: every encoder's resizing (and centre crop) keeps the whole image, so the patch grid
    # lies evenly over the original pixels
    assert height == width, s["img_name"]
    named = np.zeros((height, width), np.float32)
    for x0, y0, x1, y1 in s["target_boxes"]:
        named[y0:y1, x0:x1] = 1.0
    area = named
    if other_boxes:
        area = np.zeros((height, width), np.float32)
        for label, *box in step8.load_boxes(s["img_name"]):
            if label not in s["labels"]:
                x0, y0, x1, y1 = step8.clip_box(box, width, height)
                area[y0:y1, x0:x1] = 1.0
        area[named > 0] = 0.0
    return np.asarray(Image.fromarray(area).resize((grid, grid), Image.BOX), dtype=np.float64).ravel()


@torch.no_grad()
def attention_probabilities(model, tokens, q, pooled=None):
    """Answer probabilities of an attention head for every version of one image and every question.
    tokens [versions, n, d], q [questions, q_dim], pooled [versions, dim] (pooled + attention head only)
    ->  [versions, questions, answers]"""
    model.eval()
    nv, nq = tokens.shape[0], q.shape[0]
    toks = tokens[:, None].expand(nv, nq, *tokens.shape[1:]).reshape(nv * nq, *tokens.shape[1:])
    qq = q[None].expand(nv, nq, q.shape[1]).reshape(nv * nq, -1)
    pp = None if pooled is None else pooled[:, None].expand(nv, nq, pooled.shape[1]).reshape(nv * nq, -1)
    out = [F.softmax(model(toks[i:i + 512], qq[i:i + 512], None if pp is None else pp[i:i + 512])[0], dim=1)
           for i in range(0, nv * nq, 512)]
    return torch.cat(out).view(nv, nq, -1)


def keep_values(p0, pred0, P, PRED, yq, no_id):
    """Per evaluation row, as in step 8. p0, pred0 [rows]; P, PRED [rows, fills, versions] (numpy)."""
    k = {"p0": p0, "c0": (pred0 == yq).astype(np.float32), "no0": (pred0 == no_id).astype(np.float32)}
    for f in range(len(FILLS)):
        right = (PRED[:, f] == yq[:, None]).astype(np.float32)
        k[f"pT{f}"], k[f"pC{f}"] = P[:, f, 0], P[:, f, 1:].mean(1)
        k[f"cT{f}"], k[f"cC{f}"] = right[:, 0], right[:, 1:].mean(1)
    changed = (PRED[:, 0] != pred0[:, None]).astype(np.float32)
    says_no = (PRED[:, 0] == no_id).astype(np.float32)
    k["chT"], k["chC"] = changed[:, 0], changed[:, 1:].mean(1)
    k["noT"], k["noC"] = says_no[:, 0], says_no[:, 1:].mean(1)
    for b in range(N_BLOCKS):
        k[f"pCb{b}"] = P[:, 0, 1 + b * N_CONTROL:1 + (b + 1) * N_CONTROL].mean(1)
    return k


def analyse(keep, ctx):
    """The statistics of step 8 for one head (same code, same bootstrap draws)."""
    ev_item, ev_linked, n_items, clusters = ctx["ev_item"], ctx["ev_linked"], ctx["n_items"], ctx["clusters"]
    rows, link, sets = ctx["rows"], ctx["link"], ctx["sets"]
    boot_means, interval, stat = step8.boot_means, step8.interval, step8.stat

    def per_item(values, mask):
        total = np.bincount(ev_item[mask], weights=values[mask].astype(float), minlength=n_items)
        count = np.bincount(ev_item[mask], minlength=n_items)
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)

    item = lambda name, mask: np.stack([per_item(row, mask) for row in keep[name]])
    L = {name: item(name, ev_linked) for name in keep}
    O = {name: item(name, ~ev_linked) for name in keep}
    dropT, dropC = L["p0"] - L["pT0"], L["p0"] - L["pC0"]
    odropT, odropC = O["p0"] - O["pT0"], O["p0"] - O["pC0"]
    boot = boot_means([dropT, dropC, L["chT"], L["chC"], L["cT0"], L["cC0"], odropT, odropC], clusters)

    def gap_and_specificity(dT, dC, oT, oC, extra=()):
        b = boot_means([dT, dC, oT, oC, *extra], clusters)
        return {"drop_target": stat(dT), "drop_control": stat(dC), "gap": stat(dT - dC),
                "gap_ci95": interval(b[:, 0] - b[:, 1]), "gap_other_questions": stat(oT - oC),
                "specificity": {"value": float(np.nanmean(dT - dC) - np.nanmean(oT - oC)),
                                "ci95": interval((b[:, 0] - b[:, 1]) - (b[:, 2] - b[:, 3]))}}, b

    by_fill = {}
    for f, fill_name in enumerate(FILLS):
        entry, b = gap_and_specificity(L["p0"] - L[f"pT{f}"], L["p0"] - L[f"pC{f}"], O["p0"] - O[f"pT{f}"],
                                       O["p0"] - O[f"pC{f}"], extra=(L[f"cT{f}"], L[f"cC{f}"]))
        by_fill[fill_name] = {**entry, "acc_target": stat(L[f"cT{f}"]), "acc_control": stat(L[f"cC{f}"]),
                              "acc_gap_ci95": interval(b[:, 5] - b[:, 4])}
    by_block = [gap_and_specificity(dropT, L["p0"] - L[f"pCb{b}"], odropT, O["p0"] - O[f"pCb{b}"])[0]
                for b in range(N_BLOCKS)]
    has = ~np.isnan(L["p0"][0])

    def subset(mask):
        m = np.where(mask & has, 1.0, np.nan)[None]
        b = boot_means([dropT * m, dropC * m, L["chT"] * m, L["chC"] * m], clusters)
        return {"n_items": int((mask & has).sum()), "n_images": int(len(np.unique(clusters[mask & has]))),
                "drop_target": stat(dropT * m), "drop_control": stat(dropC * m),
                "gap": stat((dropT - dropC) * m), "gap_ci95": interval(b[:, 0] - b[:, 1]),
                "changed_target": stat(L["chT"] * m), "changed_control": stat(L["chC"] * m),
                "changed_gap_ci95": interval(b[:, 2] - b[:, 3])}

    presence = np.array([link[i] >= 0 and rows[i]["content_type"] == "Organ" and rows[i]["answer"] == "yes"
                         and rows[i]["answer_type"] == "CLOSED" for i in range(n_items)])
    answer_no = np.array([r["answer"] == "no" for r in rows])
    liver = np.array([link[i] >= 0 and sets[link[i]]["labels"] == ["Liver"] for i in range(n_items)])
    pm = np.where(presence & has, 1.0, np.nan)[None]
    pb = boot_means([L["noT"] * pm, L["noC"] * pm], clusters) if (presence & has).any() else None
    return {
        "linked": {
            "n_items": int(has.sum()), "n_images": int(len(np.unique(clusters[has]))),
            "p_true_original": stat(L["p0"]), "p_true_target": stat(L["pT0"]), "p_true_control": stat(L["pC0"]),
            "acc_original": stat(L["c0"]), "acc_target": stat(L["cT0"]), "acc_control": stat(L["cC0"]),
            "acc_gap_ci95": interval(boot[:, 5] - boot[:, 4]),
            **{k: v for k, v in subset(np.ones(n_items, bool)).items() if k not in ("n_items", "n_images")},
        },
        "by_fill": by_fill, "by_control_block": by_block,
        "without_answer_no": subset(~answer_no), "liver": subset(liver), "other_regions": subset(~liver),
        "other_questions_same_image": {
            "n_items": int((~np.isnan(O["p0"][0])).sum()),
            "p_true_original": stat(O["p0"]), "drop_target": stat(odropT), "drop_control": stat(odropC),
            "gap": stat(odropT - odropC), "gap_ci95": interval(boot[:, 6] - boot[:, 7])},
        "specificity": {"value": float(np.nanmean(dropT - dropC) - np.nanmean(odropT - odropC)),
                        "ci95": interval((boot[:, 0] - boot[:, 1]) - (boot[:, 6] - boot[:, 7]))},
        "presence_questions": None if pb is None else {
            "n_items": int((presence & has).sum()),
            "says_no_original": stat(L["no0"] * pm), "says_no_target": stat(L["noT"] * pm),
            "says_no_control": stat(L["noC"] * pm), "gap_ci95": interval(pb[:, 0] - pb[:, 1])},
    }, {f: (L["p0"] - L[f"pT{f}"], L["p0"] - L[f"pC{f}"], O["p0"] - O[f"pT{f}"], O["p0"] - O[f"pC{f}"])
        for f in range(len(FILLS))}


def compare_heads(a, b, clusters, v_seeds=(2, 1)):
    """Head a minus head b (attention minus MLP unless named otherwise): difference of the gaps and of the
    specificities, per fill. The two heads are different models, so their seeds are resampled independently
    (as for the contrastive heads in step 8; one seed stream per head: MLP 1, attention 2, pooled +
    attention 3); the test images are drawn the same way for both."""
    out = {}
    for f, fill_name in enumerate(FILLS):
        ba = step8.boot_means(list(a[f]), clusters, v_seed=v_seeds[0])
        bb = step8.boot_means(list(b[f]), clusters, v_seed=v_seeds[1])
        gap_a, gap_b = ba[:, 0] - ba[:, 1], bb[:, 0] - bb[:, 1]
        spec_a, spec_b = gap_a - (ba[:, 2] - ba[:, 3]), gap_b - (bb[:, 2] - bb[:, 3])
        value = lambda x: float(np.nanmean(x[0] - x[1]))
        out[fill_name] = {
            "gap": {"value": value(a[f]) - value(b[f]), "ci95": step8.interval(gap_a - gap_b)},
            "specificity": {"value": (value(a[f]) - value(a[f][2:])) - (value(b[f]) - value(b[f][2:])),
                            "ci95": step8.interval(spec_a - spec_b)}}
    return out


# ---------------------------------------------------------------------------------------------
# One encoder
# ---------------------------------------------------------------------------------------------
def run_encoder(key, sets, link, named, device):
    start = time.time()
    name = f"slake__{key}"
    cells = {"mlp_standard": bench.CELL_DIR, "mlp_long": bench.LONG_DIR}
    settings = {h: json.loads((d / f"{name}.json").read_text(encoding="utf-8"))["settings"] for h, d in cells.items()}
    stored = {h: np.load(d / f"{name}.npz")["test_pred__multimodal"] for h, d in cells.items()}
    token_heads = [h for h in TOKEN_DIRS if (TOKEN_DIRS[h] / "models" / f"{name}.pt").exists()]
    assert "attention" in token_heads, name
    for h in token_heads:
        stored[h] = np.load(TOKEN_DIRS[h] / f"{name}.npz")[f"test_pred__{h}"]
    IMG, QST, data, vocab = bench.load_cell("slake", key, device)
    TOK = step12.load_tokens("slake", key, device, IMG.shape[0])
    te = data["test"]
    y, img, q, rows = te["y"], te["img"], te["q"], te["rows"]
    n_items = len(rows)
    clusters = img.cpu().numpy()
    in_vocab = (y < len(vocab)).cpu().numpy()
    no_id = vocab.index("no")
    feats_row = {n: i for i, n in enumerate(np.load(bench.feature_file("slake", key))["image_names"].tolist())}

    # ---- evaluation rows (as in step 8): every test question of an image x every masked region of it ----
    sets_of_image = {}
    for t, s in enumerate(sets):
        sets_of_image.setdefault(s["img_name"], []).append(t)
    ev_item, ev_set, ev_linked = [], [], []
    for i, r in enumerate(rows):
        if not in_vocab[i]:
            continue
        for t in sets_of_image.get(r["img_name"], []):
            if link[i] == t:
                ev_item.append(i); ev_set.append(t); ev_linked.append(True)
            elif not (named[i] & set(sets[t]["labels"])):
                ev_item.append(i); ev_set.append(t); ev_linked.append(False)
    ev_item_t, ev_set_t = torch.tensor(ev_item, device=device), torch.tensor(ev_set, device=device)
    ev_item, ev_set, ev_linked = np.array(ev_item), np.array(ev_set), np.array(ev_linked)
    yq_t, qq = y[ev_item_t], QST[q[ev_item_t]]
    yq = yq_t.cpu().numpy()
    ctx = {"ev_item": ev_item, "ev_linked": ev_linked, "n_items": n_items, "clusters": clusters,
           "rows": rows, "link": link, "sets": sets}

    # ---- the heads: MLPs trained again (both schedules), attention heads loaded ----
    models = {}
    for head, schedule in (("mlp_standard", STANDARD), ("mlp_long", {**STANDARD, **bench.LONG_SCHEDULE})):
        exp.TRAIN.clear(); exp.TRAIN.update(schedule)
        net = settings[head]["networks"]["multimodal"]
        models[head] = [exp.train_model("both", net, s, IMG, QST, data, len(vocab))[0]
                        for s in range(settings[head]["n_seeds"])]
    exp.TRAIN.clear(); exp.TRAIN.update(STANDARD)
    for h in token_heads:
        saved = torch.load(TOKEN_DIRS[h] / "models" / f"{name}.pt", map_location=device)
        models[h] = [step12.build_model(saved, state, device) for state in saved["states"]]
    agreement = {}
    for head, ms in models.items():
        same = []
        for s, model in enumerate(ms):
            if head in TOKEN_DIRS:
                pred = step12.scores(model, TOK, QST, te, IMG=IMG if head == "hybrid" else None).cpu().numpy()
            else:
                pred = exp.predict(model, exp.make_inputs("both", IMG[img], QST[q])).cpu().numpy()
            same.append(float((pred == stored[head][s]).mean()))
        agreement[head] = float(np.mean(same))

    # ---- original images ----
    P0, PRED0 = {}, {}
    for head, ms in models.items():
        P0[head], PRED0[head] = [], []
        for model in ms:
            if head in TOKEN_DIRS:
                model.eval()
                with torch.no_grad():
                    probs = torch.cat([F.softmax(model(TOK[img[ev_item_t[i:i + 512]]], qq[i:i + 512],
                                                       IMG[img[ev_item_t[i:i + 512]]] if head == "hybrid" else None)[0],
                                                 dim=1) for i in range(0, len(ev_item), 512)])
            else:
                probs = step8.probabilities(model, torch.cat([IMG[img[ev_item_t]], qq], 1))
            P0[head].append(probs.gather(1, yq_t[:, None]).squeeze(1).cpu().numpy())
            PRED0[head].append(probs.argmax(1).cpu().numpy())

    # ---- masked images: pooled embedding and patch tokens from one forward pass ----
    P_tok = {h: np.zeros((len(models[h]), len(ev_item), len(FILLS), N_VERSIONS), np.float32) for h in token_heads}
    PRED_tok = {h: np.zeros((len(models[h]), len(ev_item), len(FILLS), N_VERSIONS), np.int64) for h in token_heads}
    encoder = step11.TokenEncoder(key, device)
    V, token_check = [], []
    for t, s in enumerate(sets):
        pictures = []
        for value in FILLS.values():
            pictures.append(Image.fromarray(step8.fill(s["pixels"], s["target_boxes"], value)))
            pictures += [Image.fromarray(step8.fill(s["pixels"], c, value)) for c in s["control_boxes"]]
        pooled, tokens = encoder.images_and_tokens(pictures)
        V.append(torch.tensor(pooled))
        # the original image again, alone: its tokens must agree with the stored tokens of step 11
        _, t0 = encoder.images_and_tokens([Image.fromarray(s["pixels"])])
        stored_t0 = TOK[feats_row[s["img_name"]]].float().cpu().numpy()
        # relative to the largest token value: one image alone gives very slightly different numbers than in a
        # batch of 64, which can move a value to the next float16 step
        token_check.append(float(np.abs(t0[0].astype(np.float16).astype(np.float32) - stored_t0).max()
                                 / np.abs(stored_t0).max()))
        here = np.flatnonzero(ev_set == t)
        if len(here):
            toks = torch.from_numpy(tokens.astype(np.float16)).to(device)      # rounded like the training tokens
            pooled_n = F.normalize(torch.tensor(pooled), dim=1).to(device)       # as V below (pooled + attention)
            here_t = torch.tensor(here, device=device)
            for h in token_heads:
                for k, model in enumerate(models[h]):
                    probs = attention_probabilities(model, toks, qq[here_t],     # [versions, questions, answers]
                                                    pooled_n if h == "hybrid" else None)
                    p_true = probs.gather(2, yq_t[here_t][None, :, None].expand(probs.shape[0], len(here), 1)).squeeze(2)
                    shape = (len(FILLS), N_VERSIONS, len(here))
                    P_tok[h][k, here] = p_true.view(shape).permute(2, 0, 1).cpu().numpy()
                    PRED_tok[h][k, here] = probs.argmax(2).view(shape).permute(2, 0, 1).cpu().numpy()
    del encoder
    V = F.normalize(torch.stack(V), dim=2).to(device).view(len(sets), len(FILLS), N_VERSIONS, -1)

    # ---- per evaluation row, per head and seed ----
    keep = {}
    for head, ms in models.items():
        rows_of = []
        for k, model in enumerate(ms):
            if head in P_tok:
                P, PRED = P_tok[head][k], PRED_tok[head][k]
            else:      # exactly as in step 8: all evaluation rows at once, one version at a time
                P = np.zeros((len(ev_item), len(FILLS), N_VERSIONS), np.float32)
                PRED = np.zeros((len(ev_item), len(FILLS), N_VERSIONS), np.int64)
                for f in range(len(FILLS)):
                    probs = [step8.probabilities(model, torch.cat([V[ev_set_t, f, v], qq], 1)) for v in range(N_VERSIONS)]
                    P[:, f] = torch.stack([p.gather(1, yq_t[:, None]).squeeze(1) for p in probs], 1).cpu().numpy()
                    PRED[:, f] = torch.stack([p.argmax(1) for p in probs], 1).cpu().numpy()
            rows_of.append(keep_values(P0[head][k], PRED0[head][k], P, PRED, yq, no_id))
        keep[head] = {n: np.stack([r[n] for r in rows_of]) for n in rows_of[0]}        # [seeds, rows]

    heads, parts = {}, {}
    for head in models:
        heads[head], parts[head] = analyse(keep[head], ctx)
        heads[head]["agreement_with_stored_predictions"] = agreement[head]
    comparison = compare_heads(parts["attention"], parts["mlp_long"], clusters)
    if "hybrid" in models:
        hybrid_comparison = {"hybrid_minus_mlp_long": compare_heads(parts["hybrid"], parts["mlp_long"], clusters, (3, 1)),
                             "hybrid_minus_attention": compare_heads(parts["hybrid"], parts["attention"], clusters, (3, 2))}

    # ---- where does the attention head look? (original images) ----
    grid = int(round(TOK.shape[1] ** 0.5))
    cover = torch.tensor(np.stack([patch_coverage(s, grid) for s in sets]), device=device, dtype=torch.float32)
    cover_rows = cover[ev_set_t]                                                  # [rows, patches]
    others = torch.tensor(np.stack([patch_coverage(s, grid, other_boxes=True) for s in sets]), device=device,
                          dtype=torch.float32)[ev_set_t]                          # the image's other boxes
    def shares(ms):
        """Attention share on the named region and on the image's other boxes [seeds, rows], and the mean map."""
        mass, mass_others, maps = [], [], []
        for model in ms:
            model.eval()
            with torch.no_grad():
                w = torch.cat([model.attend(TOK[img[ev_item_t[i:i + 512]]], qq[i:i + 512])[1].mean(1)
                               for i in range(0, len(ev_item), 512)])             # [rows, patches], sums to 1
            mass.append((w * cover_rows).sum(1).cpu().numpy())
            mass_others.append((w * others).sum(1).cpu().numpy())
            maps.append(w.cpu().numpy())
        return np.stack(mass), np.stack(mass_others), np.mean(maps, 0).astype(np.float32)  # map: mean over seeds, heads

    mass, mass_others, attention_map = shares(models["attention"])
    even = np.broadcast_to(cover_rows.mean(1).cpu().numpy(), mass.shape)          # attention spread evenly
    even_others = np.broadcast_to(others.mean(1).cpu().numpy(), mass.shape)
    has_others = even_others[0] > 0                                               # the image has other boxes

    def per_item(values, mask):
        total = np.bincount(ev_item[mask], weights=values[mask].astype(float), minlength=n_items)
        count = np.bincount(ev_item[mask], minlength=n_items)
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)

    item = lambda x, mask: np.stack([per_item(row, mask) for row in x])
    # the region named in the question text itself (and not only in the answer)
    via_q = np.array([link[i] >= 0 and bool(step8.named_labels(rows[i]["question"], sets[link[i]]["labels"]))
                      for i in range(n_items)])

    def compare(selected, mass, mass_others):
        # Every question about a region against the other questions about the same image, on the SAME region:
        # per question, its share on the region and the mean share of the other questions on that region.
        # (A question about one region of an image is an "other question" for another region of that image.)
        n_seeds = mass.shape[0]
        Lm, Om = np.full((n_seeds, n_items), np.nan), np.full((n_seeds, n_items), np.nan)
        Le, n_other = np.full(n_items, np.nan), []
        for r in np.flatnonzero(ev_linked):
            i, t = ev_item[r], ev_set[r]
            others_t = np.flatnonzero(~ev_linked & (ev_set == t))
            if not selected[i] or not len(others_t):
                continue
            Lm[:, i], Om[:, i], Le[i] = mass[:, r], mass[:, others_t].mean(1), even[0, r]
            n_other.append(len(others_t))
        b = step8.boot_means([Lm, Om], clusters)
        # the same question, the other boxed organs and lesions of its image
        both = np.where(selected, 1.0, np.nan)[None]
        Rm, Re = item(mass, ev_linked & has_others) * both, item(even, ev_linked & has_others) * both
        Xm, Xe = item(mass_others, ev_linked & has_others) * both, item(even_others, ev_linked & has_others) * both
        c = step8.boot_means([Rm, Re, Xm, Xe], clusters)
        return {
            "other_questions_same_region": {
                "n_items": int((~np.isnan(Lm[0])).sum()), "n_images": int(len(np.unique(clusters[~np.isnan(Lm[0])]))),
                "mean_other_questions_per_item": float(np.mean(n_other)),
                "named": step8.stat(Lm), "other_questions": step8.stat(Om), "even_spread": float(np.nanmean(Le)),
                "difference": {"value": float(np.nanmean(Lm) - np.nanmean(Om)), "ci95": step8.interval(b[:, 0] - b[:, 1])},
                "ratio": {"value": float(np.nanmean(Lm) / np.nanmean(Om)), "ci95": step8.interval(b[:, 0] / b[:, 1])}},
            "other_regions_same_question": {
                "n_items": int((~np.isnan(Rm[0])).sum()), "named_ratio": float(np.nanmean(Rm) / np.nanmean(Re)),
                "mass": step8.stat(Xm), "even_spread": float(np.nanmean(Xe)),
                "ratio": float(np.nanmean(Xm) / np.nanmean(Xe)),
                "ratio_named_over_other_regions": float((np.nanmean(Rm) / np.nanmean(Re)) / (np.nanmean(Xm) / np.nanmean(Xe))),
                "ratio_named_over_other_regions_ci95": step8.interval((c[:, 0] / c[:, 1]) / (c[:, 2] / c[:, 3]))},
        }

    def looks_of(mass, mass_others):
        return {"grid": grid, "all_linked": compare(np.ones(n_items, bool), mass, mass_others),
                "named_in_question": compare(via_q, mass, mass_others),
                "named_only_in_answer": compare(np.array([link[i] >= 0 for i in range(n_items)]) & ~via_q,
                                                mass, mass_others)}

    looks = looks_of(mass, mass_others)
    extra = {}
    if "hybrid" in models:
        h_mass, h_mass_others, h_map = shares(models["hybrid"])
        looks_hybrid = looks_of(h_mass, h_mass_others)
        extra = {"hybrid_attention_mass": h_mass, "hybrid_attention_mass_other_boxes": h_mass_others,
                 "hybrid_attention_map": h_map}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT_DIR / f"{name}.npz", ev_item=ev_item, ev_set=ev_set, ev_linked=ev_linked,
                        test_qid=np.array([str(r["qid"]) for r in rows]), clusters=clusters,
                        attention_mass=mass, even_spread=even[0], patch_cover=cover.cpu().numpy(),
                        attention_mass_other_boxes=mass_others, even_spread_other_boxes=even_others[0],
                        attention_map=attention_map,                           # mean over seeds and heads
                        named_in_question=via_q,
                        set_img=np.array([s["img_name"] for s in sets]),
                        set_labels=np.array(["|".join(s["labels"]) for s in sets]),
                        set_boxes=np.array([json.dumps([list(map(int, b)) for b in s["target_boxes"]]) for s in sets]),
                        set_size=np.array([s["pixels"].shape[0] for s in sets]),
                        **extra, **{f"{head}__{n}": v for head, kk in keep.items() for n, v in kk.items()})
    r, a, w = heads["mlp_long"]["linked"], heads["attention"]["linked"], looks["all_linked"]["other_questions_same_region"]
    print(f"{key:11s} gap MLP(long) {100 * r['gap']['mean']:.1f} {[round(100 * v, 1) for v in r['gap_ci95']]}  "
          f"attention {100 * a['gap']['mean']:.1f} {[round(100 * v, 1) for v in a['gap_ci95']]}  "
          f"attention on named region {100 * w['named']['mean']:.1f}% (even {100 * w['even_spread']:.1f}%, "
          f"other questions {100 * w['other_questions']['mean']:.1f}%)  agreement {agreement}  "
          f"{time.time() - start:.0f} s", flush=True)
    result = {"heads": heads, "attention_minus_mlp_long": comparison, "where_attention_looks": looks,
              "checks": {"agreement_with_stored_predictions": agreement,
                         "largest_relative_token_difference_original_images": float(max(token_check)),
                         "evaluation_rows": int(len(ev_item)), "linked_rows": int(ev_linked.sum())}}
    if "hybrid" in models:
        h, wh = heads["hybrid"]["linked"], looks_hybrid["all_linked"]["other_questions_same_region"]
        print(f"{key:11s} pooled + attention: gap {100 * h['gap']['mean']:.1f} "
              f"{[round(100 * v, 1) for v in h['gap_ci95']]}  on named region {100 * wh['named']['mean']:.1f}% "
              f"(other questions {100 * wh['other_questions']['mean']:.1f}%)", flush=True)
        result.update(hybrid_comparison)
        result["where_hybrid_looks"] = looks_hybrid
    return result


# ---------------------------------------------------------------------------------------------
# Check against step 8, and the summary
# ---------------------------------------------------------------------------------------------
def numbers(d, prefix=""):
    """All numbers of a nested result, by path."""
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(numbers(v, f"{prefix}/{k}"))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(numbers(v, f"{prefix}/{i}"))
    elif isinstance(d, (int, float)) and not isinstance(d, bool):
        out[prefix] = float(d)
    return out


def check_against_step8(result, step8_result):
    """Largest difference between the MLP (standard schedule) here and the multimodal heads of step 8,
    over every number both report."""
    mine, theirs = numbers(result), numbers(step8_result)
    common = [k for k in mine if k in theirs and "agreement" not in k]
    return {"numbers_compared": len(common), "largest_difference": max(abs(mine[k] - theirs[k]) for k in common)}


def write_summary(m):
    num, pp = step8.num, step8.pp
    ci = step8.ci
    enc = m["encoders"]
    lab = lambda k: ENCODERS[k]["label"]
    d = m["data"]
    analysed = next(iter(enc.values()))["heads"]["attention"]["linked"]["n_items"]
    L = ["# Grounding of the attention head (SLAKE test split)", "",
         f"The masking test of step 8 ({d['linked_items']} test questions whose question or answer names a boxed "
         f"region; {analysed} analysed, the rest have a correct answer outside the training vocabulary; "
         f"{d['regions']} image-region combinations on {d['images']} images), now also for the attention head of "
         "step 12" + (" and for the pooled + attention head (the attention head with the pooled image vector added "
                      "to the input of its MLP; attention_head_summary.md section 6). "
                      if any("hybrid" in e["heads"] for e in enc.values()) else ". ") +
         "Probability = the probability the head gives to the correct answer, in percent. Drop = original minus "
         "masked. Gap = drop when the named region is masked minus drop when a control region of the same size "
         "is masked. Mean ± SD over 10 seeds; intervals resample test images and seeds. Main analysis: mean-colour "
         "fill, control = average over 20 placements. MLP (longer schedule) is the closest comparison for the "
         "attention head: both are trained for up to 400 epochs with patience 40.", "",
         "## 1. Checks", "",
         "| Encoder | MLP (standard) against step 8: numbers compared, largest difference | Heads that give their stored "
         "test predictions: MLP standard / MLP longer / attention / pooled + attention | Tokens of the original images encoded again "
         "(one image at a time) against the stored tokens: largest difference, relative to the largest value |",
         "|---|---|---|---|"]
    for key, e in enc.items():
        c, a = e["checks"], e["checks"]["agreement_with_stored_predictions"]
        L.append(f"| {lab(key)} | {c['step8']['numbers_compared']}, {c['step8']['largest_difference']:.1e} | "
                 + " / ".join(f"{100 * a[h]:.2f}%" if h in a else "-" for h in HEADS) + " | "
                 f"{c['largest_relative_token_difference_original_images']:.1e} |")

    L += ["", "## 2. Questions that name the masked region (mean-colour fill)", "",
          "| Encoder | Head | Probability original | Drop: region masked | Drop: control masked | Gap (95% CI) | "
          "Answer changes: region / control (95% CI of the difference) | Accuracy: original / region masked / "
          "control masked |", "|---|---|---|---|---|---|---|---|"]
    for key, e in enc.items():
        for head, title in HEADS.items():
            if head not in e["heads"]:
                continue
            r = e["heads"][head]["linked"]
            L.append(f"| {lab(key)} | {title} | {pp(r['p_true_original'])} | {pp(r['drop_target'])} | "
                     f"{pp(r['drop_control'])} | {pp(r['gap'])} {ci(r['gap_ci95'])} | "
                     f"{100 * r['changed_target']['mean']:.1f} / {100 * r['changed_control']['mean']:.1f} "
                     f"{ci(r['changed_gap_ci95'])} | {100 * r['acc_original']['mean']:.1f} / "
                     f"{100 * r['acc_target']['mean']:.1f} / {100 * r['acc_control']['mean']:.1f} |")

    L += ["", "## 3. Attention head against the MLP (longer schedule), by fill", "",
          "Gap and difference to other questions (the gap of the questions that name the region minus the gap of "
          "the other questions about the same image, step 8 section 2). Attention - MLP: 95% CI with the seeds "
          "of the two heads resampled independently.", "",
          "| Encoder | Fill | Gap: MLP (95% CI) | Gap: attention (95% CI) | Gap: attention - MLP (95% CI) | "
          "Difference to other questions: MLP (95% CI) | Same: attention (95% CI) | Same: attention - MLP (95% CI) |",
          "|---|---|---|---|---|---|---|---|"]
    for key, e in enc.items():
        for fill_name in FILLS:
            a, b = e["heads"]["attention"]["by_fill"][fill_name], e["heads"]["mlp_long"]["by_fill"][fill_name]
            c = e["attention_minus_mlp_long"][fill_name]
            L.append(f"| {lab(key)} | {fill_name} | {step8.gci(b)} | {step8.gci(a)} | "
                     f"{num(100 * c['gap']['value'], sign=True)} {ci(c['gap']['ci95'])} | {step8.sci(b)} | "
                     f"{step8.sci(a)} | {num(100 * c['specificity']['value'], sign=True)} {ci(c['specificity']['ci95'])} |")

    hyb = {key: e for key, e in enc.items() if "hybrid" in e["heads"]}
    if hyb:
        L += ["", "## 3b. Pooled + attention head against the MLP (longer schedule) and the attention head, by fill", "",
              "As section 3. Intervals of differences resample the seeds of the two heads independently.", "",
              "| Encoder | Fill | Gap: pooled + attention (95% CI) | Gap: - MLP (95% CI) | Gap: - attention (95% CI) | "
              "Difference to other questions: pooled + attention (95% CI) | Same: - MLP (95% CI) | "
              "Same: - attention (95% CI) |", "|---|---|---|---|---|---|---|---|"]
        for key, e in hyb.items():
            for fill_name in FILLS:
                h = e["heads"]["hybrid"]["by_fill"][fill_name]
                vm, va = e["hybrid_minus_mlp_long"][fill_name], e["hybrid_minus_attention"][fill_name]
                dd = lambda x: f"{num(100 * x['value'], sign=True)} {ci(x['ci95'])}"
                L.append(f"| {lab(key)} | {fill_name} | {step8.gci(h)} | {dd(vm['gap'])} | {dd(va['gap'])} | "
                         f"{step8.sci(h)} | {dd(vm['specificity'])} | {dd(va['specificity'])} |")

    L += ["", "## 4. How robust is the gap of the attention head?", "",
          "Number of 95% intervals that exclude 0, as in step 8 section 7 (3 fills, 4 blocks of control "
          "placements), and the gap on parts of the questions (n = questions / images).", "",
          "| Encoder | Head | Gap: fills (of 3) | Gap: blocks (of 4) | Difference to other questions: fills (of 3) | "
          "Same: blocks (of 4) | Without answer no: gap (95% CI) | Liver: gap (95% CI) | Other regions: gap (95% CI) |",
          "|---|---|---|---|---|---|---|---|---|"]
    ex = step8.excludes_zero
    for key, e in enc.items():
        for head in ("mlp_long", "attention", "hybrid"):
            if head not in e["heads"]:
                continue
            r = e["heads"][head]
            fills, blocks = list(r["by_fill"].values()), r["by_control_block"]
            parts = " | ".join(f"{r[k]['n_items']} / {r[k]['n_images']}: {step8.gci(r[k])}"
                               for k in ("without_answer_no", "liver", "other_regions"))
            L.append(f"| {lab(key)} | {HEADS[head]} | {sum(ex(x['gap_ci95']) for x in fills)} | "
                     f"{sum(ex(x['gap_ci95']) for x in blocks)} | {sum(ex(x['specificity']['ci95']) for x in fills)} | "
                     f"{sum(ex(x['specificity']['ci95']) for x in blocks)} | {parts} |")

    L += ["", "## 5. \"Does the picture contain X?\" (correct answer yes, X is the masked region)", "",
          "| Encoder | Head | Items | Says no: original | Says no: X masked | Says no: control masked | "
          "Difference 95% CI |", "|---|---|---|---|---|---|---|"]
    for key, e in enc.items():
        for head in ("mlp_long", "attention", "hybrid"):
            if head not in e["heads"]:
                continue
            p = e["heads"][head]["presence_questions"]
            if p:
                L.append(f"| {lab(key)} | {HEADS[head]} | {p['n_items']} | {pp(p['says_no_original'])} | "
                         f"{pp(p['says_no_target'])} | {pp(p['says_no_control'])} | {ci(p['gap_ci95'])} |")

    parts = (("all_linked", "all"), ("named_in_question", "named in the question"),
             ("named_only_in_answer", "named only in the answer"))
    L += ["", "## 6. Where does the attention head look?", "",
          "Share of the attention (mean of the 4 attention heads, original image) on the patches of the region "
          "the question is about, in percent. Each question is compared with the other questions about the same "
          "image, measured on the same region (their mean share); a question about one region of an image counts "
          "as an other question for another region of it. Even spread = the share if attention were spread evenly "
          "over all patches. The query of the attention comes from the question alone (the weights also depend on "
          "the image), so only questions whose own text names the region can show the question text moving the "
          "attention. Questions whose region is named only in the answer (for example \"What is the largest organ "
          "in the picture?\" -> \"Liver\") show attention landing on the answer's region. Pooled + attention = "
          "the attention part of that head, measured the same way. n = questions / images.",
          "",
          "| Encoder | Head | Patches | Region named | n | Share on the region | Other questions, same region | "
          "Even spread | Difference (95% CI) | Ratio (95% CI) |", "|---|---|---|---|---|---|---|---|---|---|"]
    looked = lambda e: [("Attention", e["where_attention_looks"])] + (
        [("Pooled + attention", e["where_hybrid_looks"])] if "where_hybrid_looks" in e else [])
    for key, head_title, w in [(k, t, w) for k, e in enc.items() for t, w in looked(e)]:
        for part, title in parts:
            v = w[part]["other_questions_same_region"]
            L.append(f"| {lab(key)} | {head_title} | {w['grid']} x {w['grid']} | {title} | {v['n_items']} / {v['n_images']} | "
                     f"{pp(v['named'])} | {pp(v['other_questions'])} | {100 * v['even_spread']:.1f} | "
                     f"{num(100 * v['difference']['value'], sign=True)} {ci(v['difference']['ci95'])} | "
                     f"{v['ratio']['value']:.2f} [{v['ratio']['ci95'][0]:.2f}, {v['ratio']['ci95'][1]:.2f}] |")
    L += ["", "The same questions, compared with the other boxed organs and lesions of their image (the pixels of "
          "the named boxes left out; questions are left out when their image has no other box outside the named "
          "ones). Ratio = share of the attention / share of the patches. A ratio above 1 on the other boxes means "
          "the head looks at the anatomy in general; the last column asks whether the named region gets more "
          "than the rest of it.", "",
          "| Encoder | Head | Region named | n | Ratio on the named region | Ratio on the other boxes | "
          "Named / other boxes (95% CI) |", "|---|---|---|---|---|---|---|"]
    for key, head_title, w in [(k, t, w) for k, e in enc.items() for t, w in looked(e)]:
        for part, title in parts:
            x = w[part]["other_regions_same_question"]
            lo, hi = x["ratio_named_over_other_regions_ci95"]
            L.append(f"| {lab(key)} | {head_title} | {title} | {x['n_items']} | {x['named_ratio']:.2f} | {x['ratio']:.2f} | "
                     f"{x['ratio_named_over_other_regions']:.2f} [{lo:.2f}, {hi:.2f}] |")

    L += ["", "## 7. Limits", "",
          "- The patch tokens come from the encoder's last layer, which mixes information across the whole image. "
          "Attention on a patch is therefore not proof that the answer rests on what that patch shows, and "
          "masking a region also changes the tokens of patches outside it.",
          f"- Many regions are small: {d['regions_smaller_than_one_patch']['16']} of the {d['regions']} regions "
          f"are smaller than one 16 x 16 patch, {d['regions_smaller_than_one_patch']['32']} smaller than one "
          "32 x 32 patch (PubMedCLIP). The share of attention on such a region can only be small.",
          "- Attention is the mean of the 4 attention heads. One head could look at the region while the others "
          "do not; this mean would hide that.",
          "- Part of the attention goes to patches on the black background (fig15), and the CLIP head gives the "
          "body less than an even share. Vision transformers are known to keep image-wide information in a few "
          "low-information patches (Darcet et al., \"Vision Transformers Need Registers\", ICLR 2024), so attention "
          "there most likely reads that information, not the background itself. This was not tested here.",
          "- The probabilities on the original image use the stored embeddings and tokens (encoded in batches of "
          "64, as in step 8); the masked versions are encoded in one batch of 63. The batch changes the numbers "
          "very slightly (section 1). The gap and the difference to other questions do not depend on it, because "
          "the original image cancels out; the drops and accuracies carry a small offset.",
          "- The attention head and the MLP do not see the same image information (attention_head_summary.md, "
          "Limits): a difference between them is not the effect of attention alone. The pooled + attention head "
          "sees both; it can also answer from the pooled vector alone and ignore what it attends to, so its "
          "attention shares say where it looks, not how much the answer rests on it.",
          "- The limits of step 8 apply unchanged: named and control boxes differ in brightness, a third of the "
          "control placements touch another organ's box, the linking rule finds only questions that use a box "
          "label, and many intervals are shown."]
    (BENCH_DIR / "attention_masking_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", default="all", help="one of " + ", ".join(ENCODERS) + ", or all")
    parser.add_argument("--summarize", action="store_true", help="only write the summary from the stored metrics")
    args = parser.parse_args()
    if args.summarize:
        write_summary(json.loads((BENCH_DIR / "attention_masking_metrics.json").read_text(encoding="utf-8")))
        print("wrote", BENCH_DIR / "attention_masking_summary.md")
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True, warn_only=True)
    rows = bench.load_rows("slake")["test"]
    sets, link, named, dropped = step8.build_variants(rows)
    step8_metrics = json.loads((BENCH_DIR / "masking_metrics.json").read_text(encoding="utf-8"))
    data = step8_metrics["data"]
    assert (len(sets), int((link >= 0).sum()), dropped) == (data["regions"], data["linked_items"], data["dropped_regions"])
    path = BENCH_DIR / "attention_masking_metrics.json"
    metrics = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"encoders": {}}
    metrics["data"] = data
    for key in (ENCODERS if args.encoder == "all" else [args.encoder]):
        if not (step12.ATT_DIR / "models" / f"slake__{key}.pt").exists():
            print(f"{key}: no attention heads yet")
            continue
        result = run_encoder(key, sets, link, named, device)
        result["checks"]["step8"] = check_against_step8(result["heads"]["mlp_standard"],
                                                        step8_metrics["encoders"][key]["multimodal"])
        print(f"{key:11s} MLP (standard) against step 8: {result['checks']['step8']}", flush=True)
        metrics["encoders"][key] = result
        metrics["encoders"] = {k: metrics["encoders"][k] for k in ENCODERS if k in metrics["encoders"]}
        path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        torch.cuda.empty_cache()
    write_summary(metrics)
    print("wrote", BENCH_DIR / "attention_masking_summary.md")


if __name__ == "__main__":
    main()
