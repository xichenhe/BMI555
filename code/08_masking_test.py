"""
Step 8. Grounding by masking, on the SLAKE test split.

Question asked here: does the answer depend on the image region that the question is about?

SLAKE gives a box for the organs and lesions in every image. A test question is "linked" to a region
when its question or its answer names something that has a box in that image, for example
"Does the picture contain liver?" on an image with a "Liver" box. For every linked question three
versions of the image are compared:

    original   the image as it is
    target     the named boxes are filled with the image's mean colour
    control    boxes of the same size are filled somewhere else (20 random placements in four
               independent blocks of five, not overlapping the named boxes, placed on the body rather
               than on the black background)

Robustness checks: the same test with a black and a mid-grey fill, with every block of control
placements alone, without the questions whose correct answer is "no", and for the liver alone.

A model whose answer rests on the named region should lose more of the correct answer under "target"
than under "control". The same masked images are also shown with the OTHER questions about the same
image (questions that do not name the region). If masking the liver hurt every question equally, the
model would only be reacting to a damaged image, not to the region the question is about.

The answer heads are the multimodal heads of step 7 (and the contrastive ones), trained again here with
the same settings and seeds; the script checks that they reproduce the stored predictions of step 7.

Results:  results\\benchmark\\masking_metrics.json, masking_summary.md, masking_examples\\

Run from the FinalProject folder (after step 7 has finished the SLAKE cells):
    .venv\\Scripts\\python.exe code\\08_masking_test.py
"""
import importlib.util
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import BENCH_DIR, ENCODERS, SLAKE_DIR, Encoder, use_project_hf_cache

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


bench = load_module("07_run_benchmark.py", "step7")     # load_cell, CELL_DIR, CONTRASTIVE_LAMBDA
exp = bench.exp                                         # the training code of step 2

N_CONTROL = 5            # random control placements per target in one block
N_BLOCKS = 4             # independent blocks of control placements (block b uses the seed MASK_SEED + b)
N_RETRY = 20             # blocks after the first try this often to place the boxes of a region
FILLS = {"mean colour": None, "black": 0, "mid-grey": 128}      # the first fill is the main analysis
PATCH_SHARE = {16: (16 / 224) ** 2, 32: (32 / 224) ** 2}   # share of a 224-pixel input that one patch covers
N_TRIES = 300            # attempts to place one control box
FOREGROUND = 20          # gray level above which a pixel counts as "not black"
MATCH = 0.8              # a control box needs at least this fraction of the target's non-black share
MASK_SEED = 0


# ---------------------------------------------------------------------------------------------
# Which region does a question name?
# ---------------------------------------------------------------------------------------------
def load_boxes(img_name):
    """Boxes of one image as (label, x, y, w, h); SLAKE stores [x, y, width, height] in pixels."""
    path = SLAKE_DIR / "imgs" / Path(img_name).parent / "detection.json"
    if not path.exists():
        return []
    return [(label, *box) for entry in json.loads(path.read_text(encoding="utf-8")) for label, box in entry.items()]


def named_labels(text, labels):
    """Labels (from this image's boxes) that the text names.

    Full names are matched first, longest first ("liver cancer" before "liver"). "Left kidney" and
    "right kidney" are also matched by "kidney" or "kidneys" when no side is given.
    """
    found, text = set(), f" {text} "
    for label in sorted(labels, key=len, reverse=True):
        pattern = r"\b" + re.escape(label.lower()) + r"s?\b"
        if re.search(pattern, text):
            found.add(label)
            text = re.sub(pattern, " # ", text)
    for label in labels:
        core = re.sub(r"^(left|right) ", "", label.lower())
        if core != label.lower() and re.search(r"(?<!left )(?<!right )\b" + re.escape(core) + r"s?\b", text):
            found.add(label)
    return found


# ---------------------------------------------------------------------------------------------
# Masked images
# ---------------------------------------------------------------------------------------------
def clip_box(box, width, height):
    x, y, w, h = box
    x0, y0 = int(max(0, round(x))), int(max(0, round(y)))
    x1, y1 = int(min(width, round(x + w))), int(min(height, round(y + h)))
    return x0, y0, x1, y1


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def fill(pixels, boxes, value=None):
    """Cover the boxes with one colour: the mean colour of the image (value=None) or a grey level."""
    out = pixels.copy()
    colour = pixels.reshape(-1, 3).mean(0).round().astype(np.uint8) if value is None else np.uint8(value)
    for x0, y0, x1, y1 in boxes:
        out[y0:y1, x0:x1] = colour
    return out


def place_controls(pixels, target_boxes, rng):
    """One control placement: for every target box a box of the same size elsewhere.

    Returns (boxes, relaxed) or (None, False) if a box cannot be placed without touching the target.
    A control box must hold at least MATCH times the target box's share of non-black pixels, so that it
    lies on the body and not on the empty background. relaxed = no such place was found in N_TRIES
    attempts for at least one box, and the place with the most non-black pixels was used instead.
    """
    height, width = pixels.shape[:2]
    foreground = pixels.max(2) > FOREGROUND
    placed, relaxed = [], False
    for tx0, ty0, tx1, ty1 in target_boxes:
        w, h = tx1 - tx0, ty1 - ty0
        need = MATCH * foreground[ty0:ty1, tx0:tx1].mean()
        best, best_share, chosen = None, -1.0, None
        for _ in range(N_TRIES):
            x0, y0 = int(rng.integers(0, width - w + 1)), int(rng.integers(0, height - h + 1))
            box = (x0, y0, x0 + w, y0 + h)
            if any(overlaps(box, t) for t in target_boxes) or any(overlaps(box, p) for p in placed):
                continue
            share = foreground[y0:y0 + h, x0:x0 + w].mean()
            if share >= need:
                chosen = box
                break
            if share > best_share:
                best, best_share = box, share
        if chosen is None:
            if best is None:
                return None, False
            chosen, relaxed = best, True
        placed.append(chosen)
    return placed, relaxed


def build_variants(rows):
    """Masked images for every (image, named region) of the test split.

    Returns
      sets    : list of dicts, one per (image, set of named labels), with the masked images
      link    : link[i] = index into sets for the region named by test item i, or -1
      named   : named[i] = set of labels named by test item i (may be empty)
    """
    rngs = [np.random.default_rng(MASK_SEED + b) for b in range(N_BLOCKS)]     # one random stream per block
    sets, index, link, named, dropped = [], {}, [], [], 0
    for r in rows:
        boxes = load_boxes(r["img_name"])
        labels = sorted({b[0] for b in boxes})
        hit = named_labels(r["question"], labels) | named_labels(r["answer"], labels)
        named.append(hit)
        if not hit:
            link.append(-1)
            continue
        key = (r["img_name"], tuple(sorted(hit)))
        if key not in index:
            pixels = np.array(Image.open(SLAKE_DIR / "imgs" / r["img_name"]).convert("RGB"))
            height, width = pixels.shape[:2]
            target = [clip_box(b[1:], width, height) for b in boxes if b[0] in hit]
            target = [b for b in target if b[2] > b[0] and b[3] > b[1]]
            # Every block draws its own N_CONTROL placements. A region is left out if one of its placements
            # fails in the first block. Later blocks try a failed placement again, up to N_RETRY times, and
            # leave the region out only if every try fails (this does not happen with the current data).
            controls, relaxed, fits = [], 0, bool(target)
            for b, rng in enumerate(rngs):
                if not fits:
                    break
                for _ in range(N_CONTROL):
                    placed, was_relaxed = place_controls(pixels, target, rng)
                    tries = 1
                    while placed is None and b > 0 and tries < N_RETRY:
                        placed, was_relaxed = place_controls(pixels, target, rng)
                        tries += 1
                    if placed is None:
                        fits = False
                        break
                    controls.append(placed)
                    relaxed += was_relaxed
            if not fits:
                index[key] = -1                     # no room for a control of the same size
                dropped += 1
            else:
                fg = pixels.max(2) > FOREGROUND
                grey = pixels.mean(2)

                def covered(boxes):
                    area = np.zeros((height, width), bool)
                    for x0, y0, x1, y1 in boxes:
                        area[y0:y1, x0:x1] = True
                    return area

                area = covered(target)
                control_areas = [covered(c) for c in controls]
                image_mean = pixels.reshape(-1, 3).mean(0)

                def change(where, value):
                    """Mean absolute change of the pixel values when this area is filled."""
                    colour = image_mean if value is None else float(value)
                    return float(np.abs(pixels[where].astype(np.float64) - colour).mean())

                other_boxes = [clip_box(b[1:], width, height) for b in boxes if b[0] not in hit]
                index[key] = len(sets)
                sets.append({
                    "img_name": r["img_name"], "labels": sorted(hit), "pixels": pixels,
                    "target_boxes": target, "control_boxes": controls, "relaxed_controls": relaxed,
                    "area_share": float(area.mean()),
                    "target_foreground": float(np.mean([fg[y0:y1, x0:x1].mean() for x0, y0, x1, y1 in target])),
                    "control_foreground": float(np.mean([fg[y0:y1, x0:x1].mean()
                                                         for c in controls for x0, y0, x1, y1 in c])),
                    # named boxes may overlap each other, control boxes never do: the controls then cover more
                    "control_area_ratio": float(np.mean([c.sum() for c in control_areas]) / area.sum()),
                    "target_grey": float(grey[area].mean()),
                    "control_grey": float(np.mean([grey[c].mean() for c in control_areas])),
                    "pixel_change": {name: {"target": change(area, value),
                                            "control": float(np.mean([change(c, value) for c in control_areas]))}
                                     for name, value in FILLS.items()},
                    # control placements that touch the box of another organ or lesion of the same image
                    "controls_on_other_box": int(sum(any(overlaps(box, o) for box in c for o in other_boxes)
                                                     for c in controls)),
                })
        link.append(index[key])
    return sets, np.array(link), named, dropped


# ---------------------------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------------------------
def boot_means(arrays, clusters, w_seed=0, v_seed=1):
    """Bootstrap means of several per-item arrays [seeds, items] (NaN = item not in this analysis).

    Test images and training seeds are resampled; all arrays share the same draws, so differences
    between them are paired. Returns an array [resamples, len(arrays)].
    """
    _, inv = np.unique(clusters, return_inverse=True)
    n_img, n_seeds = inv.max() + 1, arrays[0].shape[0]
    w = np.random.default_rng(w_seed).multinomial(n_img, np.full(n_img, 1.0 / n_img), size=exp.N_BOOT)
    v = np.random.default_rng(v_seed).multinomial(n_seeds, np.full(n_seeds, 1.0 / n_seeds), size=exp.N_BOOT) / n_seeds
    out = []
    for a in arrays:
        ok = ~np.isnan(a[0])
        sums = np.stack([np.bincount(inv[ok], weights=row[ok], minlength=n_img) for row in a])
        counts = np.bincount(inv[ok], minlength=n_img)
        out.append(((v @ sums) * w).sum(1) / np.maximum(w @ counts, 1e-9))
    return np.stack(out, 1)


def interval(values):
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def stat(a):
    """Mean ± SD over seeds of the per-seed mean over the items that are in the analysis."""
    return exp.mean_sd(np.nanmean(a, axis=1))


# ---------------------------------------------------------------------------------------------
# One encoder
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def probabilities(model, x):
    model.eval()
    return torch.cat([F.softmax(model(x[i:i + 8192])[0], dim=1) for i in range(0, len(x), 8192)])


def run_encoder(key, sets, link, named, device):
    cell = json.loads((bench.CELL_DIR / f"slake__{key}.json").read_text(encoding="utf-8"))
    stored = np.load(bench.CELL_DIR / f"slake__{key}.npz")
    IMG, QST, data, vocab = bench.load_cell("slake", key, device)
    te = data["test"]
    y, img, q = te["y"], te["img"], te["q"]
    rows = te["rows"]
    n_items, n_seeds = len(rows), cell["settings"]["n_seeds"]
    clusters = img.cpu().numpy()
    in_vocab = (y < len(vocab)).cpu().numpy()

    # ---- embed the masked images: per set and fill, 1 target version + all control versions ----
    n_versions = 1 + N_CONTROL * N_BLOCKS
    encoder = Encoder(key, device)
    V = []
    for s in sets:
        pictures = []
        for value in FILLS.values():
            pictures.append(Image.fromarray(fill(s["pixels"], s["target_boxes"], value)))
            pictures += [Image.fromarray(fill(s["pixels"], c, value)) for c in s["control_boxes"]]
        V.append(torch.tensor(encoder.images(pictures)))
    V = F.normalize(torch.stack(V), dim=2).to(device).view(len(sets), len(FILLS), n_versions, -1)
    del encoder
    feats_row = {name: i for i, name in enumerate(np.load(bench.feature_file("slake", key))["image_names"].tolist())}
    original = IMG[torch.tensor([feats_row[s["img_name"]] for s in sets], device=device)]
    shift = 1 - (V * original[:, None, None]).sum(3)                # 1 - cosine to the original image
    embedding_shift = {"target": float(shift[:, 0, 0].mean()), "control": float(shift[:, 0, 1:].mean())}

    # ---- evaluation rows: every test question of an image x every masked region of that image ----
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
            elif not (named[i] & set(sets[t]["labels"])):       # the question does not name this region
                ev_item.append(i); ev_set.append(t); ev_linked.append(False)
    ev_item_t = torch.tensor(ev_item, device=device)
    ev_set_t = torch.tensor(ev_set, device=device)
    ev_item, ev_linked = np.array(ev_item), np.array(ev_linked)
    no_id = vocab.index("no")

    def per_item(values, mask):
        """Average an evaluation-row quantity over the rows of each test item (NaN if it has none)."""
        total = np.bincount(ev_item[mask], weights=values[mask].astype(float), minlength=n_items)
        count = np.bincount(ev_item[mask], minlength=n_items)
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)

    arms = {"multimodal": (0.0, None)}
    if "contrastive" in cell["arms"]:
        arms["contrastive"] = (bench.CONTRASTIVE_LAMBDA, exp.build_same_question_pairs(data["train"], device))
    net = cell["settings"]["networks"]["multimodal"]
    result, per_arm = {}, {}
    for arm, (lam, pairs) in arms.items():
        keep = defaultdict(list)     # p = probability of the correct answer, c = correct, ch = answer changed,
        agreement = []               # no = says "no"; 0 = original, T = region masked, C = control masked
        for seed in range(n_seeds):
            model, _, _ = exp.train_model("both", net, seed, IMG, QST, data, len(vocab), lam, pairs)
            test_pred = exp.predict(model, exp.make_inputs("both", IMG[img], QST[q])).cpu().numpy()
            agreement.append(float((test_pred == stored[f"test_pred__{arm}"][seed]).mean()))
            yq, qq = y[ev_item_t], QST[q[ev_item_t]]
            p_original = probabilities(model, torch.cat([IMG[img[ev_item_t]], qq], 1))
            pred0 = p_original.argmax(1)
            keep["p0"].append(p_original.gather(1, yq[:, None]).squeeze(1).cpu().numpy())
            keep["c0"].append((pred0 == yq).float().cpu().numpy())
            keep["no0"].append((pred0 == no_id).float().cpu().numpy())
            for f in range(len(FILLS)):         # version 0 = region masked, versions 1.. = control placements
                probs = [probabilities(model, torch.cat([V[ev_set_t, f, k], qq], 1)) for k in range(n_versions)]
                p_true = torch.stack([p.gather(1, yq[:, None]).squeeze(1) for p in probs], 1).cpu().numpy()
                pred = torch.stack([p.argmax(1) for p in probs], 1)
                right = (pred == yq[:, None]).float().cpu().numpy()
                keep[f"pT{f}"].append(p_true[:, 0]); keep[f"pC{f}"].append(p_true[:, 1:].mean(1))
                keep[f"cT{f}"].append(right[:, 0]); keep[f"cC{f}"].append(right[:, 1:].mean(1))
                if f == 0:                      # the main fill: also answer changes, "no" answers, single blocks
                    changed = (pred != pred0[:, None]).float().cpu().numpy()
                    says_no = (pred == no_id).float().cpu().numpy()
                    keep["chT"].append(changed[:, 0]); keep["chC"].append(changed[:, 1:].mean(1))
                    keep["noT"].append(says_no[:, 0]); keep["noC"].append(says_no[:, 1:].mean(1))
                    for b in range(N_BLOCKS):
                        keep[f"pCb{b}"].append(p_true[:, 1 + b * N_CONTROL:1 + (b + 1) * N_CONTROL].mean(1))
        keep = {k: np.stack(v) for k, v in keep.items()}             # [seeds, evaluation rows]

        linked, other = ev_linked, ~ev_linked
        item = lambda name, mask: np.stack([per_item(row, mask) for row in keep[name]])     # [seeds, items]
        L = {name: item(name, linked) for name in keep}              # questions that name the masked region
        O = {name: item(name, other) for name in keep}               # other questions about the same image
        dropT, dropC = L["p0"] - L["pT0"], L["p0"] - L["pC0"]
        odropT, odropC = O["p0"] - O["pT0"], O["p0"] - O["pC0"]
        boot = boot_means([dropT, dropC, L["chT"], L["chC"], L["cT0"], L["cC0"], odropT, odropC], clusters)

        def gap_and_specificity(dT, dC, oT, oC, extra=()):
            """Gap for the questions that name the region, and the same minus the gap of the other questions."""
            b = boot_means([dT, dC, oT, oC, *extra], clusters)
            out = {"drop_target": stat(dT), "drop_control": stat(dC), "gap": stat(dT - dC),
                   "gap_ci95": interval(b[:, 0] - b[:, 1]), "gap_other_questions": stat(oT - oC),
                   "specificity": {"value": float(np.nanmean(dT - dC) - np.nanmean(oT - oC)),
                                   "ci95": interval((b[:, 0] - b[:, 1]) - (b[:, 2] - b[:, 3]))}}
            return out, b

        by_fill = {}
        for f, fill_name in enumerate(FILLS):
            entry, b = gap_and_specificity(L["p0"] - L[f"pT{f}"], L["p0"] - L[f"pC{f}"], O["p0"] - O[f"pT{f}"],
                                           O["p0"] - O[f"pC{f}"], extra=(L[f"cT{f}"], L[f"cC{f}"]))
            by_fill[fill_name] = {**entry, "acc_target": stat(L[f"cT{f}"]), "acc_control": stat(L[f"cC{f}"]),
                                  "acc_gap_ci95": interval(b[:, 5] - b[:, 4]),
                                  "embedding_shift": {"target": float(shift[:, f, 0].mean()),
                                                      "control": float(shift[:, f, 1:].mean())}}
        by_block = [gap_and_specificity(dropT, L["p0"] - L[f"pCb{b}"], odropT, O["p0"] - O[f"pCb{b}"])[0]
                    for b in range(N_BLOCKS)]
        via_q = np.array([link[i] >= 0 and bool(named_labels(rows[i]["question"], sets[link[i]]["labels"]))
                          for i in range(n_items)])
        # "does the picture contain X?" with the answer yes, and X is the masked region
        presence = np.array([link[i] >= 0 and rows[i]["content_type"] == "Organ" and rows[i]["answer"] == "yes"
                             and rows[i]["answer_type"] == "CLOSED" for i in range(n_items)])
        has = ~np.isnan(L["p0"][0])

        def subset(mask):
            m = np.where(mask & has, 1.0, np.nan)[None]
            b = boot_means([dropT * m, dropC * m, L["chT"] * m, L["chC"] * m], clusters)
            return {"n_items": int((mask & has).sum()), "n_images": int(len(np.unique(clusters[mask & has]))),
                    "drop_target": stat(dropT * m), "drop_control": stat(dropC * m),
                    "gap": stat((dropT - dropC) * m), "gap_ci95": interval(b[:, 0] - b[:, 1]),
                    "changed_target": stat(L["chT"] * m), "changed_control": stat(L["chC"] * m),
                    "changed_gap_ci95": interval(b[:, 2] - b[:, 3])}

        answer_no = np.array([r["answer"] == "no" for r in rows])    # covering a region cannot make "no" wrong
        liver = np.array([link[i] >= 0 and sets[link[i]]["labels"] == ["Liver"] for i in range(n_items)])
        # larger and smaller masked regions (split at the median area of the linked questions)
        area = np.array([sets[link[i]]["area_share"] if link[i] >= 0 else np.nan for i in range(n_items)])
        large = area >= np.nanmedian(area[has])

        pm = np.where(presence & has, 1.0, np.nan)[None]
        pb = boot_means([L["noT"] * pm, L["noC"] * pm], clusters) if (presence & has).any() else None
        result[arm] = {
            "agreement_with_step_7_predictions": float(np.mean(agreement)),
            "linked": {
                "n_items": int(has.sum()), "n_images": int(len(np.unique(clusters[has]))),
                "p_true_original": stat(L["p0"]), "p_true_target": stat(L["pT0"]), "p_true_control": stat(L["pC0"]),
                "acc_original": stat(L["c0"]), "acc_target": stat(L["cT0"]), "acc_control": stat(L["cC0"]),
                "acc_gap_ci95": interval(boot[:, 5] - boot[:, 4]),
                **{k: v for k, v in subset(np.ones(n_items, bool)).items() if k not in ("n_items", "n_images")},
            },
            "linked_by_question": subset(via_q), "linked_by_answer_only": subset(~via_q),
            "larger_regions": {**subset(large), "mean_area_share": float(np.nanmean(area[has & large]))},
            "smaller_regions": {**subset(~large), "mean_area_share": float(np.nanmean(area[has & ~large]))},
            "by_fill": by_fill, "by_control_block": by_block,
            "without_answer_no": subset(~answer_no), "liver": subset(liver), "other_regions": subset(~liver),
            "other_questions_same_image": {
                "n_items": int((~np.isnan(O["p0"][0])).sum()),
                "p_true_original": stat(O["p0"]), "drop_target": stat(odropT), "drop_control": stat(odropC),
                "gap": stat(odropT - odropC), "gap_ci95": interval(boot[:, 6] - boot[:, 7]),
            },
            # (target - control) for the questions that name the region, minus the same for the others
            "specificity": {"value": float(np.nanmean(dropT - dropC) - np.nanmean(odropT - odropC)),
                            "ci95": interval((boot[:, 0] - boot[:, 1]) - (boot[:, 6] - boot[:, 7]))},
            "presence_questions": None if pb is None else {
                "n_items": int((presence & has).sum()),
                "says_no_original": stat(L["no0"] * pm), "says_no_target": stat(L["noT"] * pm),
                "says_no_control": stat(L["noC"] * pm), "gap_ci95": interval(pb[:, 0] - pb[:, 1])},
        }
        per_arm[arm] = (dropT - dropC, clusters)
    if "contrastive" in per_arm:        # does the contrastive loss change the gap? (seeds drawn independently)
        a = boot_means([per_arm["contrastive"][0]], clusters, v_seed=2)[:, 0]
        b = boot_means([per_arm["multimodal"][0]], clusters, v_seed=1)[:, 0]
        result["contrastive_minus_multimodal_gap"] = {
            "value": float(np.nanmean(per_arm["contrastive"][0]) - np.nanmean(per_arm["multimodal"][0])),
            "ci95": interval(a - b)}
    result["embedding_shift"] = embedding_shift
    r = result["multimodal"]["linked"]
    print(f"{key:11s} linked items {r['n_items']}: drop target {100 * r['drop_target']['mean']:.1f}  "
          f"control {100 * r['drop_control']['mean']:.1f}  gap CI {[round(100 * v, 1) for v in r['gap_ci95']]}  "
          f"agreement {result['multimodal']['agreement_with_step_7_predictions']:.4f}", flush=True)
    return result


# ---------------------------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------------------------
def save_examples(sets, link, rows, n=6):
    """A few original / target / control triples as pictures, for the slides."""
    folder = BENCH_DIR / "masking_examples"
    folder.mkdir(parents=True, exist_ok=True)
    manifest, used = [], set()
    for i, r in enumerate(rows):
        t = link[i]
        if t < 0 or t in used or len(manifest) >= n or r["content_type"] != "Organ" or r["answer"] != "yes":
            continue
        used.add(t)
        s = sets[t]
        panels = [s["pixels"], fill(s["pixels"], s["target_boxes"]), fill(s["pixels"], s["control_boxes"][0])]
        side = 384
        strip = Image.new("RGB", (3 * side + 2 * 12, side), "white")
        for k, p in enumerate(panels):
            strip.paste(Image.fromarray(p).resize((side, side), Image.BICUBIC), (k * (side + 12), 0))
        name = f"example_{len(manifest) + 1}.png"
        strip.save(folder / name)
        manifest.append({"file": name, "image": s["img_name"], "question": r["question"], "answer": r["answer"],
                         "masked_region": s["labels"], "panels": ["original", "target masked", "control masked"]})
    (folder / "examples.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def pp(s):
    return f"{100 * s['mean']:.1f} ± {100 * s['sd']:.1f}"


def num(x, sign=False):
    """One decimal; a value that rounds to zero is written 0.0, never -0.0 or +0.0."""
    text = f"{x:+.1f}" if sign else f"{x:.1f}"
    return "0.0" if text in ("-0.0", "+0.0") else text


def ci(pair):
    return f"[{num(100 * pair[0])}, {num(100 * pair[1])}]"


def gci(r):
    """Gap in percentage points with its interval."""
    return f"{num(100 * r['gap']['mean'])} {ci(r['gap_ci95'])}"


def sci(r):
    """Specificity (gap of the questions that name the region minus gap of the other questions)."""
    return f"{num(100 * r['specificity']['value'], sign=True)} {ci(r['specificity']['ci95'])}"


def excludes_zero(pair):
    return pair[0] > 0 or pair[1] < 0


def write_summary(m):
    d = m["data"]
    res_all = m["encoders"]
    analysed = next(iter(res_all.values()))["multimodal"]["linked"]["n_items"]
    n_controls = N_CONTROL * N_BLOCKS
    L = ["# Grounding by masking (SLAKE test split)", "",
         f"{d['items_naming_a_boxed_region']} of {d['test_items']} test questions name a region that has a box in "
         f"their image. {d['items_naming_a_boxed_region'] - d['linked_items']} of them belong to the "
         f"{d['dropped_regions']} image-region combinations that were left out because a control box of the same "
         f"size did not fit, and {d['linked_items'] - analysed} has a correct answer outside the training "
         f"vocabulary, so {analysed} questions are analysed ({d['regions']} image-region combinations on "
         f"{d['images']} images). The masked boxes cover {100 * d['mean_area_share']:.1f}% of the image on average "
         f"(median {100 * d['median_area_share']:.1f}%); {d['regions_smaller_than_one_patch']['16']} of the "
         f"{d['regions']} regions are smaller than one 16 x 16 patch of the 224-pixel input, and "
         f"{d['regions_smaller_than_one_patch']['32']} are smaller than one 32 x 32 patch (the patch size of "
         "PubMedCLIP).",
         "",
         "Probability = the probability the answer head gives to the correct answer, in percent. Drop = original "
         "minus masked. Gap = drop when the named region is masked minus drop when a control region is masked. "
         "Values are mean ± SD over 10 seeds; intervals resample test images and seeds. Main analysis: the boxes "
         f"are filled with the mean colour of the image, and control = the average over {n_controls} random "
         "placements. Sections 7 and 8 show how far the result depends on these choices.", "",
         "## 1. Questions that name the masked region", "",
         "| Encoder | Model | Items | Probability original | Drop: region masked | Drop: control masked | Gap (95% CI) | "
         "Answer changes: region | Answer changes: control | Change gap 95% CI |", "|---|---|---|---|---|---|---|---|---|---|"]
    names = {"multimodal": "Multimodal", "contrastive": "Multimodal + contrastive"}
    for key, res in res_all.items():
        for arm in names:
            if arm in res:
                r = res[arm]["linked"]
                L.append(f"| {ENCODERS[key]['label']} | {names[arm]} | {r['n_items']} | {pp(r['p_true_original'])} | "
                         f"{pp(r['drop_target'])} | {pp(r['drop_control'])} | {pp(r['gap'])} {ci(r['gap_ci95'])} | "
                         f"{pp(r['changed_target'])} | {pp(r['changed_control'])} | {ci(r['changed_gap_ci95'])} |")
    L += ["", "Accuracy on the same questions (multimodal):", "",
          "| Encoder | Original | Region masked | Control masked | Control - region, 95% CI |", "|---|---|---|---|---|"]
    for key, res in res_all.items():
        r = res["multimodal"]["linked"]
        L.append(f"| {ENCODERS[key]['label']} | {pp(r['acc_original'])} | {pp(r['acc_target'])} | "
                 f"{pp(r['acc_control'])} | {ci(r['acc_gap_ci95'])} |")
    L += ["", "## 2. Is the effect specific to the question? (multimodal)", "",
          "The same masked images, shown with the other questions about the same image.", "",
          "| Encoder | Gap, questions that name the region | Other questions (n) | Gap, other questions (95% CI) | "
          "Difference (95% CI) |", "|---|---|---|---|---|"]
    for key, res in res_all.items():
        r, o, s = res["multimodal"]["linked"], res["multimodal"]["other_questions_same_image"], res["multimodal"]["specificity"]
        L.append(f"| {ENCODERS[key]['label']} | {pp(r['gap'])} | {o['n_items']} | {pp(o['gap'])} {ci(o['gap_ci95'])} | "
                 f"{100 * s['value']:+.1f} {ci(s['ci95'])} |")
    L += ["", "## 3. \"Does the picture contain X?\" (correct answer yes, X is the masked region; multimodal)", "",
          "| Encoder | Items | Says no: original | Says no: X masked | Says no: control masked | Difference 95% CI |",
          "|---|---|---|---|---|---|"]
    for key, res in res_all.items():
        p = res["multimodal"]["presence_questions"]
        if p:
            L.append(f"| {ENCODERS[key]['label']} | {p['n_items']} | {pp(p['says_no_original'])} | "
                     f"{pp(p['says_no_target'])} | {pp(p['says_no_control'])} | {ci(p['gap_ci95'])} |")
    L += ["", "## 4. Where the region is named (multimodal gap)", "",
          "| Encoder | Named in the question (n) | Gap (95% CI) | Named only in the answer (n) | Gap (95% CI) |",
          "|---|---|---|---|---|"]
    for key, res in res_all.items():
        a, b = res["multimodal"]["linked_by_question"], res["multimodal"]["linked_by_answer_only"]
        L.append(f"| {ENCODERS[key]['label']} | {a['n_items']} | {pp(a['gap'])} {ci(a['gap_ci95'])} | {b['n_items']} | "
                 f"{pp(b['gap'])} {ci(b['gap_ci95'])} |")
    L += ["", "## 5. Does the size of the masked region matter? (multimodal gap)", "",
          "| Encoder | Larger regions (n, mean share of the image) | Gap (95% CI) | Smaller regions (n, mean share) | "
          "Gap (95% CI) |", "|---|---|---|---|---|"]
    for key, res in res_all.items():
        a, b = res["multimodal"]["larger_regions"], res["multimodal"]["smaller_regions"]
        L.append(f"| {ENCODERS[key]['label']} | {a['n_items']}, {100 * a['mean_area_share']:.1f}% | {pp(a['gap'])} "
                 f"{ci(a['gap_ci95'])} | {b['n_items']}, {100 * b['mean_area_share']:.1f}% | {pp(b['gap'])} "
                 f"{ci(b['gap_ci95'])} |")
    L += ["", "## 6. Checks", "",
          "| Encoder | Contrastive gap minus multimodal gap (95% CI) | Retrained heads identical to step 7 | "
          + " | ".join(f"Image embedding moved, {name} fill: region / control" for name in FILLS) + " |",
          "|---|---|---|" + "---|" * len(FILLS)]
    for key, res in res_all.items():
        c = res.get("contrastive_minus_multimodal_gap")
        change = "n/a" if c is None else f"{100 * c['value']:+.1f} {ci(c['ci95'])}"
        moved = [res["multimodal"]["by_fill"][name]["embedding_shift"] for name in FILLS]
        L.append(f"| {ENCODERS[key]['label']} | {change} | "
                 f"{100 * res['multimodal']['agreement_with_step_7_predictions']:.2f}% | "
                 + " | ".join(f"{x['target']:.3f} / {x['control']:.3f}" for x in moved) + " |")
    L += ["", "Image embedding moved = 1 - cosine similarity between the masked and the original image.", "",
          f"Share of non-black pixels: {100 * d['target_foreground']:.0f}% in the named boxes, "
          f"{100 * d['control_foreground']:.0f}% in the control boxes. Control placements for which the non-black rule "
          f"was dropped: {d['relaxed_controls']} of {d['regions'] * n_controls}."]

    L += ["", "## 7. How robust is the gap? (multimodal)", "",
          "What the boxes are filled with. The same control placements are used for every fill.", "",
          "| Encoder | " + " | ".join(f"Gap, {name} fill" for name in FILLS) + " | "
          + " | ".join(f"Difference to other questions, {name} fill" for name in FILLS) + " |",
          "|---|" + "---|" * (2 * len(FILLS))]
    for key, res in res_all.items():
        f = res["multimodal"]["by_fill"]
        L.append(f"| {ENCODERS[key]['label']} | " + " | ".join(gci(f[name]) for name in FILLS) + " | "
                 + " | ".join(sci(f[name]) for name in FILLS) + " |")
    L += ["", "Accuracy on the questions that name the region, region masked / control masked "
          "(95% CI of control minus region):", "",
          "| Encoder | " + " | ".join(f"{name} fill" for name in FILLS) + " |", "|---|" + "---|" * len(FILLS)]
    for key, res in res_all.items():
        f = res["multimodal"]["by_fill"]
        L.append(f"| {ENCODERS[key]['label']} | " + " | ".join(
            f"{100 * f[name]['acc_target']['mean']:.1f} / {100 * f[name]['acc_control']['mean']:.1f} "
            f"{ci(f[name]['acc_gap_ci95'])}" for name in FILLS) + " |")
    L += ["", f"Where the control boxes are put. The {n_controls} control placements are {N_BLOCKS} independent "
          f"blocks of {N_CONTROL}. Gap with each block alone (mean-colour fill):", "",
          "| Encoder | " + " | ".join(f"Block {b + 1}" for b in range(N_BLOCKS)) + " |",
          "|---|" + "---|" * N_BLOCKS]
    for key, res in res_all.items():
        L.append(f"| {ENCODERS[key]['label']} | " + " | ".join(gci(b) for b in res["multimodal"]["by_control_block"]) + " |")
    L += ["", "Difference to the other questions with each block alone:", "",
          "| Encoder | " + " | ".join(f"Block {b + 1}" for b in range(N_BLOCKS)) + " |",
          "|---|" + "---|" * N_BLOCKS]
    for key, res in res_all.items():
        L.append(f"| {ENCODERS[key]['label']} | " + " | ".join(sci(b) for b in res["multimodal"]["by_control_block"]) + " |")
    L += ["", "Parts of the questions (mean-colour fill). Covering a region cannot make the answer \"no\" wrong, so "
          "the first column leaves those questions out. The liver is by far the most frequent region, but its "
          "questions come from few images. n = questions / images.", "",
          "| Encoder | Without questions whose answer is no (n) | Gap (95% CI) | Liver (n) | Gap (95% CI) | "
          "All other regions (n) | Gap (95% CI) |", "|---|---|---|---|---|---|---|"]
    for key, res in res_all.items():
        r = res["multimodal"]
        L.append(f"| {ENCODERS[key]['label']} | " + " | ".join(
            f"{r[k]['n_items']} / {r[k]['n_images']} | {gci(r[k])}"
            for k in ("without_answer_no", "liver", "other_regions")) + " |")
    L += ["", "In how many of these checks does the 95% interval exclude 0?", "",
          f"| Encoder | Gap: fills (of {len(FILLS)}) | Gap: control blocks (of {N_BLOCKS}) | Difference to other "
          f"questions: fills (of {len(FILLS)}) | Difference to other questions: control blocks (of {N_BLOCKS}) | "
          f"Accuracy, control minus region: fills (of {len(FILLS)}) |", "|---|---|---|---|---|---|"]
    for key, res in res_all.items():
        r = res["multimodal"]
        fills, blocks = list(r["by_fill"].values()), r["by_control_block"]
        L.append(f"| {ENCODERS[key]['label']} | {sum(excludes_zero(x['gap_ci95']) for x in fills)} | "
                 f"{sum(excludes_zero(x['gap_ci95']) for x in blocks)} | "
                 f"{sum(excludes_zero(x['specificity']['ci95']) for x in fills)} | "
                 f"{sum(excludes_zero(x['specificity']['ci95']) for x in blocks)} | "
                 f"{sum(excludes_zero(x['acc_gap_ci95']) for x in fills)} |")
    L += ["", "An interval that ends within about 0.1 of zero can fall on the other side with a different bootstrap "
          "seed, so a count can differ by one (several intervals of SigLIP 2 are that close)."]

    acc_t = [100 * r["multimodal"]["linked"]["acc_target"]["mean"] for r in res_all.values()]
    acc_0 = [100 * r["multimodal"]["linked"]["acc_original"]["mean"] for r in res_all.values()]
    L += ["", "## 8. Limits of this test", "",
          f"- The effects are small. With the named region covered, the heads still answer {min(acc_t):.0f} to "
          f"{max(acc_t):.0f}% of these questions correctly ({min(acc_0):.0f} to {max(acc_0):.0f}% on the original "
          "images).",
          f"- Named and control boxes are not alike in brightness (mean grey level {d['target_grey']:.0f} of 255 in "
          f"the named boxes, {d['control_grey']:.0f} in the control boxes), so a fill does not change both by the "
          "same amount. Mean absolute change of the pixel values, named / control boxes: "
          + "; ".join(f"{name} fill {d['pixel_change'][name]['target']:.0f} / {d['pixel_change'][name]['control']:.0f}"
                      for name in FILLS)
          + ". A gap that shows only under the fill that changes the named boxes most, compared with the control "
          "boxes, can come from this difference and not from what the region shows. Encoders whose gap interval "
          "excludes 0: "
          + "; ".join(f"{name} fill: " + (", ".join(
              ENCODERS[k]["label"] for k, r in res_all.items()
              if excludes_zero(r["multimodal"]["by_fill"][name]["gap_ci95"])) or "none") for name in FILLS) + ".",
          f"- {d['controls_on_other_box']} of the {d['regions'] * n_controls} control placements "
          f"({100 * d['controls_on_other_box'] / (d['regions'] * n_controls):.0f}%) touch the box of another organ or "
          "lesion in the same image. A control region is therefore not empty tissue: covering it can remove "
          "something else a question is about.",
          f"- In {d['regions_with_overlapping_boxes']} of {d['regions']} image-region combinations the named boxes "
          "overlap each other, while control boxes never overlap. The control boxes then cover more of the image "
          f"(on average over all combinations {d['control_area_ratio']:.2f} times the named area). This works "
          "against finding a gap.",
          "- The linking rule only finds questions that use the name of a box label. Questions about a boxed "
          "region that do not name it (for example \"where is the abnormality located?\") count as other "
          "questions, which makes the difference to the other questions smaller than it should be.",
          "- The control placements are fixed random draws. The intervals do not include that randomness; the "
          "four blocks in section 7 show how much it matters.",
          "- Many intervals are shown (4 encoders, 2 heads, several analyses). One interval that just excludes 0 "
          "is weak evidence; a result counts here only if it holds across the fills and blocks of section 7.",
          "- Each image is one pooled embedding. The test shows what that embedding and the answer head pick up "
          "from a region, not where a model with spatial attention would look."]
    (BENCH_DIR / "masking_summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.use_deterministic_algorithms(True, warn_only=True)
    rows = bench.load_rows("slake")["test"]
    sets, link, named, dropped = build_variants(rows)
    area = np.array([s["area_share"] for s in sets])
    ratio = np.array([s["control_area_ratio"] for s in sets])
    metrics = {
        "data": {"test_items": len(rows), "items_naming_a_boxed_region": int(sum(bool(h) for h in named)),
                 "linked_items": int((link >= 0).sum()), "regions": len(sets),
                 "images": len({s["img_name"] for s in sets}), "dropped_regions": dropped,
                 "mean_area_share": float(area.mean()), "median_area_share": float(np.median(area)),
                 "regions_smaller_than_one_patch": {str(k): int((area < v).sum()) for k, v in PATCH_SHARE.items()},
                 "pixel_change": {name: {part: float(np.mean([s["pixel_change"][name][part] for s in sets]))
                                         for part in ("target", "control")} for name in FILLS},
                 "controls_on_other_box": int(sum(s["controls_on_other_box"] for s in sets)),
                 "regions_with_overlapping_boxes": int((ratio > 1.001).sum()),
                 "control_area_ratio": float(ratio.mean()),
                 "target_grey": float(np.mean([s["target_grey"] for s in sets])),
                 "control_grey": float(np.mean([s["control_grey"] for s in sets])),
                 "target_foreground": float(np.mean([s["target_foreground"] for s in sets])),
                 "control_foreground": float(np.mean([s["control_foreground"] for s in sets])),
                 "relaxed_controls": int(sum(s["relaxed_controls"] for s in sets))},
        "settings": {"n_control_per_block": N_CONTROL, "n_blocks": N_BLOCKS, "n_tries": N_TRIES,
                     "foreground_threshold": FOREGROUND, "foreground_match": MATCH, "mask_seed": MASK_SEED,
                     "fills": list(FILLS), "main_fill": next(iter(FILLS)), "n_boot": exp.N_BOOT},
        "encoders": {},
    }
    print(metrics["data"])
    save_examples(sets, link, rows)
    for key in ENCODERS:
        if (bench.CELL_DIR / f"slake__{key}.json").exists():
            metrics["encoders"][key] = run_encoder(key, sets, link, named, device)
            torch.cuda.empty_cache()
    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    (BENCH_DIR / "masking_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_summary(metrics)
    print("wrote", BENCH_DIR / "masking_summary.md")


if __name__ == "__main__":
    main()
