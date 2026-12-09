"""
Content of the final presentation: slide texts, tables, figure placements and speaker notes.

Every number on a slide or in the notes is read here from the result files (results\\summary files are the
human-readable copies of the same numbers) and formatted into the text, so the deck cannot drift from the
results. Writes presentation\\deck_spec.json, which build_deck.ps1 turns into the .pptx through PowerPoint.

Reads only; nothing in code\\, results\\, features\\ or datasets\\ is changed.

    python presentation\\build_content.py            (from the FinalProject folder)
"""
import csv
import json
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BENCH = ROOT / "results" / "benchmark"
PRES = ROOT / "results" / "presentation"
FIG = HERE / "figures"


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


AH = load(BENCH / "attention_head_metrics.json")["cells"]          # all heads, long schedule
BM = load(BENCH / "benchmark_metrics.json")
STD, LONG = BM["cells"], BM["cells_longer_training"]
M1 = load(ROOT / "results" / "metrics.json")                       # first experiments (SLAKE, BiomedCLIP)
AM = load(BENCH / "attention_masking_metrics.json")
ERRORS = list(csv.DictReader((PRES / "error_categories.csv").open(encoding="utf-8")))
ERRORS_4 = PRES / "error_categories_4.csv"            # the same rows plus VQA-Med 2019 (written 2026-12-09)
if ERRORS_4.exists():
    _three = ERRORS
    ERRORS = list(csv.DictReader(ERRORS_4.open(encoding="utf-8")))
    assert all(row in ERRORS for row in _three), "error_categories_4.csv changed an earlier number"

ENC = ("biomedclip", "pubmedclip", "clip", "siglip2")
ENC_NAME = {"biomedclip": "BiomedCLIP", "pubmedclip": "PubMedCLIP", "clip": "CLIP", "siglip2": "SigLIP 2"}
MINUS = "−"


# ------------------------------------------------------------------------------------------------
# Lookups
# ------------------------------------------------------------------------------------------------
def acc(dataset, encoder, head, group="all"):
    return 100 * AH[f"{dataset}__{encoder}"]["groups"][group]["acc"][head]["mean"]


def gain(dataset, encoder, head="mlp", group="all"):
    d = AH[f"{dataset}__{encoder}"]["groups"][group]["gain_from_image"][head]
    return 100 * d["diff"], 100 * d["ci95"][0], 100 * d["ci95"][1]


def diff(dataset, encoder, name, group="all"):
    d = AH[f"{dataset}__{encoder}"]["groups"][group][name]
    return 100 * d["diff"], 100 * d["ci95"][0], 100 * d["ci95"][1]


def f1(x):
    return f"{x:.1f}"


def sg(x):
    """Signed number with one decimal and a real minus sign."""
    s = f"{x:+.1f}"
    if s in ("+0.0", "-0.0"):
        return "0.0"
    return s.replace("-", MINUS)


def ci(lo, hi):
    return f"[{sg(lo).replace('+', '')}, {sg(hi).replace('+', '')}]"


def rng(values, signed=False):
    lo, hi = min(values), max(values)
    return f"{sg(lo)} to {sg(hi)}" if signed else f"{f1(lo)} to {f1(hi)}"


def whole(values):
    """Range in whole numbers for speech: '23 to 28'."""
    lo, hi = round(min(values)), round(max(values))
    return f"{lo}" if lo == hi else f"{lo} to {hi}"


def spoken(x):
    """'minus 0.8' / 'plus 0.8' for the notes."""
    return ("minus " if x < 0 else "plus ") + f"{abs(x):.1f}"


def includes_zero(lo, hi):
    return lo <= 0 <= hi


def err(encoder, dataset, category):
    for row in ERRORS:
        if row["encoder"] == encoder and row["dataset"] == dataset and row["category"].startswith(category) \
                and row["head"] == "mlp":
            return float(row["mean_percent"])
    raise KeyError((encoder, dataset, category))


# ------------------------------------------------------------------------------------------------
# Numbers used in the deck
# ------------------------------------------------------------------------------------------------
N = {}

# first experiments (standard schedule)
a1 = M1["arms"]
N["lookup"] = 100 * a1["question_prior_lookup"]["test_acc"]["mean"]
N["majority"] = 100 * a1["majority_answer"]["test_acc"]["mean"]
N["img_only"] = 100 * a1["image_only"]["test_acc"]["mean"]
N["img_only_sd"] = 100 * a1["image_only"]["test_acc"]["sd"]
N["q_only"] = 100 * a1["question_only"]["test_acc"]["mean"]
N["q_only_sd"] = 100 * a1["question_only"]["test_acc"]["sd"]
N["mm"] = 100 * a1["multimodal"]["test_acc"]["mean"]
N["mm_sd"] = 100 * a1["multimodal"]["test_acc"]["sd"]
N["con"] = 100 * a1["contrastive_lambda_0.1"]["test_acc"]["mean"]
N["con_sd"] = 100 * a1["contrastive_lambda_0.1"]["test_acc"]["sd"]
d = M1["differences"]["multimodal - question_only"]
N["gain1"], N["gain1_lo"], N["gain1_hi"] = 100 * d["accuracy_diff"], 100 * d["accuracy_diff_ci95"][0], 100 * d["accuracy_diff_ci95"][1]
d = M1["differences"]["contrastive_lambda_0.1 - multimodal"]
N["con_d"], N["con_lo"], N["con_hi"] = 100 * d["accuracy_diff"], 100 * d["accuracy_diff_ci95"][0], 100 * d["accuracy_diff_ci95"][1]
rep = a1["multimodal"]["replacement"]["same_modality"]
N["rep_orig"], N["rep_new"] = 100 * rep["acc_original"]["mean"], 100 * rep["acc_replaced"]["mean"]
N["rep_ceiling"] = 100 * M1["data"]["perfect_model_sensitivity_answer_known"]

# datasets
DATA = {k: STD[f"{k}__biomedclip"]["data"] for k in ("slake", "vqa_rad", "path_vqa")}
VM_CELL = BENCH / "cells_long" / "vqa_med__biomedclip.json"
if VM_CELL.exists():
    DATA["vqa_med"] = load(VM_CELL)["data"]
OFFICIAL = BM["prepared_datasets"]["vqa_rad_official"]


def seen_share(data):
    return 100 * (1 - data["test_answers_outside_vocabulary"] / data["n_questions"]["test"])


# benchmark, long schedule
for ds in ("slake", "vqa_rad", "path_vqa"):
    N[f"gain_{ds}"] = [gain(ds, e)[0] for e in ENC]
    N[f"mlp_{ds}"] = [acc(ds, e, "mlp") for e in ENC]
    N[f"q_{ds}"] = [acc(ds, e, "question_only") for e in ENC]
    N[f"att_d_{ds}"] = [diff(ds, e, "attention_minus_mlp")[0] for e in ENC]
assert all(includes_zero(*gain("vqa_rad", e)[1:]) for e in ENC), "a VQA-RAD gain interval excludes 0"
assert all(not includes_zero(*gain(ds, e)[1:]) for ds in ("slake", "path_vqa") for e in ENC)
vqa_rad_all = [acc("vqa_rad", e, h) for e in ENC for h in ("question_only", "linear", "mlp", "attention")]

N["lin_gain_yn"] = [gain("slake", e, "linear", "yes/no") for e in ENC]
N["mlp_gain_yn"] = [gain("slake", e, "mlp", "yes/no") for e in ENC]
assert all(includes_zero(lo, hi) for _, lo, hi in N["lin_gain_yn"]), "a linear yes/no gain excludes 0"
N["q_yn_slake"] = [acc("slake", e, "question_only", "yes/no") for e in ENC]
N["q_yn_path"] = [acc("path_vqa", e, "question_only", "yes/no") for e in ENC]
N["mlp_gain_yn_path"] = [gain("path_vqa", e, "mlp", "yes/no")[0] for e in ENC]
N["q_ot_slake"] = [acc("slake", e, "question_only", "other") for e in ENC]
N["mlp_ot_slake"] = [acc("slake", e, "mlp", "other") for e in ENC]
N["lin_ot_slake"] = [acc("slake", e, "linear", "other") for e in ENC]
N["q_ot_path"] = [acc("path_vqa", e, "question_only", "other") for e in ENC]
N["mlp_ot_path"] = [acc("path_vqa", e, "mlp", "other") for e in ENC]
N["ot_rad"] = [acc("vqa_rad", e, h, "other") for e in ENC for h in ("question_only", "linear", "mlp", "attention")]
N["yn_rad_mlp"] = [acc("vqa_rad", e, "mlp", "yes/no") for e in ENC]
N["yn_rad_q"] = [acc("vqa_rad", e, "question_only", "yes/no") for e in ENC]

att_slake = [diff("slake", e, "attention_minus_mlp") for e in ENC]
att_path = [diff("path_vqa", e, "attention_minus_mlp") for e in ENC]
att_rad = [diff("vqa_rad", e, "attention_minus_mlp") for e in ENC]
slake_zero = [ENC_NAME[e] for e, (_, lo, hi) in zip(ENC, att_slake) if includes_zero(lo, hi)]
assert slake_zero == ["CLIP"], slake_zero
assert all(not includes_zero(lo, hi) for _, lo, hi in att_path)
assert all(includes_zero(lo, hi) for _, lo, hi in att_rad)
hyb_mlp = [diff("slake", e, "hybrid_minus_mlp")[0] for e in ENC]
hyb_att = [diff("slake", e, "hybrid_minus_attention")[0] for e in ENC]

for _e in ENC:
    for _cells in (STD, LONG):
        _lo, _hi = _cells[f"slake__{_e}"]["differences"]["contrastive - multimodal"]["accuracy_diff_ci95"]
        assert _lo <= 0 <= _hi, (_e, _lo, _hi)

# nearest neighbour without training against the MLP head (long schedule)
nn_gap = [100 * LONG[f"slake__{e}"]["differences"]["multimodal - nearest_neighbour"]["accuracy_diff"] for e in ENC]

# VQA-RAD
rad = DATA["vqa_rad"]
N["rad_missing"] = rad["test_answers_outside_vocabulary"]
N["rad_test"] = rad["n_questions"]["test"]
N["rad_best"] = 100 * rad["best_possible_test_acc"]["training_answers_only"]
N["rad_seen_q"] = 100 * rad["test_questions_seen_in_train"]
N["slake_seen_q"] = 100 * DATA["slake"]["test_questions_seen_in_train"]
official_mm = [100 * LONG[f"vqa_rad_official__{e}"]["arms"]["multimodal"]["test_acc"]["mean"] for e in ENC]

# pair test (MLP head, long schedule)
pair = {ds: [100 * AH[f"{ds}__{e}"]["pair_test"]["mlp"]["pair_accuracy"]["mean"] for e in ENC] for ds in ("slake", "path_vqa")}
pair_acc = {ds: [100 * AH[f"{ds}__{e}"]["pair_test"]["mlp"]["accuracy_on_these_items"]["mean"] for e in ENC]
            for ds in ("slake", "path_vqa")}
pair_ceiling = 100 * DATA["path_vqa"]["pair_test"]["reference_answer_rule"]["pair_accuracy"]
pair_sq_gap = [abs(p - a * a / 100) for ds in pair for p, a in zip(pair[ds], pair_acc[ds])]

# masking
def mask(encoder, head, fill):
    c = AM["encoders"][encoder]["heads"][head]["by_fill"][fill]
    return 100 * c["gap"]["mean"], 100 * c["gap_ci95"][0], 100 * c["gap_ci95"][1]


FILLS = ("mean colour", "black", "mid-grey")
mask_all = {(e, h, f): mask(e, h, f) for e in ENC for h in ("mlp_long", "attention") for f in FILLS}
mask_values = [v[0] for v in mask_all.values()]
above = {e: sum(lo > 0 for (ee, h, f), (_, lo, hi) in mask_all.items() if ee == e) for e in ENC}      # of 6
assert above["pubmedclip"] == 6 and above["clip"] == 0, above
assert all(mask("biomedclip", h, "black")[1] > 0 for h in ("mlp_long", "attention"))
att_minus_mlp_mask = [AM["encoders"][e]["attention_minus_mlp_long"][f]["gap"]["ci95"] for e in ENC for f in FILLS]
assert all(lo <= 0 <= hi for lo, hi in att_minus_mlp_mask)
masked_acc = [100 * AM["encoders"][e]["heads"][h]["by_fill"]["mean colour"]["acc_target"]["mean"]
              for e in ENC for h in ("mlp_long", "attention")]
N["mask_n"] = AM["encoders"]["biomedclip"]["heads"]["mlp_long"]["linked"]["n_items"]
assert all(AM["encoders"][e]["heads"][h]["linked"]["n_items"] == N["mask_n"] for e in ENC for h in ("mlp_long", "attention"))
N["looks_n"] = looks_n = AM["encoders"]["biomedclip"]["where_attention_looks"]["named_in_question"]["other_questions_same_region"]["n_items"]
looks = {e: AM["encoders"][e]["where_attention_looks"]["named_in_question"]["other_questions_same_region"]["ratio"] for e in ENC}

# errors (BiomedCLIP)
E = {
    "slake_total": err("biomedclip", "slake", "all errors"),
    "slake_other_ns": err("biomedclip", "slake", "Other: wrong answer, not shared"),
    "rad_total": err("biomedclip", "vqa_rad", "all errors"),
    "rad_never": err("biomedclip", "vqa_rad", "Right answer never seen"),
    "path_total": err("biomedclip", "path_vqa", "all errors"),
}
topic = {r["category"]: float(r["mean_percent"]) for r in ERRORS
         if r["encoder"] == "biomedclip" and r["panel"] == "b" and r["head"] == "mlp"}

# VQA-Med 2019 (added on 2026-12-08). Final numbers come from attention_head_metrics.json (all heads);
# until that file holds the dataset, question-only / linear / MLP come from linear_head_metrics.json.
LH_PATH = BENCH / "linear_head_metrics.json"
LH = load(LH_PATH)["cells"] if LH_PATH.exists() else {}
VM_FINAL = all(f"vqa_med__{e}" in AH for e in ENC)
VM = {}
for e in ENC:
    key = f"vqa_med__{e}"
    if key in AH:
        row = {"gain": gain("vqa_med", e)}
        for grp, tag in (("all", ""), ("yes/no", "yn_"), ("other", "ot_")):
            g = AH[key]["groups"][grp]
            row[tag + "n"] = g["n"]
            for head, name in (("question_only", "q"), ("linear", "linear"), ("mlp", "mlp"), ("attention", "attention")):
                if head in g["acc"]:
                    row[tag + name] = 100 * g["acc"][head]["mean"]
        VM[e] = row
    elif key in LH:
        row = {}
        for grp, tag in (("all", ""), ("yes/no", "yn_"), ("other", "ot_")):
            g = LH[key]["groups"][grp]
            row[tag + "n"] = g["n"]
            row[tag + "q"] = 100 * g["mlp"]["question_only"]["mean"]
            row[tag + "linear"] = 100 * g["linear"]["multimodal"]["mean"]
            row[tag + "mlp"] = 100 * g["mlp"]["multimodal"]["mean"]
        gi = LH[key]["groups"]["all"]["gain_from_image"]["mlp"]
        row["gain"] = (100 * gi["diff"], 100 * gi["ci95"][0], 100 * gi["ci95"][1])
        assert abs(row["gain"][0] - (row["mlp"] - row["q"])) < 0.05
        assert LH[key]["mlp_settings"]["train"]["max_epochs"] == 400      # the longer schedule
        VM[e] = row
assert len(VM) == 4, "VQA-Med 2019 cells are missing"
VM_HEADS = [h for h in ("linear", "mlp", "attention") if all(h in VM[e] for e in ENC)]

# VQA-Med 2019 is part of the main results (the user's decision of 2026-12-08), so its numbers are needed early
vm = DATA["vqa_med"]
vm_gain = [VM[e]["gain"][0] for e in ENC]
vm_mlp = [VM[e]["mlp"] for e in ENC]
vm_best = max(VM, key=lambda e: VM[e]["mlp"])
assert vm_best == "biomedclip", vm_best
vm_yn_n, vm_ot_n = VM["biomedclip"]["yn_n"], VM["biomedclip"]["ot_n"]
vm_yn_gain = [VM[e]["yn_mlp"] - VM[e]["yn_q"] for e in ENC]
vm_yn_lin = [VM[e]["yn_linear"] - VM[e]["yn_q"] for e in ENC]
vm_ot_diff = [VM[e]["ot_mlp"] - VM[e]["ot_linear"] for e in ENC]
assert max(abs(v) for v in vm_yn_lin) < 5 and min(vm_yn_gain) > 10 and max(abs(v) for v in vm_ot_diff) < 2
assert all(not includes_zero(*VM[e]["gain"][1:]) for e in ENC)
# how far BiomedCLIP is ahead of the other three encoders on the two radiology datasets with a gain
bio_margin = [N["mlp_slake"][0] - v for v in N["mlp_slake"][1:]] + [vm_mlp[0] - v for v in vm_mlp[1:]]
assert min(bio_margin) > 0
vm_times = round(vm["n_questions"]["train"] / DATA["vqa_rad"]["n_questions"]["train"])
vm_status = "" if VM_FINAL else " (preliminary)"
vm_several = BM["prepared_datasets"]["vqa_med"]["test_questions_with_several_accepted_answers"]
# attention head minus MLP head on VQA-Med 2019 (final since 2026-12-09): (difference, low, high) per encoder
vm_att = [diff("vqa_med", e, "attention_minus_mlp") for e in ENC] if VM_FINAL else []
ERR_KINDS = ("Yes/no: opposite answer, shared", "Yes/no: opposite answer, not shared", "Other: wrong answer, shared",
             "Other: wrong answer, not shared", "Wrong kind of answer", "Right answer never seen")


def pres_chart(name):
    """A chart of results\\presentation: its four-dataset version (suffix _4) once that exists."""
    four = PRES / f"{name}_4.png"
    return four if four.exists() else PRES / f"{name}.png"


def four_or(four, composite):
    """The four-dataset chart of code\\15_matplotlib_charts.py if it exists, otherwise the existing chart with
    the VQA-Med 2019 panel added by make_figures.py."""
    return four if four.exists() else composite


ACC_ALL = four_or(PRES / "chart_accuracy_4.png", FIG / "chart_accuracy_with_vqa_med.png")
ACC_YN = four_or(FIG / "crop_answer_type_yesno_4.png", FIG / "crop_answer_type_yesno_with_vqa_med.png")
ACC_OT = four_or(FIG / "crop_answer_type_other_4.png", FIG / "crop_answer_type_other_with_vqa_med.png")

# ------------------------------------------------------------------------------------------------
# Slide building blocks (inches on a 13.333 x 7.5 slide)
# ------------------------------------------------------------------------------------------------
LEFT, WIDTH = 0.6, 12.13
DARK, GREY = "1A1A1A", "595959"


def para(text, size=20, bold=False, bullet=False, level=0, color=DARK, align="left", after=8, bold_chars=0):
    return {"text": text, "size": size, "bold": bold, "bullet": bullet, "level": level, "color": color,
            "align": align, "after": after, "bold_chars": bold_chars}


def text(x, y, w, h, paras, name="Text"):
    return {"type": "text", "x": x, "y": y, "w": w, "h": h, "paras": paras, "name": name}


def image(path, x, y, w, h, alt, align="center"):
    """Picture fitted into the box (x, y, w, h) without changing its aspect ratio; top of the box."""
    assert Path(path).exists(), path
    with Image.open(path) as im:
        pw, ph = im.size
    scale = min(w / pw, h / ph)
    fw, fh = pw * scale, ph * scale
    fx = x + (w - fw) / 2 if align == "center" else x
    return {"type": "image", "path": str(path), "x": round(fx, 4), "y": y, "w": round(fw, 4), "h": round(fh, 4), "alt": alt}


def table(x, y, widths, rows, size=15, row_h=0.5, name="Table", align=None):
    return {"type": "table", "x": x, "y": y, "widths": widths, "rows": rows, "size": size, "row_h": row_h,
            "name": name, "align": align or ["left"] * len(widths)}


def bullets(items, size=20, after=10):
    out = []
    for item in items:
        if isinstance(item, tuple):
            out.append(para(item[1], size=size - 2, bullet=True, level=1, after=after - 4))
        else:
            out.append(para(item, size=size, bullet=True, after=after))
    return out


SLIDES = []


def slide(title, elements, notes, kind="content", number=True):
    SLIDES.append({"title": title, "elements": elements, "notes": " ".join(notes.split()) if isinstance(notes, str)
                   else "\n\n".join(" ".join(p.split()) for p in notes), "kind": kind, "number": number})


# ================================================================================================
# 1. Title
# ================================================================================================
slide("Evaluating Visual Grounding and Language Bias in Medical Visual Question Answering", [
    text(1.0, 4.35, 11.33, 1.9, [
        para("Haoyue Guan and Xichen He", size=24, after=10),
        para("BMI 555, Fall 2026", size=20, color=GREY, after=4),
        para("Final project presentation", size=20, color=GREY, after=0),
    ], name="Authors"),
], """
Hello everyone. We are Haoyue Guan and Xichen He. Our project is about medical visual question answering.
We ask a simple question: when a model answers a question about a medical image, does it really use the
image, or does it mostly use the wording of the question?
""", kind="title", number=False)

# ================================================================================================
# 2. The question
# ================================================================================================
slide("The question: does a Med-VQA model use the image?", [
    text(LEFT, 1.45, WIDTH, 5.2, bullets([
        "Medical visual question answering (Med-VQA): an image and a question go in, an answer comes out",
        "A model can score well from the wording of the question alone (language bias)",
        ("", f"SLAKE: always giving the most frequent training answer to the same question, with no image, "
             f"is right for {f1(N['lookup'])}% of the test questions"),
        "A high accuracy therefore does not show that the image was used",
        "Our two questions",
        ("", "How much of the accuracy comes from the image?"),
        ("", "Does the answer depend on the right region of the image?"),
    ], size=22, after=12)),
], f"""
In medical visual question answering, or Med-VQA, the model gets an image, for example a CT slice, and a
question such as "Does the picture contain lung?", and it has to give the answer. The problem is that a model can reach a good accuracy without looking at the image,
because many questions have a typical answer. On SLAKE, if we always give the most frequent training answer
for the same question, with no image at all, we are already right on {round(N['lookup'])} percent of the test
questions. This is called language bias. So we ask two things. First, how much of the accuracy really comes
from the image? Second, when the image is used, does the answer depend on the right part of the image?
""")

# ================================================================================================
# 3. Related work
# ================================================================================================
slide("Related work", [
    text(LEFT, 1.45, WIDTH, 5.2, bullets([
        "Language priors in general VQA",
        ("", "Goyal et al., CVPR 2017 (VQA v2); Agrawal et al., CVPR 2018 (VQA-CP)"),
        "Reducing language bias in Med-VQA",
        ("", "Zhan et al., MICCAI 2023 (counterfactual training, SLAKE-CP); Wan et al., MICCAI 2025 "
             "(counterfactual contrastive training)"),
        "Is the answer grounded in the image?",
        ("", "Shrestha et al., ACL 2020 (gains of grounding methods came from regularization); "
             "HEAL-MedVQA, IJCAI 2025 (localize before answering)"),
        "This project: a measurement study with controls, not a new debiasing method",
    ], size=21, after=12)),
], """
This problem is known from general VQA. Goyal and colleagues, and Agrawal and colleagues, showed that models
learn the typical answers of the questions, and they built benchmarks to expose it. In medical VQA, Zhan and
colleagues at MICCAI 2023 and Wan and colleagues at MICCAI 2025 train with counterfactual samples to reduce
this bias. On grounding, Shrestha and colleagues found that methods which claim better grounding often
improve for other reasons, and HEAL-MedVQA is a recent benchmark that asks a model to localize before it
answers. Our project does not propose a new debiasing method. It is a measurement study. We keep the models
simple and fixed, and we add controls, so that we can see where the accuracy comes from.
""")

# ================================================================================================
# 4. Datasets
# ================================================================================================
DATASET_ROWS = [["Dataset", "Images", "Questions: train / val / test", "Test images", "Answer classes",
                 "Yes/no share of test", "Test answers that occur in training"]]
for key, name, kind_ in (("slake", "SLAKE (English)", "CT, MRI, X-ray"), ("vqa_rad", "VQA-RAD (own split)", "CT, MRI, X-ray"),
                         ("path_vqa", "PathVQA", "pathology"), ("vqa_med", "VQA-Med 2019", "radiology")):
    if key in DATA:
        dd = DATA[key]
        q = dd["n_questions"]
        DATASET_ROWS.append([name, kind_, f"{q['train']:,} / {q['validate']:,} / {q['test']:,}", f"{dd['n_images']['test']:,}",
                             f"{dd['answer_vocabulary']:,}", f"{100 * dd['test_yes_no_share']:.1f}%", f"{seen_share(dd):.1f}%"])
slide("Datasets", [
    table(LEFT, 1.4, [2.75, 1.75, 2.9, 1.05, 1.1, 1.2, 1.38], DATASET_ROWS, size=15, row_h=0.52,
          align=["left", "left", "left", "right", "right", "right", "right"]),
    text(LEFT, 4.75, WIDTH, 2.0, bullets([
        "Every split is by image: no test image is also a training image",
        f"VQA-RAD: the distributed split shares {OFFICIAL['test_images_also_in_train']} of its "
        f"{BM['cells']['vqa_rad_official__biomedclip']['data']['n_images']['test']} test images with training, "
        "so we made a new split by image",
        "The heads choose among the training answers, so the last column is an upper limit for accuracy",
    ], size=18, after=8)),
], f"""
We use four public datasets. SLAKE is our main one. It has CT, MRI and X-ray images, and we use its English
questions: {DATA['slake']['n_questions']['test']:,} test questions on {DATA['slake']['n_images']['test']} test images.
It also has boxes around organs and lesions, which we need later. VQA-RAD is also radiology, but much smaller.
The split that comes with it shares almost all test images with training, so we made our own split by image.
PathVQA is pathology and is the largest. VQA-Med 2019 is another radiology set, from ImageCLEF, with about {vm_times} times as many training questions
as VQA-RAD; we added it this week. Please look at the last column. Our heads choose among the answers seen in training.
On VQA-RAD about {round(100 - seen_share(DATA['vqa_rad']))} percent of the test answers never occur in training,
so those questions cannot be answered correctly at all.
""")

# ================================================================================================
# 5. Pipeline
# ================================================================================================
slide("Setup: a frozen encoder and a small trained answer head", [
    image(FIG / "crop_pipeline.png", LEFT, 1.4, WIDTH, 3.0,
          "Diagram: image and question pass through a frozen image encoder and text encoder; patch tokens, a pooled "
          "image vector and a question vector go to a trained answer head."),
    text(LEFT, 4.6, WIDTH, 2.3, [
        para("Four encoders, never trained in this project (the diagram shows BiomedCLIP):", size=19, after=8),
        para("Biomedical image-text pairs: BiomedCLIP (PMC-15M), PubMedCLIP (ROCO radiology figures)", size=19, bullet=True, after=6),
        para("General web image-text pairs: CLIP ViT-B/16 (OpenAI), SigLIP 2", size=19, bullet=True, after=6),
        para("The answer head picks one answer from the answers seen in training", size=19, bullet=True, after=0),
    ]),
], """
This is the setup for every experiment. The image and the question go through a pretrained image-text
encoder. We never train the encoder; it is frozen. From it we take one vector for the whole image, one
vector for the question and, for one of our heads, the tokens of the image patches. On top we train a small
answer head, which picks one answer from the answers seen in training. We repeat this for four encoders. Two
were trained on biomedical image-text pairs: BiomedCLIP, which is the one in our proposal, and PubMedCLIP.
Two are general models trained on web images: OpenAI CLIP and SigLIP 2.
""")

# ================================================================================================
# 6. Heads and the measure
# ================================================================================================
slide("Answer heads and how the gain from the image is measured", [
    table(LEFT, 1.35, [3.1, 4.6, 4.43], [
        ["Answer head", "What it gets", "Why it is there"],
        ["Question-only MLP", "question vector only (no image)", "reference: what the wording alone reaches"],
        ["Linear head", "pooled image vector + question vector, no hidden layer", "shows what the hidden layer adds"],
        ["MLP head (main)", "pooled image vector + question vector, 1 or 2 hidden layers", "the model of the proposal"],
        ["Attention head", "patch tokens + question vector", "the question decides which patches are read"],
        ["Pooled + attention head", "pooled vector + patch tokens + question (SLAKE only)", "attention without losing the pooled vector"],
    ], size=15, row_h=0.5),
    text(LEFT, 5.25, WIDTH, 1.6, [
        para(f"Gain from the image = accuracy of a head that sees the image {MINUS} accuracy of the question-only MLP",
             size=19, bold=True, after=8),
        para("10 training seeds per head; exact-match accuracy on the test split; 95% intervals from resampling "
             "test images and seeds", size=17, color=GREY, after=0),
    ]),
], """
We compare five answer heads. The first one is the key control: a question-only MLP that never sees the
image. Its accuracy tells us how far the wording of the question alone can go. The MLP head is our main
model, as in the proposal. It gets the image vector and the question vector. The gain from the image is the
accuracy of a head that sees the image, minus the accuracy of the question-only head. The linear head has no
hidden layer; we use it to see what the hidden layer adds. The attention head gets the patch tokens instead of the
pooled image vector, and the question decides which patches it reads. The last head gets both.
Every head is trained with 10 random seeds, and the 95 percent intervals come from resampling
test images and seeds.
""")

# ================================================================================================
# 7. First experiments (proposal)
# ================================================================================================
slide("First experiments (the proposal): SLAKE with BiomedCLIP", [
    table(LEFT, 1.45, [4.0, 1.9], [
        ["Model", "Test accuracy (%)"],
        ["Majority answer", f1(N["majority"])],
        ["Per-question lookup (no training)", f1(N["lookup"])],
        ["Image-only MLP", f"{f1(N['img_only'])} ± {f1(N['img_only_sd'])}"],
        ["Question-only MLP", f"{f1(N['q_only'])} ± {f1(N['q_only_sd'])}"],
        ["Multimodal MLP", f"{f1(N['mm'])} ± {f1(N['mm_sd'])}"],
        ["Multimodal MLP + contrastive loss", f"{f1(N['con'])} ± {f1(N['con_sd'])}"],
    ], size=16, row_h=0.5, align=["left", "right"]),
    text(7.0, 1.5, 5.73, 4.2, bullets([
        f"Gain from the image: {sg(N['gain1'])} points {ci(N['gain1_lo'], N['gain1_hi'])}",
        f"Image replaced by another test image of the same modality: {f1(N['rep_orig'])} → {f1(N['rep_new'])}",
        f"Contrastive loss (same question, different answers): no effect, {sg(N['con_d'])} {ci(N['con_lo'], N['con_hi'])}",
    ], size=19, after=14)),
    text(LEFT, 6.35, WIDTH, 0.6, [
        para(f"Mean ± SD over 10 seeds, standard schedule (up to 100 epochs). The following slides use a longer "
             f"schedule (up to 400 epochs), which gives {f1(acc('slake', 'biomedclip', 'mlp'))} for the multimodal MLP.",
             size=14, color=GREY, after=0),
    ], name="Footnote"),
], f"""
We started with the plan in our proposal: SLAKE with BiomedCLIP. A model that sees only the question reaches
{f1(N['q_only'])} percent. With the image, the MLP reaches {f1(N['mm'])}. So the gain from the image is about
{round(N['gain1'])} points. A model that sees only the image is at {round(N['img_only'])} percent, so both inputs are
needed. The second experiment was image shuffling: we replace each test image with another test image of the
same modality. Accuracy falls from {f1(N['rep_orig'])} to {f1(N['rep_new'])}. It does
not fall further because many replacement images have the same answer. The third experiment was a contrastive
loss, built from pairs with the same question but different answers. It did not change the accuracy: the
difference is {f1(abs(N['con_d']))}, with an interval from {spoken(N['con_lo'])} to {spoken(N['con_hi'])}. Three weights, and later all four encoders, gave the same null result.
""")

# ================================================================================================
# 8. Main results (four datasets)
# ================================================================================================
VM_PRELIM = [] if VM_FINAL else [
    para("VQA-Med 2019 is preliminary: its attention head is still training, so that bar is missing.",
         size=14, color=GREY, after=0)]
slide("Main result: accuracy of the heads on four datasets", [
    image(ACC_ALL, 0.35, 1.25, 12.63, 4.0,
          "Bar chart of test accuracy for the question-only MLP, linear head, MLP head and attention head, for four "
          "encoders on SLAKE, VQA-RAD, PathVQA and VQA-Med 2019; mean over 10 training seeds."),
    text(LEFT, 5.3, WIDTH, 1.6, [
        para(f"Gain from the image (MLP head {MINUS} question-only): SLAKE {rng(N['gain_slake'], True)}, "
             f"VQA-Med 2019 {rng(vm_gain, True)}, PathVQA {rng(N['gain_path_vqa'], True)}, "
             f"VQA-RAD {rng(N['gain_vqa_rad'], True)} (every VQA-RAD interval includes 0)", size=18, after=8),
    ] + VM_PRELIM, name="Take-away"),
], f"""
Here is the wider benchmark: four encoders and four datasets. Each bar is the mean over 10 training seeds.
Orange is the question-only head and dark blue is the MLP head, so please look at the difference between
orange and dark blue. On SLAKE the image adds {whole(N['gain_slake'])} points for every encoder. On VQA-Med
2019 it adds {whole(vm_gain)} points{"" if VM_FINAL else "; that panel is still preliminary, because its attention head is training"}.
On PathVQA it adds between {f1(min(N['gain_path_vqa']))} and {f1(max(N['gain_path_vqa']))} points. On VQA-RAD it
adds nothing that we can measure: all bars are between {round(min(vqa_rad_all))} and {round(max(vqa_rad_all))}
percent, and every interval of the gain includes zero. So the dataset matters much more than the encoder.
Between encoders the differences are small. BiomedCLIP is the best on SLAKE and on VQA-Med 2019, by about
{whole(bio_margin)} points. On PathVQA the general model SigLIP 2 is the best.
""")
assert max(N["mlp_slake"]) == N["mlp_slake"][0] and max(N["mlp_path_vqa"]) == N["mlp_path_vqa"][3]

# ================================================================================================
# 9. Yes/no questions
# ================================================================================================
slide("Yes/no questions: a linear head gets nothing from the image", [
    image(ACC_YN, 0.35, 1.25, 12.63, 3.5,
          "Bar chart of test accuracy on yes/no questions for the four heads and four encoders on SLAKE, VQA-RAD, "
          "PathVQA and VQA-Med 2019."),
    text(LEFT, 4.75, WIDTH, 2.1, [
        para(f"SLAKE, gain from the image on yes/no questions: linear head {rng([g[0] for g in N['lin_gain_yn']], True)} "
             f"(every interval includes 0); MLP head {rng([g[0] for g in N['mlp_gain_yn']], True)}", size=17, after=6),
        para(f"VQA-Med 2019 (only {vm_yn_n} yes/no questions): question-only {rng([VM[e]['yn_q'] for e in ENC])}%, "
             f"linear head {rng([VM[e]['yn_linear'] for e in ENC])}%, MLP head {rng([VM[e]['yn_mlp'] for e in ENC])}%",
             size=17, after=6),
        para(f"PathVQA: the question alone reaches {rng(N['q_yn_path'])}%; the MLP head adds "
             f"{rng(N['mlp_gain_yn_path'], True)}", size=17, after=0),
    ], name="Take-away"),
], f"""
Now we split the questions by their answer. These are the questions whose answer is yes or no. On SLAKE the
question alone already gives about {round(sum(N['q_yn_slake']) / 4)} percent. The interesting bar is the light
blue one, the linear head. It sees the image, but on yes/no questions it stays at the level of the
question-only head. The reason is that a linear head can only add an image part and a question part. The image
can push all yes/no questions about it in the same direction, but it cannot say yes for one question and no
for another. The MLP can combine the two inputs, and it gains {whole([g[0] for g in N['mlp_gain_yn']])}
points. VQA-Med 2019 has only {vm_yn_n} yes/no questions, but the pattern is the same: the linear head stays
near the question-only head, and the MLP gains {whole(vm_yn_gain)} points. On PathVQA the question alone
already reaches {whole(N['q_yn_path'])} percent, and the image adds only {whole(N['mlp_gain_yn_path'])} points.
""")

# ================================================================================================
# 10. Other answers
# ================================================================================================
slide("All other answers: here the image helps most", [
    image(ACC_OT, 0.35, 1.25, 12.63, 3.5,
          "Bar chart of test accuracy on questions with an answer other than yes or no, for the four heads and four "
          "encoders on SLAKE, VQA-RAD, PathVQA and VQA-Med 2019."),
    text(LEFT, 4.75, WIDTH, 2.1, [
        para(f"SLAKE: question-only {rng(N['q_ot_slake'])}%, MLP head {rng(N['mlp_ot_slake'])}%, linear head "
             f"{rng(N['lin_ot_slake'])}%", size=17, after=6),
        para(f"VQA-Med 2019: question-only {rng([VM[e]['ot_q'] for e in ENC])}%, MLP head "
             f"{rng([VM[e]['ot_mlp'] for e in ENC])}%, linear head {rng([VM[e]['ot_linear'] for e in ENC])}%",
             size=17, after=6),
        para(f"PathVQA: question-only {rng(N['q_ot_path'])}%, MLP head {rng(N['mlp_ot_path'])}%;  "
             f"VQA-RAD: {rng(N['ot_rad'])}% for every head", size=17, after=0),
    ], name="Take-away"),
], f"""
These are all other answers, such as the organ, the modality or the position. Here the image helps the most.
On SLAKE the accuracy goes from about {round(sum(N['q_ot_slake']) / 4)} percent to between
{round(min(N['mlp_ot_slake']))} and {round(max(N['mlp_ot_slake']))}, and the linear head is about as good as
the MLP. So for these questions the hidden layer is not needed. On VQA-Med 2019 it is the same: from about
{round(sum(VM[e]['ot_q'] for e in ENC) / 4)} percent to {whole([VM[e]['ot_mlp'] for e in ENC])}, with both heads.
On PathVQA the question alone gives about {round(sum(N['q_ot_path']) / 4)} percent and the MLP reaches
{whole(N['mlp_ot_path'])}. On VQA-RAD every head stays at about {round(max(N['ot_rad']))} percent or lower for
these questions. We come back to VQA-RAD in a moment.
""")

# ================================================================================================
# 11. Attention head
# ================================================================================================
att_chart = pres_chart("chart_attention_vs_mlp")
att_four = att_chart.name.endswith("_4.png")           # the chart with four datasets is wider
if vm_att:
    # the two sentences below say exactly this: lower for every encoder, and every interval includes 0
    assert all(includes_zero(lo, hi) for _, lo, hi in vm_att) and max(d_[0] for d_ in vm_att) < 0
    att_zero_text = (f"; on VQA-RAD and VQA-Med 2019 ({rng([d_[0] for d_ in vm_att], True)}) "
                     "every interval includes 0")
    vm_att_note = (f" On VQA-Med 2019 it is {f1(min(abs(d_[0]) for d_ in vm_att))} to "
                   f"{f1(max(abs(d_[0]) for d_ in vm_att))} points lower, but every interval includes zero, as on "
                   "VQA-RAD.")
    vm_att_line = []
else:
    att_zero_text = "; VQA-RAD intervals all include 0"
    vm_att_note = ""
    vm_att_line = [para("VQA-Med 2019 is not in this chart: its attention head is still training.",
                        size=14, color=GREY, after=0)]
slide("Does attention over image patches help? Attention head vs MLP head", [
    image(att_chart, *((0.35, 1.25, 12.63, 4.0) if att_four else (0.77, 1.25, 11.8, 4.6)),
          "Chart of the difference in test accuracy, attention head minus MLP head, with 95% intervals, for all "
          "questions, yes/no questions and other answers, one panel per dataset."),
    text(LEFT, 5.3 if att_four else 5.9, WIDTH, 1.6 if att_four else 1.1, [
        para(f"Attention head {MINUS} MLP head, all questions: SLAKE {rng([d_[0] for d_ in att_slake], True)}, "
             f"PathVQA {rng([d_[0] for d_ in att_path], True)}{att_zero_text}",
             size=17, after=6),
        para(f"Pooled + attention head (SLAKE): {rng(hyb_att, True)} against the attention head, "
             f"{rng(hyb_mlp, True)} against the MLP head", size=17, after=6),
    ] + vm_att_line, name="Take-away"),
], f"""
The MLP sees only one vector per image. So we asked whether a head that can look at the image patches does
better. This chart shows the attention head minus the MLP head, with 95 percent intervals. Left of the dashed
line means the MLP is better. On SLAKE the attention head is {whole([abs(d_[0]) for d_ in att_slake])} points
lower; only for CLIP does the interval include zero. On PathVQA it is {whole([abs(d_[0]) for d_ in att_path])}
points lower for every encoder.{vm_att_note} One possible reason is that the attention head does not get the
pooled image vector. So on SLAKE we trained a head that gets both. It gives about the same accuracy as the
attention head, still {f1(min(abs(v) for v in hyb_mlp))} to {f1(max(abs(v) for v in hyb_mlp))} points below the
MLP. In short, attention over patches did not help here.
""" + "\n\n[HAND-OVER: suggested point to change presenter.]")
SLIDES[-1]["notes"] = SLIDES[-1]["notes"].replace(" [HAND-OVER", "\n\n[HAND-OVER")

# ================================================================================================
# 12. Kinds of error
# ================================================================================================
vm_err_note = ""
if VM_FINAL:
    E["vm_other_ns"] = err("biomedclip", "vqa_med", "Other: wrong answer, not shared")
    assert E["vm_other_ns"] == max(err("biomedclip", "vqa_med", c) for c in ERR_KINDS)
    vm_err_note = (f" On VQA-Med 2019 it is again other answers that are wrong and not shared, "
                   f"{f1(E['vm_other_ns'])} percent.")
slide("What kinds of error does the MLP head make? (BiomedCLIP)", [
    image(pres_chart("chart_errors_biomedclip"), 0.65, 1.2, 12.03, 5.3,
          "Two charts for BiomedCLIP: (a) six kinds of wrong answers of the MLP head as shares of the test questions, "
          "one panel per dataset; (b) error rate on SLAKE by question topic for the question-only MLP and the MLP head."),
    text(LEFT, 6.55, WIDTH, 0.45, [
        # the user's own wording of this footnote (their hand edit of 2026-12-09)
        para("“Shared” = the question-only head gives the same wrong answer.", size=14, color=GREY, after=0),
    ], name="Footnote"),
], f"""
Next we look at the errors. We put every wrong answer of the MLP head into exactly one of six kinds. This is
BiomedCLIP; the other encoders are in the backup slides. "Shared" means that the question-only head, which
never sees the image, gives the same wrong answer. So a shared error is one that the image did not fix. "Not
shared" means the head saw the image and chose a different wrong answer. The last row is a correct answer that
never occurs in training, so no head can give it. On SLAKE the largest group is other answers that are wrong
and not shared, {f1(E['slake_other_ns'])} percent of the test questions. On VQA-RAD the largest group is
answers never seen in training, {f1(E['rad_never'])} percent.{vm_err_note} On the right is SLAKE by question
topic. With the
image, modality and plane questions are almost solved. Abnormality, position and knowledge questions keep about
{round((topic['Abnormality'] + topic['Position'] + topic['Knowledge graph']) / 3)} percent errors.
""")
assert E["slake_other_ns"] == max(err("biomedclip", "slake", c) for c in
                                  ("Yes/no: opposite answer, shared", "Yes/no: opposite answer, not shared",
                                   "Other: wrong answer, shared", "Other: wrong answer, not shared",
                                   "Wrong kind of answer", "Right answer never seen"))
assert E["rad_never"] == max(err("biomedclip", "vqa_rad", c) for c in
                             ("Yes/no: opposite answer, shared", "Yes/no: opposite answer, not shared",
                              "Other: wrong answer, shared", "Other: wrong answer, not shared",
                              "Wrong kind of answer", "Right answer never seen"))
assert topic["Modality"] < 1 and topic["Plane"] < 1

# ================================================================================================
# 13. Why is VQA-RAD so low?
# ================================================================================================
slide("Why is VQA-RAD so low?", [
    text(LEFT, 1.4, WIDTH, 5.5, bullets([
        f"Small: {rad['n_questions']['train']:,} training questions on {rad['n_images']['train']} images; "
        f"test split of {N['rad_test']} questions on {rad['n_images']['test']} images",
        f"{N['rad_missing']} of {N['rad_test']} test answers never occur in training, so the best possible accuracy "
        f"of our heads is {f1(N['rad_best'])}%",
        f"Only {f1(N['rad_seen_q'])}% of the test questions occur word for word in training (SLAKE: {f1(N['slake_seen_q'])}%)",
        f"Yes/no questions: {rng(N['yn_rad_mlp'])}% with the image, {rng(N['yn_rad_q'])}% from the question alone; "
        f"other answers: {rng(N['ot_rad'])}%",
        f"Not caused by our split: on the distributed split the MLP head reaches {rng(official_mm)}%, "
        f"on our split {rng(N['mlp_vqa_rad'])}%",
        f"Not caused by radiology images as such: VQA-Med 2019 is also radiology, has {vm['n_questions']['train']:,} "
        f"training questions, and there the image adds {rng(vm_gain, True)} points",
        "No measurable gain from the image on VQA-RAD; this does not show that the image is useless",
    ], size=19, after=10)),
], f"""
Why is VQA-RAD so low? First, it is small: {rad['n_questions']['train']:,} training questions on
{rad['n_images']['train']} images, and our test split has only {rad['n_images']['test']} images. Second,
{N['rad_missing']} of the {N['rad_test']} test answers never occur in training, so the best possible accuracy
for our heads is {f1(N['rad_best'])} percent. Third, the questions are rarely repeated. Only
{round(N['rad_seen_q'])} percent of the test questions occur word for word in training; on SLAKE it is
{round(N['slake_seen_q'])} percent. On yes/no questions it stays near {round(sum(N['yn_rad_mlp']) / 4)} percent,
which is not above the question-only head, and on other answers it is at about {round(max(N['ot_rad']))} percent
or lower. It is not caused by our split: on the distributed split the accuracy is the same,
{whole(official_mm)} percent. And it is probably not about radiology images as such. That is why we added
VQA-Med 2019: it is also radiology, but has about {vm_times} times as many training questions, and there the
image adds {whole(vm_gain)} points. So with this setup we cannot detect a gain from the image on VQA-RAD, most
likely because the dataset is small. That is not proof that the image is useless.
""")

# ================================================================================================
# 14. Pair test
# ================================================================================================
slide("Pair test: same question, two images, two different answers", [
    image(FIG / "chart_pair_test.png", 0.75, 1.25, 11.83, 4.65,
          "Bar chart for SLAKE and PathVQA: accuracy on the questions of the pair test and pair accuracy of the MLP "
          "head for four encoders, with accuracy squared and the best possible pair accuracy marked."),
    text(LEFT, 6.05, WIDTH, 0.95, [
        para("A head that ignores the image gives the same answer for both images and scores 0", size=17, after=6),
        para(f"Pair accuracy: SLAKE {rng(pair['slake'])}%, PathVQA {rng(pair['path_vqa'])}% (best possible about "
             f"{round(pair_ceiling)}%); close to accuracy squared, so it adds little beyond accuracy", size=17, after=0),
    ], name="Take-away"),
], f"""
Next, two more direct tests of whether the image is used. The first is the pair test. We take the same question, asked of two different test images, where the two correct answers are
different. A pair counts only if both answers are right. A model that ignores the image gives the same answer
twice, so it scores zero. On SLAKE the MLP head gets {whole(pair['slake'])} percent of the pairs right. On
PathVQA it gets only {whole(pair['path_vqa'])} percent, and the best possible score there is about
{round(pair_ceiling)}, because PathVQA contains conflicting reference answers. The white diamonds show the
accuracy squared: what we would expect if being right on one image said nothing about the other. The pair
accuracy is very close to it. So the pair test confirms that the image is used, but it tells us little beyond
accuracy.
""")
assert max(pair_sq_gap) < 3.0, pair_sq_gap

# ================================================================================================
# 15. Masking test
# ================================================================================================
slide("Masking test: does the answer depend on the region the question names?", [
    image(FIG / "chart_masking.png", 1.35, 1.2, 10.63, 4.16,
          "Chart of the masking gap with 95% intervals for the MLP head and the attention head, four encoders, "
          "three ways of filling the covered box."),
    image(BENCH / "masking_examples" / "example_1.png", LEFT, 5.5, 3.6, 1.18,
          "Example: an abdominal MRI slice as original, with the liver region covered, and with a control region covered.", align="left"),
    text(LEFT, 6.72, 3.7, 0.3, [
        para("Original | named region (liver) covered | control covered", size=11, color=GREY, after=0),
    ], name="Example caption"),
    text(4.6, 5.5, 8.13, 1.5, [
        para(f"Gaps are small ({f1(min(mask_values))} to {f1(max(mask_values))} points)", size=16, bullet=True, after=4),
        para("PubMedCLIP: above 0 with every fill and both heads; SigLIP 2: mostly; CLIP: never; "
             "BiomedCLIP: clearly only with the black fill", size=16, bullet=True, after=4),
        para("No detectable difference between the attention head and the MLP head", size=16, bullet=True, after=0),
    ], name="Take-away"),
], f"""
The second test asks about the right region. For {N['mask_n']} SLAKE test questions about a boxed organ or
lesion, we cover that region and measure how much the probability of the correct
answer falls. As a control we cover a region of the same size somewhere else; the small example at the bottom
shows this for the liver. The gap is the extra fall for the named region. The effects are small, at most about
{round(max(mask_values))} points. For PubMedCLIP the gap is above zero with all three fills and both heads. For
SigLIP 2 it mostly is. For CLIP it never is. For BiomedCLIP it is clear only when the box is filled with black,
which could be an effect of brightness and not of content. The two heads do not differ in a way we can detect. Even with the named region covered, the heads still answer more than half of these
questions correctly. So the answers depend only weakly on the named region.
""")
assert min(masked_acc) > 50, masked_acc
assert 3 <= above["siglip2"] <= 5, above

# ================================================================================================
# 16. Where the attention head looks
# ================================================================================================
slide("Where does the attention head look?", [
    image(FIG / "crop_attention_examples.png", LEFT, 1.3, 7.45, 5.31,
          "Two SLAKE test images with the named region boxed, each with the attention map for a question about that "
          "region and for a question about the modality.", align="left"),
    text(LEFT, 6.65, 7.45, 0.4, [
        para("BiomedCLIP, the first two test images with a question that names a boxed region (not chosen by result)",
             size=12, color=GREY, after=0),
    ], name="Figure caption"),
    text(8.4, 1.4, 4.33, 5.2, [
        para("Attention on the named region, relative to other questions about the same image", size=18, bold=True, after=4),
        para(f"{looks_n} test questions that name a boxed region in the question text", size=15, color=GREY, after=12),
        *[para(f"{ENC_NAME[e]}: {looks[e]['value']:.2f} [{looks[e]['ci95'][0]:.2f}, {looks[e]['ci95'][1]:.2f}]",
               size=18, bullet=True, after=6) for e in ("biomedclip", "pubmedclip", "siglip2", "clip")],
        para("1 = no more attention than from other questions", size=15, color=GREY, after=14),
        para("Some attention falls on background patches, as reported for vision transformers [14]; not analysed here",
             size=16, after=8),
        para("Attention on a patch is not proof that the answer rests on that patch", size=16, after=0),
    ]),
], f"""
With the attention head we can also see where it reads. These are the first two such test images; we did not pick them by result. The blue box is the region named in the
question. The middle column is the attention for the question about that region, and the right column is the
attention for a different question about the same image. As a number, we compare the share of attention on the named region with the share that other questions
put on the same region. For BiomedCLIP the
ratio is {looks['biomedclip']['value']:.2f}. For PubMedCLIP and SigLIP 2 it is {looks['pubmedclip']['value']:.2f}.
So the question moves the attention a little towards the region it names. For CLIP the ratio is
{looks['clip']['value']:.2f}, so there is no effect. You can also see some attention on the black background; we did not analyse that further. And attention on a
patch is not proof that the answer is based on that patch.
""")
assert f"{looks['pubmedclip']['value']:.2f}" == f"{looks['siglip2']['value']:.2f}"
assert all(looks[e]["ci95"][0] > 1 for e in ("biomedclip", "pubmedclip", "siglip2")) and looks["clip"]["ci95"][0] < 1

# ================================================================================================
# 17. Limitations
# ================================================================================================
near = DATA["slake"]["test_images_near_copy_in_train"]["correlation_above_0.98"]
slide("Limitations", [
    text(LEFT, 1.45, WIDTH, 5.3, bullets([
        "A probe, not a full model: small heads on frozen encoders show what the embeddings make easy to read out, "
        "not what a fine-tuned or generative Med-VQA model does",
        "Exact-match scoring over the training answers: a correct answer in other words counts as wrong",
        f"Data: VQA-RAD is small; SLAKE is split by image, not by patient ({near} of {DATA['slake']['n_images']['test']} "
        "test images have a near copy in training); PathVQA has repeated rows and conflicting reference answers",
        f"On SLAKE, copying the answer of the most similar training example (no training) comes within "
        f"{rng(nn_gap)} points of the MLP head",
        "“Visual grounding”: we measure dependence on the image and on a named region; attention maps are not "
        "proof of grounding",
        "The four encoders differ in more than their training data (patch size, text encoder, vector size)",
    ], size=19, after=11)),
], f"""
There are clear limits. First, our model is a probe: a small head on frozen encoders. It shows what these
embeddings make easy to read out, not what a fine-tuned or a generative model would do. Second, we score
exact match over the training answers, so a correct answer in other words counts as wrong. Third, the data. SLAKE is split by image and not by patient, so {near} of its {DATA['slake']['n_images']['test']}
test images have a near copy in training. And on SLAKE, simply copying the answer of the most similar training
example, without any training, comes within {f1(min(nn_gap))} to {f1(max(nn_gap))} points of our MLP head. Fourth,
our title says visual grounding. What we measure is dependence on the image and on a named region. The region
effect is weak, and attention maps are not proof of grounding. Finally, the four encoders differ in more than
their training data.
""")

# ================================================================================================
# 18. Conclusions and next steps
# ================================================================================================
slide("Conclusions and next steps", [
    text(LEFT, 1.4, WIDTH, 5.5, [
        para("Conclusions", size=21, bold=True, after=8),
        *bullets([
            f"How much the image is used depends mainly on the dataset: SLAKE {rng(N['gain_slake'], True)} points, "
            f"VQA-Med 2019 {rng(vm_gain, True)}, PathVQA {rng(N['gain_path_vqa'], True)}, VQA-RAD not measurable",
            f"The encoder matters less: BiomedCLIP is best on SLAKE ({f1(max(N['mlp_slake']))}%) and VQA-Med 2019 "
            f"({f1(max(vm_mlp))}%), SigLIP 2 on PathVQA ({f1(max(N['mlp_path_vqa']))}%)",
            "A hidden layer is needed for yes/no questions; attention over patches and the contrastive loss did not help",
            "Dependence on the named image region is weak and differs between encoders",
        ], size=19, after=8),
        para("Next steps", size=21, bold=True, after=8),
        *bullets([
            ("Write VQA-Med 2019 into the report as the fourth dataset" if VM_FINAL else
             "Finish VQA-Med 2019 (attention head) and write it into the report as the fourth dataset"),
            "Find out why the pooled + attention head stays below the MLP head",
            "Report in conference-paper format, with the limits stated",
        ], size=19, after=8),
    ]),
], f"""
To conclude. One: how much a model uses the image depends mainly on the dataset. On SLAKE the image adds
{whole(N['gain_slake'])} points, on VQA-Med 2019 {whole(vm_gain)}, on PathVQA about
{round(sum(N['gain_path_vqa']) / 4)}, and on VQA-RAD we could not measure any gain. One accuracy number hides this, so a question-only baseline should always be reported
next to it. Two: the encoder matters less. BiomedCLIP is the best on SLAKE and VQA-Med 2019, but a general model, SigLIP 2, is the best on PathVQA. Three:
among the heads, a hidden layer is needed for yes/no questions, but attention over patches and the contrastive
loss did not improve anything. Four: the dependence on the named region is weak. For the report we will
{"write up" if VM_FINAL else "finish"} VQA-Med 2019, look into why the head with both inputs stays below the MLP, and
state the limits clearly. Thank you. We are happy to take your questions.
""")
SLIDES[-1]["elements"][0]["paras"][5]["before"] = 10

# ================================================================================================
# 19. References
# ================================================================================================
REFERENCES = [
    "Liu et al. SLAKE: a semantically-labeled knowledge-enhanced dataset for medical visual question answering. ISBI 2021.",
    "Lau et al. A dataset of clinically generated visual questions and answers about radiology images (VQA-RAD). Scientific Data 2018.",
    "He et al. PathVQA: 30000+ questions for medical visual question answering. arXiv:2003.10286, 2020.",
    "Ben Abacha et al. VQA-Med: overview of the medical visual question answering task at ImageCLEF 2019. CLEF 2019 Working Notes.",
    "Zhang et al. BiomedCLIP: a multimodal biomedical foundation model pretrained from fifteen million scientific image-text pairs. arXiv:2303.00915, 2023.",
    "Eslami et al. PubMedCLIP: how much does CLIP benefit visual question answering in the medical domain? Findings of EACL 2023.",
    "Radford et al. Learning transferable visual models from natural language supervision (CLIP). ICML 2021.",
    "Tschannen et al. SigLIP 2: multilingual vision-language encoders with improved semantic understanding, localization, and dense features. arXiv:2502.14786, 2025.",
    "Goyal et al. Making the V in VQA matter. CVPR 2017.  Agrawal et al. Don't just assume; look and answer: overcoming priors for VQA. CVPR 2018.",
    "Zhan et al. Debiasing medical visual question answering via counterfactual training. MICCAI 2023.",
    "Wan et al. Eliminating language bias for medical visual question answering with counterfactual contrastive training. MICCAI 2025.",
    "Shrestha, Kafle and Kanan. A negative case analysis of visual grounding methods for VQA. ACL 2020.",
    "HEAL-MedVQA: Localizing before answering: a benchmark for grounded medical visual question answering. IJCAI 2025.",
    "Darcet et al. Vision transformers need registers. ICLR 2024.",
]
slide("References", [
    text(LEFT, 1.25, WIDTH, 5.7, [para(f"[{i}]  {r}", size=13, after=5) for i, r in enumerate(REFERENCES, 1)]),
], "Reference list. This slide is not presented; it is here for questions.")

# ================================================================================================
# Backup: error charts of the other three encoders
# ================================================================================================
for key, name in (("pubmedclip", "PubMedCLIP"), ("clip", "OpenAI CLIP"), ("siglip2", "SigLIP 2")):
    rates = [f"{f1(err(key, 'slake', 'all errors'))} percent on SLAKE", f"{f1(err(key, 'vqa_rad', 'all errors'))} on VQA-RAD",
             f"{f1(err(key, 'path_vqa', 'all errors'))} on PathVQA"]
    if VM_FINAL:
        rates.append(f"{f1(err(key, 'vqa_med', 'all errors'))} on VQA-Med 2019")
    rate_text = ", ".join(rates[:-1]) + " and " + rates[-1]
    slide(f"Backup: kinds of error of the MLP head ({name})", [
        image(pres_chart(f"chart_errors_{key}"), 0.65, 1.2, 12.03, 5.3,
              f"Two charts for {name}: kinds of wrong answers of the MLP head, one panel per dataset, and "
              "error rate on SLAKE by question topic."),
        text(LEFT, 6.55, WIDTH, 0.45, [
            para("“Shared” = the question-only head gives the same wrong answer.",
                 size=14, color=GREY, after=0),
        ], name="Footnote"),
    ], f"""
Backup slide, only if asked. The same error chart as before, for {name}. The error rates of its MLP head are
{rate_text}. The picture is the same as for BiomedCLIP.
""")

# ================================================================================================
# Backup: VQA-Med 2019 in numbers (the dataset itself is in the main charts)
# ================================================================================================
HEAD_LABEL = {"linear": "Linear head", "mlp": "MLP head", "attention": "Attention head"}
vm_rows = [["Encoder", "Question-only"] + [HEAD_LABEL[h] for h in VM_HEADS] + ["Gain from the image, MLP head (95% interval)"]]
for e in ENC:
    g = VM[e]["gain"]
    vm_rows.append([ENC_NAME[e] if e != "clip" else "CLIP (OpenAI)", f1(VM[e]["q"])] + [f1(VM[e][h]) for h in VM_HEADS]
                   + [f"{sg(g[0])} {ci(g[1], g[2])}"])
vm_widths = [2.2, 1.55, 1.45, 1.45, 1.75, 3.7] if len(VM_HEADS) == 3 else [2.3, 1.6] + [1.6] * len(VM_HEADS) + [4.6]
vm_att_bullet = [f"Attention head {MINUS} MLP head: {rng([d_[0] for d_ in vm_att], True)} points; "
                 "every interval includes 0"] if vm_att else []
vm_att_backup_note = (f" The attention head is {f1(min(abs(d_[0]) for d_ in vm_att))} to "
                      f"{f1(max(abs(d_[0]) for d_ in vm_att))} points below the MLP head, and every interval includes "
                      "zero.") if vm_att else ""
slide(f"Backup: VQA-Med 2019 in numbers{vm_status}", [
    table(LEFT, 1.4, vm_widths, vm_rows, size=16, row_h=0.48, align=["left"] + ["right"] * (len(vm_widths) - 1)),
    text(LEFT, 4.15, WIDTH, 2.7, bullets([
        f"Radiology (ImageCLEF 2019): {vm['n_questions']['train']:,} training questions on {vm['n_images']['train']:,} images; "
        f"{vm['n_questions']['test']} test questions in four categories (modality, plane, organ system, abnormality)",
        f"Yes/no questions (only {vm_yn_n}): question-only {rng([VM[e]['yn_q'] for e in ENC])}%, linear head "
        f"{rng([VM[e]['yn_linear'] for e in ENC])}%, MLP head {rng([VM[e]['yn_mlp'] for e in ENC])}%; "
        f"other answers ({vm_ot_n}): linear head {rng([VM[e]['ot_linear'] for e in ENC])}%, MLP head "
        f"{rng([VM[e]['ot_mlp'] for e in ENC])}%",
    ] + vm_att_bullet + [
        f"The test file accepts several answers for {vm_several} of the {vm['n_questions']['test']} test questions; "
        "we score one of them, which is slightly stricter than the challenge",
    ], size=17 if vm_att else 18, after=7 if vm_att else 9) + [
        para("Test accuracy in percent, mean over 10 seeds, longer schedule."
             + ("" if VM_FINAL else " Preliminary: the attention head is still training."), size=14, color=GREY, after=0),
    ]),
], f"""
Backup slide, only if asked. The exact numbers for VQA-Med 2019.
{"" if VM_FINAL else "They are preliminary, because the attention head is still training."}
The question-only head reaches about {round(sum(VM[e]['q'] for e in ENC) / 4)} percent for every encoder, and
the MLP head {whole(vm_mlp)} percent. {ENC_NAME[vm_best]} is the best encoder here.{vm_att_backup_note}
""")

# ================================================================================================
# Backup: VQA-Med 2019 by question category (chart written by code\15_matplotlib_charts.py on 2026-12-09)
# ================================================================================================
CAT_CHART, CAT_CSV = PRES / "chart_vqa_med_by_category.png", PRES / "vqa_med_by_category.csv"
if VM_FINAL and CAT_CHART.exists() and CAT_CSV.exists():
    CAT = list(csv.DictReader(CAT_CSV.open(encoding="utf-8")))
    CATS = ("Modality", "Plane", "Organ", "Abnormality")

    def cat(head, category):
        values = [float(r["mean_percent"]) for r in CAT if r["head"] == head and r["category"] == category]
        assert len(values) == 4, (head, category, len(values))
        return values

    for e in ENC:                                       # the "All" rows are the accuracies used everywhere else
        for head in ("question_only", "linear", "mlp", "attention"):
            row = next(r for r in CAT if r["encoder"] == e and r["head"] == head and r["category"] == "All")
            assert abs(float(row["mean_percent"]) - acc("vqa_med", e, head)) < 0.006, (e, head)
    assert all(int(r["n_questions"]) == 125 for r in CAT if r["category"] in CATS)
    # abnormality answers: counted in the prepared question file
    _vm_rows = load(ROOT / "datasets" / "prepared" / "vqa_med.json")["rows"]
    _train_answers = {r["answer"] for r in _vm_rows["train"]}
    abn_train = len({r["answer"] for r in _vm_rows["train"] if r["content_type"] == "Abnormality"})
    abn_test = [r for r in _vm_rows["test"] if r["content_type"] == "Abnormality"]
    abn_unseen = sum(r["answer"] not in _train_answers for r in abn_test)
    all_unseen = sum(r["answer"] not in _train_answers for r in _vm_rows["test"])
    assert len(abn_test) == 125 and abn_unseen == all_unseen        # every unseen answer is an abnormality
    assert abs(100 * all_unseen / len(_vm_rows["test"]) - err("biomedclip", "vqa_med", "Right answer never seen")) < 0.01
    assert 1400 < abn_train < 1500 and max(cat("mlp", "Abnormality")) < 10
    assert sum(r["answer"] in ("yes", "no") for r in abn_test) < 0.1 * len(abn_test)     # "mostly free-text diagnoses"
    easy = [v for c in CATS[:3] for v in cat("mlp", c)]
    slide("Backup: VQA-Med 2019 by question category", [
        image(CAT_CHART, 0.35, 1.25, 12.63, 4.0,
              "Bar chart of test accuracy on VQA-Med 2019 for the four heads, by question category (modality, plane, "
              "organ, abnormality, all), one panel per encoder; mean over 10 training seeds."),
        text(LEFT, 5.3, WIDTH, 1.6, [
            para("MLP head: " + ", ".join(f"{c.lower()} {rng(cat('mlp', c))}%" for c in CATS), size=17, after=6),
            para("Question-only: " + ", ".join(f"{c.lower()} {rng(cat('question_only', c))}%" for c in CATS),
                 size=17, after=6),
            para(f"Abnormality answers are mostly free-text diagnoses: {abn_unseen} of the {len(abn_test)} test answers never "
                 "occur in training", size=17, after=0),
        ], name="Take-away"),
    ], f"""
Backup slide, only if asked. VQA-Med 2019 by question category, with {len(abn_test)} test questions in each. With
the image, the MLP head reaches {whole(easy)} percent on modality, plane and organ questions. On abnormality
questions it stays below 10 percent. Their answers are mostly free-text diagnoses: almost {round(abn_train, -2):,}
different answers in training, and {abn_unseen} of the {len(abn_test)} test answers never occur in training, so
no head can give them. This is why the overall accuracy stays near {round(sum(vm_mlp) / 4, -1):.0f} percent.
""")

# ------------------------------------------------------------------------------------------------
TITLE = "Evaluating Visual Grounding and Language Bias in Medical Visual Question Answering"
spec = {"title": TITLE, "font": "Calibri", "slides": SLIDES}
(HERE / "deck_spec.json").write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")

# The deck itself is edited by hand since 2026-12-09, so the final VQA-Med 2019 results go into a separate file
# that holds only the slides that changed (build_deck.ps1 refuses to write the user's deck).
UPDATED = [
    "Main result: accuracy of the heads on four datasets",
    "Yes/no questions: a linear head gets nothing from the image",
    "All other answers: here the image helps most",
    "Does attention over image patches help? Attention head vs MLP head",
    "What kinds of error does the MLP head make? (BiomedCLIP)",
    "Backup: VQA-Med 2019 in numbers",
    "Backup: VQA-Med 2019 by question category",
    "Backup: kinds of error of the MLP head (PubMedCLIP)",
    "Backup: kinds of error of the MLP head (OpenAI CLIP)",
    "Backup: kinds of error of the MLP head (SigLIP 2)",
]
if VM_FINAL:
    _by_title = {s["title"]: s for s in SLIDES}
    update = {"title": TITLE + " (updated slides)", "font": "Calibri", "slides": [_by_title[t] for t in UPDATED]}
    (HERE / "deck_spec_updated_slides.json").write_text(json.dumps(update, ensure_ascii=False, indent=1), encoding="utf-8")
    print("updated slides:", len(update["slides"]))

words = [len(s["notes"].split()) for s in SLIDES]
n_spoken = [s["title"] for s in SLIDES].index("References")
marker = len("[HAND-OVER: suggested point to change presenter.]".split())
print("slides:", len(SLIDES), "| spoken slides:", n_spoken, "| spoken words:", sum(words[:n_spoken]) - marker,
      "| words in all notes:", sum(words))
for i, s in enumerate(SLIDES, 1):
    print(f"{i:2d} {words[i - 1]:4d}  {s['title']}")
print("VQA-Med final numbers:", VM_FINAL)
