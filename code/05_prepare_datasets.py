"""
Step 5. Turn VQA-RAD and PathVQA into the same simple question table that is used for SLAKE.

For each dataset this writes
    datasets\\prepared\\<name>.json         {"rows": {"train": [...], "validate": [...], "test": [...]}, "info": {...}}
    datasets\\prepared\\<name>_images\\      one file per distinct image, named by a hash of its bytes

Two things are checked here because they decide whether a test score means anything:
  * Images are identified by their content, so the same picture stored twice counts once.
  * Images shared between the training and the test split are counted. In the split that is distributed
    with VQA-RAD almost every test image is also a training image, so a model can remember the image.
    The benchmark therefore uses a new split of VQA-RAD in which no image is shared ("vqa_rad"), and keeps
    the distributed split only as a comparison ("vqa_rad_official").

Neither dataset labels its questions as open or closed, so "closed" means here: the answer is yes or no.

VQA-Med 2019 (added on 2026-12-08) is read from the three zip files of zenodo.org/records/10499039, put by
hand into datasets\\vqa-med-2019 (training 138 MB, validation 22 MB, test 21 MB; CC BY 4.0). Its distributed
training / validation / test split is kept. Every question has one of four categories (Modality, Plane,
Organ, Abnormality), stored as "content_type" like the question topics of SLAKE. The test file accepts
several answers for some questions ("#" separates alternatives, a part in round brackets is optional).
The benchmark scores one answer per question, so one accepted answer is chosen as the label (the first
one that also occurs as a training answer, otherwise the first one) and all accepted answers are kept in
"answer_alternatives".

Run from the FinalProject folder (after step 4):
    .venv\\Scripts\\python.exe code\\05_prepare_datasets.py              all datasets
    .venv\\Scripts\\python.exe code\\05_prepare_datasets.py vqa_med      only the named ones
"""
import hashlib
import io
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import DATA_DIR, DOWNLOADS, PREPARED_DIR, normalize_text

SPLIT_SEED = 555                       # fixed seed for the two new VQA-RAD splits
DISJOINT_SHARES = (0.6, 0.2, 0.2)      # train / validate / test share of the VQA-RAD images
OFFICIAL_VALIDATION_SHARE = 0.15       # part of the distributed training questions used for validation


def read_split(dataset, split, image_dir):
    """Read all parquet files of one split. Returns rows and writes each distinct image once."""
    folder = DATA_DIR / DOWNLOADS[dataset]["folder"] / "data"
    rows = []
    for file in sorted(folder.glob(f"{split}-*.parquet")):
        for r in pq.read_table(file).to_pylist():
            data = r["image"]["bytes"]
            name = hashlib.sha1(data).hexdigest()[:16] + ".jpg"      # every image in both datasets is a JPEG
            if not (image_dir / name).exists():
                (image_dir / name).write_bytes(data)
            answer = normalize_text(r["answer"])
            rows.append({"qid": f"{split}-{len(rows)}", "img_name": name,
                         "question": normalize_text(r["question"]), "answer": answer,
                         "answer_type": "CLOSED" if answer in ("yes", "no") else "OPEN"})
    return rows


def describe(rows_by_split):
    """Counts that go into the report."""
    images = {s: {r["img_name"] for r in rows} for s, rows in rows_by_split.items()}
    train_answers = {r["answer"] for r in rows_by_split["train"]}
    train_questions = {r["question"] for r in rows_by_split["train"]}
    test = rows_by_split["test"]
    return {
        "n_questions": {s: len(rows) for s, rows in rows_by_split.items()},
        "n_images": {s: len(v) for s, v in images.items()},
        "test_images_also_in_train": len(images["test"] & images["train"]),
        "validate_images_also_in_train": len(images["validate"] & images["train"]),
        "test_images_also_in_validate": len(images["test"] & images["validate"]),
        "answer_vocabulary": len(train_answers),
        "test_closed_share": float(np.mean([r["answer_type"] == "CLOSED" for r in test])),
        "test_answers_in_train_vocabulary": float(np.mean([r["answer"] in train_answers for r in test])),
        "test_questions_seen_in_train": float(np.mean([r["question"] in train_questions for r in test])),
    }


def save(name, rows_by_split, extra):
    info = {**describe(rows_by_split), **extra}
    with open(PREPARED_DIR / f"{name}.json", "w", encoding="utf-8") as f:
        json.dump({"info": info, "rows": rows_by_split}, f)
    print(f"\n{name}")
    for k, v in info.items():
        print(f"   {k}: {v}")


def drop_duplicates(rows):
    """Remove repeated (image, question, answer) rows, keeping the first."""
    seen, out = set(), []
    for r in rows:
        key = (r["img_name"], r["question"], r["answer"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def prepare_path_vqa():
    image_dir = PREPARED_DIR / "path_vqa_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = {"train": read_split("path_vqa", "train", image_dir),
            "validate": read_split("path_vqa", "validation", image_dir),
            "test": read_split("path_vqa", "test", image_dir)}
    # The distributed split shares no image between training and test. An image that is in both the
    # training and the validation split is kept in training only.
    train_images = {r["img_name"] for r in rows["train"]}
    n_before = len(rows["validate"])
    rows["validate"] = [r for r in rows["validate"] if r["img_name"] not in train_images]
    save("path_vqa", rows, {"split": "distributed train / validation / test",
                            "validation_questions_removed_because_image_is_in_train": n_before - len(rows["validate"])})


def prepare_vqa_rad():
    image_dir = PREPARED_DIR / "vqa_rad_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    train = read_split("vqa_rad", "train", image_dir)
    test = read_split("vqa_rad", "test", image_dir)
    rng = np.random.default_rng(SPLIT_SEED)

    # (a) the distributed split; part of its training questions is set aside for validation
    order = rng.permutation(len(train))
    n_val = round(OFFICIAL_VALIDATION_SHARE * len(train))
    val_idx = set(order[:n_val].tolist())
    official = {"train": [r for i, r in enumerate(train) if i not in val_idx],
                "validate": [r for i, r in enumerate(train) if i in val_idx], "test": test}
    save("vqa_rad_official", official,
         {"split": "distributed train / test; validation = random 15% of the training questions"})

    # (b) a split in which no image is shared: all questions are pooled and the IMAGES are divided
    pooled = drop_duplicates([{**r, "qid": f"pool-{i}"} for i, r in enumerate(train + test)])
    images = sorted({r["img_name"] for r in pooled})
    images = [images[i] for i in rng.permutation(len(images))]
    n_train = round(DISJOINT_SHARES[0] * len(images))
    n_val = round(DISJOINT_SHARES[1] * len(images))
    part = {name: "train" if i < n_train else "validate" if i < n_train + n_val else "test"
            for i, name in enumerate(images)}
    disjoint = {s: [r for r in pooled if part[r["img_name"]] == s] for s in ("train", "validate", "test")}
    save("vqa_rad", disjoint,
         {"split": "new split by image, 60% / 20% / 20% of the images, seed 555",
          "duplicate_rows_removed": len(train) + len(test) - len(pooled),
          "questions_per_image_mean": float(np.mean(list(Counter(r["img_name"] for r in pooled).values())))})


VQA_MED_FOLDER = "vqa-med-2019"
VQA_MED_CATEGORIES = {"C1_Modality": "Modality", "C2_Plane": "Plane", "C3_Organ": "Organ",
                      "C4_Abnormality": "Abnormality"}


def accepted_answers(reference):
    """Every answer the VQA-Med test file accepts for one question, as written first.

    "#" separates alternative answers. Round brackets mark a part that may be left out; the training
    answers contain literal brackets too, e.g. "arteriovenous malformation (avm)", so the text as written
    is kept as well."""
    out = []
    for alternative in reference.split("#"):
        for candidate in (alternative, alternative.replace("(", " ").replace(")", " "),
                          re.sub(r"\([^)]*\)", " ", alternative)):
            candidate = normalize_text(candidate)
            if candidate and candidate not in out:
                out.append(candidate)
    return out


def prepare_vqa_med():
    source = DATA_DIR / VQA_MED_FOLDER
    image_dir = PREPARED_DIR / "vqa_med_images"
    image_dir.mkdir(parents=True, exist_ok=True)

    def store(data):
        """Write an image once, named by a hash of its bytes like the other datasets."""
        assert data[:2] == b"\xff\xd8", "every VQA-Med image is a JPEG"
        name = hashlib.sha1(data).hexdigest()[:16] + ".jpg"
        if not (image_dir / name).exists():
            (image_dir / name).write_bytes(data)
        return name

    def row(split, rows, name, question, answer, category):
        answer = normalize_text(answer)
        return {"qid": f"{split}-{len(rows)}", "img_name": name, "question": normalize_text(question),
                "answer": answer, "answer_type": "CLOSED" if answer in ("yes", "no") else "OPEN",
                "content_type": category}

    rows = {}
    for split, zip_name, tag, image_folder in (
            ("train", "ImageClef-2019-VQA-Med-Training.zip", "train", "Train_images"),
            ("validate", "ImageClef-2019-VQA-Med-Validation.zip", "val", "Val_images")):
        root = zip_name[:-len(".zip")]
        rows[split], names = [], {}
        with zipfile.ZipFile(source / zip_name) as zf:
            for file, category in VQA_MED_CATEGORIES.items():
                text = zf.read(f"{root}/QAPairsByCategory/{file}_{tag}.txt").decode("utf-8")
                for line in text.splitlines():
                    if not line.strip():
                        continue
                    image_id, question, answer = line.split("|")
                    if image_id not in names:
                        names[image_id] = store(zf.read(f"{root}/{image_folder}/{image_id}.jpg"))
                    rows[split].append(row(split, rows[split], names[image_id], question, answer, category))

    train_answers = {r["answer"] for r in rows["train"]}
    rows["test"], several = [], 0
    with zipfile.ZipFile(source / "VQAMed2019Test.zip") as zf:
        images = zipfile.ZipFile(io.BytesIO(zf.read("VQAMed2019Test/VQAMed2019_Test_Images.zip")))
        text = zf.read("VQAMed2019Test/VQAMed2019_Test_Questions_w_Ref_Answers.txt").decode("utf-8")
        for line in text.splitlines():
            if not line.strip():
                continue
            image_id, category, question, reference = line.split("|")
            accepted = accepted_answers(reference)
            label = next((a for a in accepted if a in train_answers), accepted[0])
            name = store(images.read(f"VQAMed2019_Test_Images/{image_id}.jpg"))
            rows["test"].append({**row("test", rows["test"], name, question, label, category.capitalize()),
                                 "answer_alternatives": accepted})
            several += len(accepted) > 1
    assert {r["content_type"] for s in rows.values() for r in s} == set(VQA_MED_CATEGORIES.values())

    by_category = {s: dict(Counter(r["content_type"] for r in split_rows)) for s, split_rows in rows.items()}
    test = rows["test"]
    save("vqa_med", rows, {
        "split": "distributed train / validation / test (zenodo.org/records/10499039)",
        "questions_by_category": by_category,
        "test_questions_with_several_accepted_answers": several,
        "test_answers_in_train_vocabulary_by_category": {
            c: float(np.mean([r["answer"] in train_answers for r in test if r["content_type"] == c]))
            for c in VQA_MED_CATEGORIES.values()},
        "test_closed_share_by_category": {
            c: float(np.mean([r["answer_type"] == "CLOSED" for r in test if r["content_type"] == c]))
            for c in VQA_MED_CATEGORIES.values()}})


if __name__ == "__main__":
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    steps = {"vqa_rad": prepare_vqa_rad, "path_vqa": prepare_path_vqa, "vqa_med": prepare_vqa_med}
    unknown = [name for name in sys.argv[1:] if name not in steps]
    assert not unknown, f"unknown dataset: {unknown}; choose from {list(steps)}"
    for name in (sys.argv[1:] or steps):
        steps[name]()
