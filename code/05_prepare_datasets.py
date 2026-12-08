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

Run from the FinalProject folder (after step 4):
    .venv\\Scripts\\python.exe code\\05_prepare_datasets.py
"""
import hashlib
import json
import sys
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


if __name__ == "__main__":
    PREPARED_DIR.mkdir(parents=True, exist_ok=True)
    prepare_vqa_rad()
    prepare_path_vqa()
