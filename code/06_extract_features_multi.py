"""
Step 6. Embed the images and questions of every dataset with every frozen encoder.

Same procedure as step 1, repeated for 4 encoders x 3 datasets. Each result is saved as
    features\\<dataset>__<encoder>.npz    (image_names, image_emb, questions, question_emb)

Checks written to features\\extraction_info_benchmark.json:
  * zero-shot recognition of CT / MRI / X-ray on the SLAKE images, which shows that the weights of each
    encoder really loaded (a randomly initialised encoder would be near 33%);
  * the BiomedCLIP embeddings of SLAKE are compared with the ones saved by step 1;
  * how many questions are as long as, or longer than, the encoder's text limit (those are cut off).

Run from the FinalProject folder (after steps 4 and 5):
    .venv\\Scripts\\python.exe code\\06_extract_features_multi.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import (ENCODERS, FEATURE_DIR, MAIN_DATASETS, Encoder, feature_file, image_path, load_rows,
                          use_project_hf_cache)

use_project_hf_cache()
import numpy as np
import torch
from PIL import Image

PROMPTS = {"CT": "this is a photo of a computed tomography (CT) scan",
           "MRI": "this is a photo of a magnetic resonance imaging (MRI) scan",
           "X-Ray": "this is a photo of an X-ray radiograph"}


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def collect(dataset):
    """All images and questions of a dataset. VQA-RAD is used with two splits of the same questions."""
    names = [dataset, "vqa_rad_official"] if dataset == "vqa_rad" else [dataset]
    rows = [r for name in names for split_rows in load_rows(name).values() for r in split_rows]
    return rows, sorted({r["img_name"] for r in rows}), sorted({r["question"] for r in rows})


def questions_at_limit(encoder, questions):
    """Number of questions whose tokens fill the whole text window (these may have been cut off)."""
    n = 0
    for start in range(0, len(questions), 256):
        batch = questions[start:start + 256]
        if encoder.loader == "open_clip":
            tokens = encoder.tokenizer(batch, context_length=encoder.context_length)
            n += int((tokens[:, -1] != 0).sum())          # padding id is 0 in the three open_clip tokenizers
        else:
            mask = encoder.tokenizer(batch, padding="max_length", truncation=True,
                                     max_length=encoder.context_length, return_tensors="pt")["attention_mask"]
            n += int((mask.sum(1) == encoder.context_length).sum())
    return n


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info_path = FEATURE_DIR / "extraction_info_benchmark.json"
    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    for key in ENCODERS:
        encoder = None
        for dataset in MAIN_DATASETS:
            out = feature_file(dataset, key)
            if out.exists() and f"{dataset}__{key}" in info:
                continue
            if encoder is None:
                encoder = Encoder(key, device)
            start = time.time()
            rows, image_names, questions = collect(dataset)
            image_emb = []
            for i in range(0, len(image_names), Encoder.BATCH_SIZE):      # open one batch of images at a time
                batch = [Image.open(image_path(dataset, n)) for n in image_names[i:i + Encoder.BATCH_SIZE]]
                image_emb.append(encoder.images(batch))
            image_emb = np.concatenate(image_emb)
            question_emb = encoder.texts(questions)
            assert np.isfinite(image_emb).all() and np.isfinite(question_emb).all()
            np.savez(out, image_names=np.array(image_names), image_emb=image_emb,
                     questions=np.array(questions), question_emb=question_emb)
            entry = {"n_images": len(image_names), "n_questions": len(questions),
                     "embedding_dim": int(image_emb.shape[1]), "context_length": encoder.context_length,
                     "questions_at_text_limit": questions_at_limit(encoder, questions),
                     "seconds": round(time.time() - start, 1)}

            if dataset == "slake":
                modality_of = {r["img_name"]: r["modality"] for r in rows}
                text = unit(encoder.texts(list(PROMPTS.values())))
                guess = np.array(list(PROMPTS))[(unit(image_emb) @ text.T).argmax(1)]
                truth = np.array([modality_of[n] for n in image_names])
                entry["zero_shot_modality_accuracy"] = float((guess == truth).mean())
                if key == "biomedclip":      # must agree with the embeddings of step 1
                    old = np.load(FEATURE_DIR / "slake_biomedclip_features.npz")
                    assert old["image_names"].tolist() == image_names and old["questions"].tolist() == questions
                    entry["max_abs_difference_to_step_1"] = float(max(
                        np.abs(old["image_emb"] - image_emb).max(), np.abs(old["question_emb"] - question_emb).max()))
            info[f"{dataset}__{key}"] = entry
            info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
            print(f"{dataset:9s} {key:11s} {entry}")
        del encoder
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
