"""Shared paths and data loading for the SLAKE language-bias experiments (BMI 555 final project)."""
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
SLAKE_DIR = PROJECT_DIR / "Slake" / "Slake1.0"
MODEL_DIR = PROJECT_DIR / "models"
FEATURE_DIR = PROJECT_DIR / "features"
RESULT_DIR = PROJECT_DIR / "results"

SPLITS = ("train", "validate", "test")

# BiomedCLIP checkpoint named in the proposal, pinned to the commit that was current on 2026-12-05.
MODEL_REPO = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
MODEL_REVISION = "9f341de24bfb00180f1b847274256e9b65a3a32e"


def normalize_text(text):
    """Lower-case and collapse whitespace, so 'Yes ' and 'yes' are the same answer."""
    return " ".join(str(text).strip().lower().split())


def load_english_rows(split):
    """Return the English question-answer rows of one official SLAKE split.

    Each row keeps the fields used later: image, question, answer and the SLAKE labels
    (answer_type OPEN/CLOSED, content_type, base_type vqa/kvqa, modality, location).
    """
    with open(SLAKE_DIR / f"{split}.json", encoding="utf-8") as f:
        rows = json.load(f)
    out = []
    for r in rows:
        if r["q_lang"] != "en":
            continue
        out.append({
            "qid": int(r["qid"]),
            "img_name": r["img_name"],
            "question": normalize_text(r["question"]),
            "answer": normalize_text(r["answer"]),
            "answer_type": r["answer_type"],
            "content_type": r["content_type"],
            "base_type": r["base_type"],
            "modality": r["modality"],
            "location": r["location"],
        })
    return out
