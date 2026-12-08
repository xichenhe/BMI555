"""
Step 1. Embed every SLAKE image and every English question with the frozen BiomedCLIP encoders.

BiomedCLIP is never trained here. It is run once, and the 512-dimensional image and question
embeddings are saved so that the small answer classifiers in step 2 train in seconds.

Run from the FinalProject folder:
    .venv\\Scripts\\python.exe code\\01_extract_features.py
"""
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from slake_common import (FEATURE_DIR, MODEL_DIR, MODEL_REPO, MODEL_REVISION, SLAKE_DIR, SPLITS,
                          load_english_rows)

# Keep every Hugging Face download inside the project folder (must be set before the imports below).
os.environ.setdefault("HF_HOME", str(MODEL_DIR / "hf_home"))

import numpy as np
import open_clip
import torch
from huggingface_hub import snapshot_download
from PIL import Image

BATCH_SIZE = 64
CONTEXT_LENGTH = 256  # BiomedCLIP's text encoder was trained with 256 tokens


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    FEATURE_DIR.mkdir(exist_ok=True)

    # ---- 1. Download (once) and load the pinned BiomedCLIP checkpoint -------------------------
    local_model = MODEL_DIR / "BiomedCLIP"
    snapshot_download(
        MODEL_REPO, revision=MODEL_REVISION, local_dir=local_model,
        allow_patterns=["open_clip_config.json", "open_clip_pytorch_model.bin", "tokenizer.json",
                        "tokenizer_config.json", "vocab.txt", "special_tokens_map.json",
                        "LICENSE.md", "README.md"])
    model, preprocess = open_clip.create_model_from_pretrained(f"local-dir:{local_model}", device=device)
    tokenizer = open_clip.get_tokenizer(f"local-dir:{local_model}")
    model.eval()

    # ---- 2. Collect the images and questions used by the English QA pairs ---------------------
    rows = [r for split in SPLITS for r in load_english_rows(split)]
    image_names = sorted({r["img_name"] for r in rows})
    questions = sorted({r["question"] for r in rows})
    modality_of = {r["img_name"]: r["modality"] for r in rows}
    print(f"{len(rows)} English QA pairs, {len(image_names)} images, {len(questions)} unique questions")

    # ---- 3. Encode ----------------------------------------------------------------------------
    image_emb, question_emb = [], []
    with torch.no_grad():
        for start in range(0, len(image_names), BATCH_SIZE):
            batch = [preprocess(Image.open(SLAKE_DIR / "imgs" / name).convert("RGB"))
                     for name in image_names[start:start + BATCH_SIZE]]
            image_emb.append(model.encode_image(torch.stack(batch).to(device)).float().cpu())
        for start in range(0, len(questions), BATCH_SIZE):
            tokens = tokenizer(questions[start:start + BATCH_SIZE], context_length=CONTEXT_LENGTH)
            question_emb.append(model.encode_text(tokens.to(device)).float().cpu())
    image_emb = torch.cat(image_emb).numpy()
    question_emb = torch.cat(question_emb).numpy()
    assert np.isfinite(image_emb).all() and np.isfinite(question_emb).all()

    # ---- 4. Check that the weights really loaded: zero-shot modality recognition ---------------
    # A correctly loaded BiomedCLIP should tell CT, MRI and X-ray apart without any training.
    prompts = {"CT": "this is a photo of a computed tomography (CT) scan",
               "MRI": "this is a photo of a magnetic resonance imaging (MRI) scan",
               "X-Ray": "this is a photo of an X-ray radiograph"}
    with torch.no_grad():
        text = model.encode_text(tokenizer(list(prompts.values()), context_length=CONTEXT_LENGTH).to(device))
        text = torch.nn.functional.normalize(text.float(), dim=-1).cpu().numpy()
    img_unit = image_emb / np.linalg.norm(image_emb, axis=1, keepdims=True)
    zero_shot = np.array(list(prompts))[(img_unit @ text.T).argmax(1)]
    truth = np.array([modality_of[name] for name in image_names])
    zero_shot_acc = float((zero_shot == truth).mean())
    print(f"zero-shot modality accuracy over {len(image_names)} images: {zero_shot_acc:.3f}")

    # ---- 5. Save ------------------------------------------------------------------------------
    np.savez(FEATURE_DIR / "slake_biomedclip_features.npz",
             image_names=np.array(image_names), image_emb=image_emb.astype(np.float32),
             questions=np.array(questions), question_emb=question_emb.astype(np.float32))
    info = {
        "model_repo": MODEL_REPO, "model_revision": MODEL_REVISION,
        "weights_sha256": sha256_of(local_model / "open_clip_pytorch_model.bin"),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "torch": torch.__version__, "open_clip": open_clip.__version__,
        "n_qa_pairs": len(rows), "n_images": len(image_names), "n_questions": len(questions),
        "embedding_dim": int(image_emb.shape[1]), "context_length": CONTEXT_LENGTH,
        "zero_shot_modality_accuracy": zero_shot_acc,
    }
    with open(FEATURE_DIR / "extraction_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print("saved", FEATURE_DIR / "slake_biomedclip_features.npz")


if __name__ == "__main__":
    main()
