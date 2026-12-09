"""Shared definitions for the wider benchmark: four frozen encoders and three Med-VQA datasets.

The first part of the project (steps 01 to 03) uses BiomedCLIP on SLAKE only. Steps 04 onward repeat the
same probe (frozen encoder + small MLP) with more encoders and datasets, and add two image tests.
Every model and dataset is pinned to the commit that was current on 2026-12-05.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from slake_common import (FEATURE_DIR, MODEL_DIR, MODEL_REPO, MODEL_REVISION, PROJECT_DIR, RESULT_DIR,
                          SLAKE_DIR, SPLITS, load_english_rows, normalize_text)

DATA_DIR = PROJECT_DIR / "datasets"            # downloaded parquet files, one folder per dataset
PREPARED_DIR = DATA_DIR / "prepared"           # unified question tables and extracted images
BENCH_DIR = RESULT_DIR / "benchmark"           # all new results (the audited SLAKE results stay in results/)

# ---------------------------------------------------------------------------------------------
# Encoders. All are used frozen: one embedding per image and one per question.
# ---------------------------------------------------------------------------------------------
ENCODERS = {
    "biomedclip": {
        "label": "BiomedCLIP", "training_data": "biomedical figure-caption pairs (PMC-15M)",
        "architecture": "ViT-B/16 image tower, PubMedBERT text tower; centre crop",
        "repo": MODEL_REPO, "revision": MODEL_REVISION, "folder": "BiomedCLIP",
        "loader": "open_clip", "context_length": 256,
        "files": ["open_clip_config.json", "open_clip_pytorch_model.bin", "tokenizer.json",
                  "tokenizer_config.json", "vocab.txt", "special_tokens_map.json", "LICENSE.md", "README.md"],
    },
    "pubmedclip": {
        "label": "PubMedCLIP", "training_data": "OpenAI CLIP fine-tuned on radiology figure-caption pairs (ROCO)",
        "architecture": "ViT-B/32 image tower (larger patches), CLIP text tower; centre crop",
        "repo": "flaviagiammarino/pubmed-clip-vit-base-patch32",
        "revision": "26c0c67f6da303ad2a38909130bd35744ea93517", "folder": "PubMedCLIP-ViT-B-32",
        "loader": "transformers", "context_length": 77,
        "files": ["config.json", "preprocessor_config.json", "pytorch_model.bin", "tokenizer.json",
                  "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json", "README.md"],
    },
    "clip": {
        "label": "CLIP (OpenAI)", "training_data": "general web image-text pairs",
        "architecture": "ViT-B/16 image tower, CLIP text tower; centre crop",
        "repo": "timm/vit_base_patch16_clip_224.openai",
        "revision": "977e3dd0ec55ab8da155f2fbeb6b5f54948b6e3d", "folder": "CLIP-ViT-B-16",
        "loader": "open_clip", "context_length": 77,
        "files": ["open_clip_config.json", "open_clip_model.safetensors", "tokenizer.json",
                  "tokenizer_config.json", "vocab.json", "merges.txt", "special_tokens_map.json", "README.md"],
    },
    "siglip2": {
        "label": "SigLIP 2", "training_data": "general web image-text pairs (WebLI)",
        "architecture": "ViT-B/16 image tower, SigLIP text tower; whole image resized, no crop",
        "repo": "timm/ViT-B-16-SigLIP2",
        "revision": "eee10eff6dd8cabae2d7f379d4e8cfcd352030aa", "folder": "SigLIP2-ViT-B-16",
        "loader": "open_clip", "context_length": 64,
        "files": ["open_clip_config.json", "open_clip_model.safetensors", "tokenizer.json",
                  "tokenizer_config.json", "special_tokens_map.json", "README.md"],
    },
}

# ---------------------------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------------------------
DOWNLOADS = {   # Hugging Face dataset repositories (SLAKE was downloaded by hand before)
    "vqa_rad": {"repo": "flaviagiammarino/vqa-rad", "revision": "bcf91e7654fb9d51c8ab6a5b82cacf3fafd2fae9",
                "folder": "vqa-rad"},
    "path_vqa": {"repo": "flaviagiammarino/path-vqa", "revision": "1685832883334b5bb5beaf4e4b333fdeecaa4ad9",
                 "folder": "path-vqa"},
}

DATASETS = {
    "slake": {"label": "SLAKE", "images": "CT, MRI, X-ray"},
    "vqa_rad": {"label": "VQA-RAD", "images": "CT, MRI, X-ray"},
    "path_vqa": {"label": "PathVQA", "images": "pathology"},
    # the split that is distributed with VQA-RAD, kept only to show what shared images do to the score
    "vqa_rad_official": {"label": "VQA-RAD (distributed split)", "images": "CT, MRI, X-ray"},
    # added on 2026-12-08: the ImageCLEF 2019 challenge set (zenodo.org/records/10499039, CC BY 4.0)
    "vqa_med": {"label": "VQA-Med 2019", "images": "radiology (CT, MRI, X-ray, ultrasound and others)"},
}
MAIN_DATASETS = ("slake", "vqa_rad", "path_vqa", "vqa_med")     # every dataset the steps are run on
FIGURE_DATASETS = ("slake", "vqa_rad", "path_vqa")               # the three in the figures of steps 9 and 14


def load_rows(dataset):
    """Return {split: [row, ...]} with the same fields for every dataset.

    row = {"qid", "img_name", "question", "answer", "answer_type"} (+ the SLAKE labels for SLAKE).
    Questions and answers are lower-cased with collapsed whitespace. "img_name" identifies the image.
    """
    if dataset == "slake":
        return {split: load_english_rows(split) for split in SPLITS}
    with open(PREPARED_DIR / f"{dataset}.json", encoding="utf-8") as f:
        return json.load(f)["rows"]


def image_path(dataset, img_name):
    if dataset == "slake":
        return SLAKE_DIR / "imgs" / img_name
    base = "vqa_rad" if dataset.startswith("vqa_rad") else dataset
    return PREPARED_DIR / f"{base}_images" / img_name


def feature_file(dataset, encoder):
    base = "vqa_rad" if dataset.startswith("vqa_rad") else dataset     # both VQA-RAD splits share the images
    return FEATURE_DIR / f"{base}__{encoder}.npz"


def use_project_hf_cache(offline=True):
    """Keep every Hugging Face file inside the project folder (call before importing the libraries).

    offline=True: the weights are already local, so loading a model never goes online.
    """
    os.environ.setdefault("HF_HOME", str(MODEL_DIR / "hf_home"))
    if offline:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")


# ---------------------------------------------------------------------------------------------
# One interface for the four encoders
# ---------------------------------------------------------------------------------------------
class Encoder:
    """A frozen image-text encoder. images() and texts() return one embedding per input (not yet unit length)."""

    BATCH_SIZE = 64

    def __init__(self, key, device):
        import torch
        self.torch, self.key, self.device = torch, key, device
        enc = ENCODERS[key]
        folder = MODEL_DIR / enc["folder"]
        self.context_length = enc["context_length"]
        self.loader = enc["loader"]
        if self.loader == "open_clip":
            import open_clip
            self.model, self.preprocess = open_clip.create_model_from_pretrained(f"local-dir:{folder}", device=device)
            self.tokenizer = open_clip.get_tokenizer(f"local-dir:{folder}")
        else:   # PubMedCLIP is published in the transformers format
            from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast
            self.model = CLIPModel.from_pretrained(folder).to(device)
            self.processor = CLIPImageProcessor.from_pretrained(folder)
            self.tokenizer = CLIPTokenizerFast.from_pretrained(folder)
        self.model.eval()

    def images(self, pil_images):
        """pil_images: list of PIL images (any mode). Returns a float32 array [n, dim]."""
        torch, out = self.torch, []
        with torch.no_grad():
            for start in range(0, len(pil_images), self.BATCH_SIZE):
                batch = [im.convert("RGB") for im in pil_images[start:start + self.BATCH_SIZE]]
                if self.loader == "open_clip":
                    x = torch.stack([self.preprocess(im) for im in batch]).to(self.device)
                    emb = self.model.encode_image(x)
                else:
                    x = self.processor(images=batch, return_tensors="pt")["pixel_values"].to(self.device)
                    emb = self.model.visual_projection(self.model.vision_model(pixel_values=x).pooler_output)
                out.append(emb.float().cpu())
        return torch.cat(out).numpy().astype("float32")

    def texts(self, strings):
        """strings: list of str. Longer texts are cut at the encoder's context length. Returns [n, dim]."""
        torch, out = self.torch, []
        with torch.no_grad():
            for start in range(0, len(strings), self.BATCH_SIZE):
                batch = list(strings[start:start + self.BATCH_SIZE])
                if self.loader == "open_clip":
                    tokens = self.tokenizer(batch, context_length=self.context_length).to(self.device)
                    emb = self.model.encode_text(tokens)
                else:
                    tokens = self.tokenizer(batch, padding="max_length", truncation=True,
                                            max_length=self.context_length, return_tensors="pt").to(self.device)
                    pooled = self.model.text_model(input_ids=tokens["input_ids"],
                                                   attention_mask=tokens["attention_mask"]).pooler_output
                    emb = self.model.text_projection(pooled)
                out.append(emb.float().cpu())
        return torch.cat(out).numpy().astype("float32")
