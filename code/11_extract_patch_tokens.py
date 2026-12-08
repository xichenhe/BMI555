"""
Step 11. Patch tokens: the image as a grid of vectors instead of one pooled vector.

Steps 6 to 10 give the answer head one embedding per image. Here every image is encoded again and the
encoder's last-layer tokens at the patch positions are kept: 14 x 14 = 196 tokens for the ViT-B/16
encoders (BiomedCLIP, CLIP, SigLIP 2) and 7 x 7 = 49 for PubMedCLIP (ViT-B/32). Each token has 768
numbers. They are taken after the encoder's last LayerNorm and before its pooling and projection:

    BiomedCLIP, SigLIP 2 (timm trunk)  trunk.forward_features(x) without the class token (SigLIP 2 has none)
    CLIP (open_clip ViT)               the tokens after ln_post, without the class token
    PubMedCLIP (transformers)          post_layernorm applied to last_hidden_state, without the class token
                                       (transformers applies that norm to the class token only; the open_clip
                                       ViT applies it to every token, so this keeps the two CLIP models alike)

The pooled embedding comes out of the same forward pass and is compared with the stored embedding of
step 6: they must agree, which shows that the images were prepared and encoded in the same way.

Results:  features\\<dataset>__<encoder>__tokens.npy   float16, [images, tokens, 768], images in the
                                                      order of image_names in features\\<dataset>__<encoder>.npz
          features\\token_info.json                     shapes and checks

Run from the FinalProject folder (after step 6):
    .venv\\Scripts\\python.exe code\\11_extract_patch_tokens.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import (ENCODERS, FEATURE_DIR, MAIN_DATASETS, Encoder, feature_file, image_path,
                          use_project_hf_cache)

use_project_hf_cache()
import numpy as np
import torch
from PIL import Image

INFO_PATH = FEATURE_DIR / "token_info.json"


def token_file(dataset, encoder):
    """Both VQA-RAD splits share the images, so they share the tokens too (as in feature_file)."""
    return feature_file(dataset, encoder).with_name(feature_file(dataset, encoder).stem + "__tokens.npy")


class TokenEncoder(Encoder):
    """The frozen encoder of step 6, returning the patch tokens next to the pooled embedding."""

    def images_and_tokens(self, pil_images):
        """Returns (pooled [n, dim], tokens [n, patches, 768]) as float32 arrays."""
        torch_, pooled_out, token_out = self.torch, [], []
        with torch_.no_grad():
            for start in range(0, len(pil_images), self.BATCH_SIZE):
                batch = [im.convert("RGB") for im in pil_images[start:start + self.BATCH_SIZE]]
                if self.loader == "open_clip":
                    x = torch_.stack([self.preprocess(im) for im in batch]).to(self.device)
                    visual = self.model.visual
                    visual.output_tokens = True
                    try:
                        out = visual(x)
                    finally:
                        visual.output_tokens = False
                    if isinstance(out, dict):        # timm trunk: tokens after the trunk's final norm
                        pooled, tokens = out["pooled"], out["patch_tokens"]
                    else:                            # open_clip ViT: tokens after ln_post
                        pooled, tokens = out
                else:
                    x = self.processor(images=batch, return_tensors="pt")["pixel_values"].to(self.device)
                    vision = self.model.vision_model(pixel_values=x)
                    pooled = self.model.visual_projection(vision.pooler_output)
                    tokens = self.model.vision_model.post_layernorm(vision.last_hidden_state[:, 1:])
                pooled_out.append(pooled.float().cpu())
                token_out.append(tokens.float().cpu())
        return torch_.cat(pooled_out).numpy(), torch_.cat(token_out).numpy()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    info = json.loads(INFO_PATH.read_text(encoding="utf-8")) if INFO_PATH.exists() else {}
    for key in ENCODERS:
        encoder = None
        for dataset in MAIN_DATASETS:
            out = token_file(dataset, key)
            name = f"{dataset}__{key}"
            if out.exists() and name in info:
                continue
            if encoder is None:
                encoder = TokenEncoder(key, device)
            start = time.time()
            stored = np.load(feature_file(dataset, key))
            image_names = stored["image_names"].tolist()
            tokens, largest_pooled_difference, largest_rounding = None, 0.0, 0.0
            for i in range(0, len(image_names), Encoder.BATCH_SIZE):      # one batch of images at a time
                batch = [Image.open(image_path(dataset, n)) for n in image_names[i:i + Encoder.BATCH_SIZE]]
                pooled, tok = encoder.images_and_tokens(batch)
                assert np.isfinite(tok).all() and np.abs(tok).max() < 6e4, name     # fits in float16
                if tokens is None:
                    tokens = np.lib.format.open_memmap(out, mode="w+", dtype=np.float16,
                                                       shape=(len(image_names), *tok.shape[1:]))
                tokens[i:i + len(batch)] = tok.astype(np.float16)
                largest_pooled_difference = max(largest_pooled_difference,
                                                 float(np.abs(pooled - stored["image_emb"][i:i + len(batch)]).max()))
                largest_rounding = max(largest_rounding, float(np.abs(tok.astype(np.float16) - tok).max()))
            tokens.flush()
            n_tokens = tokens.shape[1]
            grid = int(round(n_tokens ** 0.5))
            assert grid * grid == n_tokens, name
            info[name] = {"n_images": len(image_names), "n_tokens": n_tokens, "grid": grid,
                          "token_dim": int(tokens.shape[2]),
                          "max_abs_difference_pooled_vs_step_6": largest_pooled_difference,
                          "max_abs_float16_rounding": largest_rounding,
                          "file_mb": round(out.stat().st_size / 2 ** 20, 1), "seconds": round(time.time() - start, 1)}
            del tokens
            INFO_PATH.write_text(json.dumps(info, indent=2), encoding="utf-8")
            print(f"{dataset:9s} {key:11s} {info[name]}", flush=True)
        del encoder
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
