"""
Step 4. Download the extra encoders and datasets of the wider benchmark, each pinned to one commit.

  models\\<folder>      the three extra encoders (BiomedCLIP is fetched by step 1)
  datasets\\<folder>    VQA-RAD and PathVQA as parquet files

Only the files that are needed are fetched (one copy of the weights, no TensorFlow or Flax duplicates).

Run from the FinalProject folder:
    .venv\\Scripts\\python.exe code\\04_download_assets.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_common import DATA_DIR, DOWNLOADS, ENCODERS, MODEL_DIR, use_project_hf_cache

use_project_hf_cache(offline=False)
from huggingface_hub import snapshot_download


def main():
    for key, enc in ENCODERS.items():
        target = MODEL_DIR / enc["folder"]
        snapshot_download(enc["repo"], revision=enc["revision"], local_dir=target,
                          allow_patterns=enc["files"], token=False)
        size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file() and ".cache" not in p.parts)
        print(f"{key:12s} {enc['repo']}  ->  {target}  ({size / 1e6:.0f} MB)")
    for key, ds in DOWNLOADS.items():
        target = DATA_DIR / ds["folder"]
        snapshot_download(ds["repo"], repo_type="dataset", revision=ds["revision"], local_dir=target,
                          allow_patterns=["data/*.parquet", "README.md"], token=False)
        size = sum(p.stat().st_size for p in target.rglob("*.parquet"))
        print(f"{key:12s} {ds['repo']}  ->  {target}  ({size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
