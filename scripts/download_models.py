"""Prefetch the two checkpoints used by the study.

  python -m scripts.download_models            # both, fp16 where available
  python -m scripts.download_models --model sd15

Kept separate from `countprobe.generate` so that the download can run while the
GPU environment is still being set up, and so a failed download is a separate,
resumable step.  Weights are cached under $HF_HOME (repo-local by default, see
`scripts/_env.sh`), never in the git tree.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

REPOS = {
    # SD1.5 ships fp32 safetensors only; the pipeline is cast to fp16 on CUDA anyway.
    "sd15": (
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        ["model_index.json", "*.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*",
         "unet/*.safetensors", "unet/*.json", "vae/*.safetensors", "vae/*.json",
         "text_encoder/*.safetensors", "text_encoder/*.json",
         "text_encoder_2/*.safetensors", "text_encoder_2/*.json",
         "feature_extractor/*"],
    ),
    # SDXL base is loaded with variant="fp16": only the fp16 weights are needed.
    "sdxl": (
        "stabilityai/stable-diffusion-xl-base-1.0",
        ["model_index.json", "*.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*",
         "unet/*.fp16.safetensors", "unet/*.json", "vae/*.fp16.safetensors", "vae/*.json",
         "text_encoder/*.fp16.safetensors", "text_encoder/*.json",
         "text_encoder_2/*.fp16.safetensors", "text_encoder_2/*.json"],
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(REPOS) + ["all"], default="all")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download

    keys = sorted(REPOS) if args.model == "all" else [args.model]
    for key in keys:
        repo, patterns = REPOS[key]
        print(f"==> {key}: {repo}", flush=True)
        path = snapshot_download(repo, allow_patterns=patterns, max_workers=8)
        size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e9
        print(f"    cached at {path} ({size:.2f} GB)", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
