"""Generate the CountProbe image bank.

Usage:
  python -m countprobe.generate --model sd15 --limit 12 --seeds 2 --out results/pilot
  python -m countprobe.generate --model sdxl --size 768 --out results/main

Writes one PNG per (prompt, seed) plus a JSONL manifest with everything needed to
re-run the analysis. Existing images are skipped, so the command is restartable.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from countprobe.prompts import build_prompts, seeds_for

MODELS = {
    "sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
}


def load_pipeline(model_key: str, device: str, low_vram: bool = False):
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

    repo = MODELS[model_key]
    dtype = torch.float16 if device == "cuda" else torch.float32
    if model_key == "sdxl":
        pipe = StableDiffusionXLPipeline.from_pretrained(repo, torch_dtype=dtype, variant="fp16" if device == "cuda" else None)
    else:
        pipe = StableDiffusionPipeline.from_pretrained(repo, torch_dtype=dtype, safety_checker=None, requires_safety_checker=False)
    if low_vram and device == "cuda":
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()
    return pipe


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), default="sd15")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--guidance", type=float, default=7.0)
    ap.add_argument("--limit", type=int, default=0, help="first K prompts only (pilot)")
    ap.add_argument("--counts", default="", help="comma list, e.g. 2,3,4,5,6,8")
    ap.add_argument("--categories", default="", help="comma list of categories")
    ap.add_argument("--phrasings", default="numeral")
    ap.add_argument("--scenes", default="plain")
    ap.add_argument("--out", default="results/pilot")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--low-vram", action="store_true", help="8 GB cards: CPU offload + slicing")
    ap.add_argument("--negative", default="")
    args = ap.parse_args()

    prompts = build_prompts(
        counts=[int(x) for x in args.counts.split(",") if x],
        categories=[x.strip() for x in args.categories.split(",") if x.strip()],
        phrasings=tuple(args.phrasings.split(",")),
        scenes=tuple(args.scenes.split(",")),
    )
    if args.limit:
        prompts = prompts[: args.limit]

    out = Path(args.out)
    img_dir = out / "images" / args.model
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest = out / "manifest.jsonl"

    pipe = load_pipeline(args.model, args.device, args.low_vram)
    done = 0
    t_model = time.time()
    with manifest.open("a") as fh:
        for p in prompts:
            for seed in seeds_for(p["prompt_id"], args.seeds):
                path = img_dir / f"{p['prompt_id']}_s{seed}.png"
                if path.exists():
                    continue
                t0 = time.time()
                gen = torch.Generator(device="cpu").manual_seed(seed)
                image = pipe(
                    prompt=p["prompt"],
                    negative_prompt=args.negative or None,
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance,
                    width=args.size,
                    height=args.size,
                    generator=gen,
                ).images[0]
                image.save(path)
                dt = time.time() - t0
                fh.write(
                    json.dumps(
                        {
                            **p,
                            "model": args.model,
                            "seed": seed,
                            "size": args.size,
                            "steps": args.steps,
                            "guidance": args.guidance,
                            "image": str(path),
                            "seconds": round(dt, 2),
                        }
                    )
                    + "\n"
                )
                fh.flush()
                done += 1
                print(f"[{done}] {path.name} {dt:.1f}s", flush=True)
    print(f"generated {done} images in {(time.time() - t_model) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
