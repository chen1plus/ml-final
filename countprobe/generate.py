"""Generate the CountProbe image bank.

Usage (the study):
  python -m countprobe.generate --model sd15 --design all --out results/study
  python -m countprobe.generate --model sdxl --design all --out results/study
  python -m countprobe.generate --model flux --design main --seeds 8 --out results/study
      (FLUX.1-schnell: steps 4 / guidance 0 / 768 px are filled in by default; see
       notebooks/kaggle_flux.ipynb for the Kaggle T4 run)

Small pilot / smoke test:
  python -m countprobe.generate --model sd15 --design main --limit 2 --seeds 2

Writes one PNG per (prompt, seed) plus a JSONL manifest with everything needed to
re-run the analysis. Existing images are skipped, so the command is restartable, and
`--shard i/n` lets several processes share the work.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from countprobe.design import ARM_ORDER, study_prompts
from countprobe.prompts import seeds_for

MODELS = {
    "sd15": "stable-diffusion-v1-5/stable-diffusion-v1-5",
    "sdxl": "stabilityai/stable-diffusion-xl-base-1.0",
    # 2024 rectified-flow transformer (12B), Apache-2.0, distilled to ~4 steps.
    "flux": "black-forest-labs/FLUX.1-schnell",
}

# Largest square that comfortably fits an 8 GB card at fp16; FLUX matches SDXL's 768.
DEFAULT_SIZE = {"sd15": 512, "sdxl": 768, "flux": 768}
# schnell is guidance-distilled: it is meant to run at 4 steps with guidance 0.
DEFAULT_STEPS = {"sd15": 24, "sdxl": 24, "flux": 4}
DEFAULT_GUIDANCE = {"sd15": 7.0, "sdxl": 7.0, "flux": 0.0}


def _flux_dtype() -> torch.dtype:
    """bf16 on Ampere+; fp16 on older cards (Kaggle/Colab T4 has no native bf16)."""
    if not torch.cuda.is_available():
        return torch.float32
    try:
        native = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # older torch has no including_emulation argument
        native = torch.cuda.get_device_capability()[0] >= 8
    return torch.bfloat16 if native else torch.float16


def load_flux(device: str, quantize: str):
    """FLUX.1-schnell, optionally with the transformer and T5-XXL in 4-bit NF4 (bitsandbytes).

    Unquantized the transformer alone is ~24 GB, so a 16 GB T4 needs `--quantize nf4`
    (transformer ~6.7 GB, T5-XXL ~3 GB, moved to the GPU one at a time by CPU offload).
    NF4 is a deviation from the full-precision checkpoint and is recorded in run_flux.json.
    """
    from diffusers import FluxPipeline, FluxTransformer2DModel

    repo = MODELS["flux"]
    cuda = device == "cuda"
    dtype = _flux_dtype() if cuda else torch.float32
    kwargs: dict = {"torch_dtype": dtype}
    if quantize == "nf4":
        from diffusers import BitsAndBytesConfig as DiffusersBnb
        from transformers import BitsAndBytesConfig as TransformersBnb
        from transformers import T5EncoderModel

        kwargs["transformer"] = FluxTransformer2DModel.from_pretrained(
            repo,
            subfolder="transformer",
            quantization_config=DiffusersBnb(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
            ),
            torch_dtype=dtype,
        )
        kwargs["text_encoder_2"] = T5EncoderModel.from_pretrained(
            repo,
            subfolder="text_encoder_2",
            quantization_config=TransformersBnb(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
            ),
            torch_dtype=dtype,
        )
    pipe = FluxPipeline.from_pretrained(repo, **kwargs)
    if cuda:
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def load_pipeline(model_key: str, device: str, size: int, quantize: str = "none"):
    if model_key == "flux":
        return load_flux(device, quantize)
    from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline

    repo = MODELS[model_key]
    cuda = device == "cuda"
    dtype = torch.float16 if cuda else torch.float32
    kwargs: dict = {"torch_dtype": dtype}
    if model_key == "sdxl" and cuda:
        kwargs["variant"] = "fp16"
    if model_key == "sd15":
        kwargs.update(safety_checker=None, requires_safety_checker=False)
        pipe = StableDiffusionPipeline.from_pretrained(repo, **kwargs)
    else:
        pipe = StableDiffusionXLPipeline.from_pretrained(repo, **kwargs)

    if cuda and model_key == "sdxl" and size > 640:
        # 8 GB card: keep text encoders on CPU and stream the UNet; slower but stable.
        pipe.enable_model_cpu_offload()
    else:
        pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    # Slice attention / VAE only when the installed diffusers still exposes it: newer
    # releases removed the methods because the default backends are already memory-lean.
    for method in ("enable_attention_slicing", "enable_vae_slicing"):
        if hasattr(pipe, method):
            getattr(pipe, method)()
    return pipe


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=sorted(MODELS), default="sd15")
    ap.add_argument("--design", default="all", help="comma list of arms, or 'all'")
    ap.add_argument("--size", type=int, default=0, help="0 = model default")
    ap.add_argument("--steps", type=int, default=0, help="0 = model default (24; flux 4)")
    ap.add_argument("--scheduler", default="", help="e.g. DPM++ 2M Karras")
    ap.add_argument("--guidance", type=float, default=-1.0, help="<0 = model default (7; flux 0)")
    ap.add_argument("--quantize", choices=["none", "nf4"], default="none",
                    help="flux only: nf4 fits a 16 GB card (needs bitsandbytes)")
    ap.add_argument("--limit", type=int, default=0, help="first K prompts only (pilot)")
    ap.add_argument("--seeds", type=int, default=0, help="cap seeds per prompt (pilot)")
    ap.add_argument("--shard", default="0/1", help="i/n: split prompts across processes")
    ap.add_argument("--out", default="results/study")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    arms = ARM_ORDER if args.design == "all" else tuple(x.strip() for x in args.design.split(","))
    prompts = study_prompts(arms)

    shard_i, shard_n = (int(x) for x in args.shard.split("/"))
    prompts = prompts[shard_i::shard_n]
    if args.limit:
        prompts = prompts[: args.limit]

    size = args.size or DEFAULT_SIZE[args.model]
    args.steps = args.steps or DEFAULT_STEPS[args.model]
    if args.guidance < 0:
        args.guidance = DEFAULT_GUIDANCE[args.model]
    out = Path(args.out)
    img_dir = out / "images" / args.model
    img_dir.mkdir(parents=True, exist_ok=True)
    manifest = out / f"manifest_{args.model}.jsonl"
    done_meta = out / f"run_{args.model}.json"
    done_meta.write_text(
        json.dumps(
            {
                "model": args.model,
                "repo": MODELS[args.model],
                "size": size,
                "steps": args.steps,
                "scheduler": args.scheduler or "default",
                "guidance": args.guidance,
                "device": args.device,
                "quantize": args.quantize,
                "arms": list(arms),
                "shard": args.shard,
            },
            indent=2,
        )
    )

    pipe = load_pipeline(args.model, args.device, size, args.quantize)
    if args.scheduler:
        from diffusers import DPMSolverMultistepScheduler

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config, use_karras_sigmas="Karras" in args.scheduler
        )

    done, skipped = 0, 0
    t_model = time.time()
    with manifest.open("a") as fh:
        for p in prompts:
            k = p["seeds"] if not args.seeds else min(p["seeds"], args.seeds)
            for seed in seeds_for(p["prompt_id"], k):
                path = img_dir / f"{p['prompt_id']}_s{seed}.png"
                if path.exists():
                    skipped += 1
                    continue
                t0 = time.time()
                gen_device = "cuda" if args.device == "cuda" else "cpu"
                gen = torch.Generator(device=gen_device).manual_seed(seed)
                extra = {"max_sequence_length": 256} if args.model == "flux" else {}
                image = pipe(
                    prompt=p["prompt"],
                    num_inference_steps=args.steps,
                    guidance_scale=args.guidance,
                    width=size,
                    height=size,
                    generator=gen,
                    **extra,
                ).images[0]
                image.save(path)
                dt = time.time() - t0
                fh.write(
                    json.dumps(
                        {
                            "prompt_id": p["prompt_id"],
                            "prompt": p["prompt"],
                            "n": p["n"],
                            "category": p["category"],
                            "phrasing": p["phrasing"],
                            "scene": p["scene"],
                            "layout": p["layout"],
                            "designs": p["designs"],
                            "model": args.model,
                            "seed": seed,
                            "size": size,
                            "steps": args.steps,
                            "guidance": args.guidance,
                            "prompt_seeds": k,
                            "image": str(path),
                            "seconds": round(dt, 2),
                        }
                    )
                    + "\n"
                )
                fh.flush()
                done += 1
                if done % 20 == 0:
                    rate = (time.time() - t_model) / done
                    left = sum(
                        1
                        for q in prompts[prompts.index(p) :]
                        for _ in range(q["seeds"] if not args.seeds else min(q["seeds"], args.seeds))
                    )
                    print(
                        f"[{done}] {dt:.2f}s/img  avg {rate:.2f}s  eta {left * rate / 60:.0f} min",
                        flush=True,
                    )
    print(
        f"generated {done} images ({skipped} already present) in "
        f"{(time.time() - t_model) / 60:.1f} min -> {out}"
    )


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
