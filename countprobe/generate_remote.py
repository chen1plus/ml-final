"""Generate CountProbe images from a hosted, keyless endpoint (pilot only).

Why: the local Hugging Face download is throttled to ~36 KB/s on this network, so a
4 GB checkpoint is not practical. This module lets us exercise the *measurement*
pipeline end-to-end. The formal study still uses local SD1.5 / SDXL checkpoints on the
team's GPU; hosted-model results are reported separately and never mixed.

  python -m countprobe.generate_remote --limit 12 --out results/pilot_remote
"""

from __future__ import annotations

import argparse
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

from countprobe.prompts import build_prompts, seeds_for

ENDPOINT = "https://image.pollinations.ai/prompt/{prompt}"


def fetch(prompt: str, seed: int, size: int, model: str, retries: int = 6) -> Image.Image:
    q = urllib.parse.quote(prompt, safe="")
    url = (
        f"{ENDPOINT.format(prompt=q)}?width={size}&height={size}"
        f"&seed={seed}&nologo=true&model={model}"
    )
    last = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "countprobe-pilot/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                return Image.open(io.BytesIO(resp.read())).convert("RGB")
        except Exception as exc:  # noqa: BLE001 - network flakiness / 402 throttling
            last = exc
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"failed after {retries} tries: {last}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--model", default="sana")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--counts", default="2,3,4,5,6,8")
    ap.add_argument("--categories", default="apple,cup,chair,dog,book,umbrella")
    ap.add_argument("--phrasings", default="numeral")
    ap.add_argument("--scenes", default="plain")
    ap.add_argument("--out", default="results/pilot_remote")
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

    done, t0 = 0, time.time()
    with manifest.open("a") as fh:
        for p in prompts:
            for seed in seeds_for(p["prompt_id"], args.seeds):
                path = img_dir / f"{p['prompt_id']}_s{seed}.png"
                if path.exists():
                    continue
                t = time.time()
                image = fetch(p["prompt"], seed, args.size, args.model)
                image.save(path)
                dt = time.time() - t
                time.sleep(1.5)  # be polite to the keyless endpoint
                fh.write(
                    json.dumps(
                        {
                            **p,
                            "model": args.model,
                            "backend": "pollinations",
                            "seed": seed,
                            "size": args.size,
                            "image": str(path),
                            "seconds": round(dt, 2),
                        }
                    )
                    + "\n"
                )
                fh.flush()
                done += 1
                print(f"[{done}] {path.name} {dt:.1f}s", flush=True)
    print(f"generated {done} images in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
