"""Automatic counting judges.

Two instruments, deliberately kept simple:
  - YOLO (COCO) at several confidence thresholds
  - (optional) a VLM judge stub, to be filled with an API client later

Both are *instruments to be calibrated against human labels*, not ground truth.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def pick_device(requested: str = "auto") -> str:
    if requested != "auto":
        return requested
    import torch

    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def yolo_count(weights: str = "yolo11x.pt", device: str = "auto"):
    from ultralytics import YOLO

    device = pick_device(device)
    model = YOLO(weights)

    def judge(image_path: str, category: str, conf: float) -> int:
        res = model(image_path, conf=conf, verbose=False, device=device)[0]
        names = res.names
        return sum(1 for c in res.boxes.cls.tolist() if names[int(c)] == category)

    return judge


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/pilot/manifest.jsonl")
    ap.add_argument("--out", default="results/pilot/yolo_counts.jsonl")
    ap.add_argument("--weights", default="yolo11x.pt")
    ap.add_argument("--device", default="auto", help="auto | 0 (cuda) | mps | cpu")
    ap.add_argument("--confs", default="0.15,0.25,0.5")
    args = ap.parse_args()

    judge = yolo_count(args.weights, args.device)
    confs = [float(c) for c in args.confs.split(",")]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in Path(args.manifest).read_text().splitlines() if l.strip()]

    with out.open("w") as fh:
        for r in rows:
            rec = {k: r[k] for k in ("prompt_id", "image", "model", "category", "n", "seed", "phrasing", "scene")}
            rec["pred"] = {str(c): judge(r["image"], r["category"], c) for c in confs}
            fh.write(json.dumps(rec) + "\n")
            print(f"{r['prompt_id']} s{r['seed']} n={r['n']} -> {rec['pred']}", flush=True)
    print(f"wrote {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
