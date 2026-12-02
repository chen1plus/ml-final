"""Automatic counting judges.

The detector is an *instrument to be calibrated against human labels*, not ground
truth.  We therefore run one detection pass at the lowest confidence threshold and
derive the counts at every requested threshold from the same boxes (cheaper and
exactly consistent across thresholds).

  python -m countprobe.judges --manifest results/study/manifest_sd15.jsonl \\
      --out results/study/yolo_counts.jsonl --weights yolo11x.pt

The 400-image human audit (`countprobe.audit`) reverses the roles: there the labels
are the reference and the detector is the measurement being checked.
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
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


COPIED_KEYS = (
    "prompt_id",
    "image",
    "model",
    "category",
    "n",
    "seed",
    "phrasing",
    "scene",
    "layout",
    "designs",
)


def count_at_thresholds(weights: str, device: str, confs: list[float], batch: int = 8):
    from ultralytics import YOLO

    device = pick_device(device)
    model = YOLO(weights)
    lo = min(confs)

    def judge(paths: list[str], categories: list[str]) -> list[dict[str, int]]:
        results = model.predict(paths, conf=lo, verbose=False, device=device, batch=batch)
        out = []
        for res, category in zip(results, categories):
            names = res.names
            boxes = res.boxes
            cls = boxes.cls.tolist() if boxes is not None else []
            conf = boxes.conf.tolist() if boxes is not None else []
            per_conf = {}
            for t in confs:
                per_conf[str(t)] = int(
                    sum(1 for c, s in zip(cls, conf) if s >= t and names[int(c)] == category)
                )
            per_conf["_boxes"] = int(len(cls))
            out.append(per_conf)
        return out

    return judge


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/study/manifest_sd15.jsonl")
    ap.add_argument("--out", default="results/study/yolo_counts.jsonl")
    ap.add_argument("--weights", default="yolo11x.pt")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--confs", default="0.15,0.25,0.5")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.manifest).read_text().splitlines() if l.strip()]
    if args.limit:
        rows = rows[: args.limit]
    confs = [float(c) for c in args.confs.split(",")]
    judge = count_at_thresholds(args.weights, args.device, confs, args.batch)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    with out.open("w") as fh:
        for i in range(0, len(rows), args.batch):
            chunk = rows[i : i + args.batch]
            preds = judge([r["image"] for r in chunk], [r["category"] for r in chunk])
            for r, pred in zip(chunk, preds):
                rec = {k: r.get(k) for k in COPIED_KEYS}
                rec["pred"] = pred
                fh.write(json.dumps(rec) + "\n")
            done += len(chunk)
            fh.flush()
            if (i // args.batch) % 20 == 0:
                print(f"judged {done}/{len(rows)}", flush=True)
    print(f"wrote {done} rows -> {out}")


if __name__ == "__main__":
    main()
