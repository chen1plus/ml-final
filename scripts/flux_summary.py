"""Three-model comparison tables for the FLUX.1-schnell extension.

Every model is compared on the main arm at a matched budget of k = 8 seeds per prompt
(the first 8 seeds of SD1.5's 16, all 8 of SDXL's and FLUX's), so per-image rates,
error spreads and "at least one exact in 8" are on the same footing.  The detector
columns use YOLO at --conf; the human columns use the blind audit labels
(results/labels/labels_human.csv for SD1.5 / SDXL, labels_flux.csv for FLUX).

  python -m scripts.flux_summary --run results/study --out results/study/flux

Writes:
  by_n_k8.csv              exact rate, mean count, error SD, P(>=1 exact in 8) per model x N
  variance_k8.csv          error-variance shares: N, object, N x object, seed (residual)
  labelled_by_model.csv    detector-vs-human agreement, bias, exact rates per model
  labelled_by_n.csv        human and detector exact rates per model x N (labelled images)
  flux_by_category.csv     FLUX per-object error: human, detector, detector - human
  flux_stubborn_prompts.csv  FLUX prompts never exact in 8 or with a stable wrong mode
  flux_summary.json        all of the above in one file
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from countprobe.analyze_reliability import load, main_arm

K = 8


def variance_shares(g: pd.DataFrame) -> dict[str, float]:
    """Sequential sums of squares of err = pred - n over N, object, N x object, seed."""
    gm = g["err"].mean()
    tot = ((g["err"] - gm) ** 2).sum()
    m_n = g.groupby("n")["err"].transform("mean")
    m_o = g.groupby("category")["err"].transform("mean")
    m_c = g.groupby(["n", "category"])["err"].transform("mean")
    ss_n = ((m_n - gm) ** 2).sum()
    ss_o = ((m_o - gm) ** 2).sum()
    ss_c = ((m_c - gm) ** 2).sum()
    ss_e = ((g["err"] - m_c) ** 2).sum()
    return {"N": ss_n / tot, "object": ss_o / tot, "N_x_object": (ss_c - ss_n - ss_o) / tot,
            "seed": ss_e / tot}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/study")
    ap.add_argument("--labels", default="results/labels/labels_flux.csv")
    ap.add_argument("--sd-labels", default="results/labels/labels_human.csv")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default="results/study/flux")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    df = main_arm(load(Path(args.run), args.conf))
    df = df.sort_values(["model", "prompt_id", "seed"])
    k8 = df.groupby(["model", "prompt_id"], group_keys=False).head(K)

    by_n = k8.groupby(["model", "n"]).agg(
        exact_rate=("exact", "mean"), mean_count=("pred", "mean"), err_sd=("err", "std"))
    by_n["p_any_exact_k8"] = k8.groupby(["model", "n", "prompt_id"])["exact"].any() \
        .groupby(["model", "n"]).mean()
    by_n = by_n.reset_index()
    overall = k8.groupby("model")["exact"].mean().to_dict()

    var = pd.DataFrame([{"model": m, **variance_shares(g)} for m, g in k8.groupby("model")])

    # Detector vs human on the labelled images.
    labels = pd.concat([pd.read_csv(args.sd_labels), pd.read_csv(args.labels)], ignore_index=True)
    lab = labels.merge(df[["image", "pred"]], on="image", how="inner", validate="one_to_one")
    lab["bias"] = lab["pred"] - lab["human_count"]
    lab["agree"] = lab["pred"] == lab["human_count"]
    lab["human_exact"] = lab["human_count"] == lab["n"]
    lab["judge_exact"] = lab["pred"] == lab["n"]
    by_model = lab.groupby("model").agg(
        images=("image", "size"), agree=("agree", "mean"), bias=("bias", "mean"),
        human_exact=("human_exact", "mean"), judge_exact=("judge_exact", "mean")).reset_index()
    lab_n = lab.groupby(["model", "n"]).agg(
        images=("image", "size"), human_exact=("human_exact", "mean"),
        judge_exact=("judge_exact", "mean"), bias=("bias", "mean")).reset_index()

    fl = lab[lab["model"] == "flux"].copy()
    fl["human_err"] = fl["human_count"] - fl["n"]
    fl["judge_err"] = fl["pred"] - fl["n"]
    by_cat = fl.groupby("category").agg(
        images=("image", "size"), human_err=("human_err", "mean"), judge_err=("judge_err", "mean"),
        bias=("bias", "mean"), agree=("agree", "mean")).reset_index().sort_values("bias")

    f8 = k8[k8["model"] == "flux"]
    cell = f8.groupby(["category", "n"]).agg(
        exact_hits=("exact", "sum"),
        mode=("pred", lambda s: int(s.mode().iloc[0])),
        mode_share=("pred", lambda s: float((s == s.mode().iloc[0]).mean()))).reset_index()
    cell["never_exact"] = cell["exact_hits"] == 0
    cell["stable_wrong"] = (cell["mode_share"] >= 0.5) & (cell["mode"] != cell["n"])
    stubborn = cell[cell["never_exact"] | cell["stable_wrong"]]

    by_n.to_csv(out / "by_n_k8.csv", index=False)
    var.to_csv(out / "variance_k8.csv", index=False)
    by_model.to_csv(out / "labelled_by_model.csv", index=False)
    lab_n.to_csv(out / "labelled_by_n.csv", index=False)
    by_cat.to_csv(out / "flux_by_category.csv", index=False)
    stubborn.to_csv(out / "flux_stubborn_prompts.csv", index=False)
    summary = {
        "conf": args.conf, "seeds_per_prompt": K, "arm": "main",
        "overall_exact_k8": overall,
        "by_n_k8": by_n.to_dict(orient="records"),
        "variance_k8": var.to_dict(orient="records"),
        "labelled_by_model": by_model.to_dict(orient="records"),
        "labelled_by_n": lab_n.to_dict(orient="records"),
        "flux_by_category": by_cat.to_dict(orient="records"),
        "flux_stubborn_prompts": stubborn.to_dict(orient="records"),
        "notes": [
            "FLUX.1-schnell ran with its transformer and T5-XXL in 4-bit NF4 on a Kaggle T4.",
            "FLUX labels: 100 blind images, one annotator (H), 14-15 per N; the 8 images "
            "shown un-blinded during the spot check were excluded before sampling.",
        ],
    }
    (out / "flux_summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n",
                                           encoding="utf-8", newline="\n")
    print(by_n.round(3).to_string(index=False))
    print(var.round(3).to_string(index=False))
    print(by_model.round(3).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
