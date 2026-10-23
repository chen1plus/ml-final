"""Reliability analysis: response curve, variance decomposition, reachability.

The unit of analysis is the prompt x seed distribution, not the prompt.

  python -m countprobe.analyze_reliability --run results/main_sd15 --conf 0.25

Outputs (in --run):
  reliability_summary.csv   per model x N: mean count, exact rate, reachability
  reliability.json          slope + bootstrap CI, ICC, success@k
  response_curve.png        E[k_hat] vs N against the identity line
  reachability.png          fraction of prompts with at least one correct seed
  success_at_k.png          success@k curves for k = 1..max seeds
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------- data


def load(run: Path, conf: float) -> pd.DataFrame:
    rows = []
    for line in (run / "yolo_counts.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        preds = r["pred"]
        key = str(conf) if str(conf) in preds else str(float(conf))
        r["pred"] = preds[key]
        rows.append(r)
    df = pd.DataFrame(rows)
    df["exact"] = df["pred"] == df["n"]
    df["err"] = df["pred"] - df["n"]
    return df


# ---------------------------------------------------------------- stats


def icc_oneway(df: pd.DataFrame, value: str = "pred", group: str = "prompt_id") -> float:
    """ICC(1) for unbalanced groups, ANOVA variance components."""
    groups = [g[value].to_numpy(float) for _, g in df.groupby(group) if len(g) > 1]
    k = len(groups)
    if k < 2:
        return float("nan")
    n_i = np.array([len(g) for g in groups], float)
    N = n_i.sum()
    means = np.array([g.mean() for g in groups])
    grand = np.concatenate(groups).mean()

    ssb = float((n_i * (means - grand) ** 2).sum())
    ssw = float(sum(((g - g.mean()) ** 2).sum() for g in groups))
    msb = ssb / (k - 1)
    msw = ssw / max(N - k, 1)
    n0 = (N - (n_i**2).sum() / N) / (k - 1)
    denom = msb + (n0 - 1) * msw
    return float((msb - msw) / denom) if denom > 0 else float("nan")


def slope_with_ci(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """OLS slope of prompt-mean count on N, with a cluster bootstrap over prompts."""
    pm = df.groupby(["prompt_id", "n"], as_index=False)["pred"].mean()
    if pm["n"].nunique() < 2:
        return {"slope": float("nan"), "lo": float("nan"), "hi": float("nan")}

    def fit(d: pd.DataFrame) -> float:
        x, y = d["n"].to_numpy(float), d["pred"].to_numpy(float)
        return float(np.polyfit(x, y, 1)[0])

    point = fit(pm)
    rng = np.random.default_rng(seed)
    ids = pm["prompt_id"].unique()
    boots = []
    for _ in range(n_boot):
        take = rng.choice(ids, size=len(ids), replace=True)
        sample = pd.concat([pm[pm["prompt_id"] == i] for i in take], ignore_index=True)
        if sample["n"].nunique() >= 2:
            boots.append(fit(sample))
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    return {"slope": point, "lo": float(lo), "hi": float(hi)}


def reachability(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, n), g in df.groupby(["model", "n"]):
        per_prompt = g.groupby("prompt_id")["exact"].agg(["sum", "size"])
        c = per_prompt["sum"].to_numpy()
        m = per_prompt["size"].to_numpy()
        max_k = int(m.max())
        curve = []
        for k in range(1, max_k + 1):
            # P(at least one correct in a random subset of k seeds), per prompt
            probs = [
                1 - math.comb(mi - ci, k) / math.comb(mi, k) if mi >= k else float(ci > 0)
                for ci, mi in zip(c, m)
            ]
            curve.append(float(np.mean(probs)))
        rows.append(
            {
                "model": model,
                "n": int(n),
                "prompts": len(per_prompt),
                "seeds": int(m.mean()),
                "mean_count": float(g["pred"].mean()),
                "sd_count": float(g["pred"].std()),
                "exact_rate": float(g["exact"].mean()),
                "reachable_rate": float((c > 0).mean()),
                "success@k": curve,
                "images_per_success": [k / p if p > 0 else float("inf") for k, p in enumerate(curve, 1)],
            }
        )
    return pd.DataFrame(rows)


def stable_wrong_mode(df: pd.DataFrame) -> float:
    """Fraction of prompts whose most likely count is a single wrong value (p >= 0.5)."""
    flags = []
    for _, g in df.groupby("prompt_id"):
        vc = g["pred"].value_counts(normalize=True)
        mode, p = vc.index[0], vc.iloc[0]
        flags.append((p >= 0.5) and (mode != g["n"].iloc[0]))
    return float(np.mean(flags)) if flags else float("nan")


# ---------------------------------------------------------------- plots


def plot_response(summary: pd.DataFrame, slopes: dict, run: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    for model, g in summary.groupby("model"):
        g = g.sort_values("n")
        ax.errorbar(g["n"], g["mean_count"], yerr=g["sd_count"], marker="o", capsize=3,
                    label=f"{model} (slope {slopes[model]['slope']:.2f})")
    hi = int(summary["n"].max())
    ax.plot([0, hi], [0, hi], "k--", lw=0.8, label="ideal (slope 1)")
    ax.set(xlabel="requested count N", ylabel="mean counted k\u0302",
           title="Number-response curve")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(run / "response_curve.png", dpi=160)


def plot_reachability(summary: pd.DataFrame, run: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for model, g in summary.groupby("model"):
        g = g.sort_values("n")
        ax.plot(g["n"], g["reachable_rate"], marker="o", label=model)
    ax.set(xlabel="requested count N", ylabel="fraction of prompts with \u2265 1 correct seed",
           ylim=(-0.02, 1.02), title="Reachability (16 seeds)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(run / "reachability.png", dpi=160)


def plot_success(summary: pd.DataFrame, run: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    for model, g in summary.groupby("model"):
        for n in sorted(g["n"].unique()):
            curve = g[g["n"] == n]["success@k"].iloc[0]
            ax.plot(range(1, len(curve) + 1), curve, marker=".", lw=1.2, label=f"{model} N={n}")
    ax.set(xlabel="images generated k", ylabel="success@k (chance one is correct)",
           ylim=(-0.02, 1.02), title="Return on resampling")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(run / "success_at_k.png", dpi=160)


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/pilot")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    run = Path(args.run)

    df = load(run, args.conf)
    df["prompt_id"] = df["prompt_id"] + "_" + df["model"].astype(str)

    summary = reachability(df)
    summary.to_csv(run / "reliability_summary.csv", index=False)

    slopes = {m: slope_with_ci(g) for m, g in df.groupby("model")}
    report = {
        "conf": args.conf,
        "images": int(len(df)),
        "prompts": int(df["prompt_id"].nunique()),
        "slopes": slopes,
        "icc": {m: icc_oneway(g) for m, g in df.groupby("model")},
        "stable_wrong_mode": {m: stable_wrong_mode(g) for m, g in df.groupby("model")},
        "reachable_overall": {
            m: float(g.groupby("prompt_id")["exact"].max().mean()) for m, g in df.groupby("model")
        },
    }
    (run / "reliability.json").write_text(json.dumps(report, indent=2))

    plot_response(summary, slopes, run)
    plot_reachability(summary, run)
    plot_success(summary, run)

    print(summary[["model", "n", "prompts", "seeds", "mean_count", "exact_rate", "reachable_rate"]]
          .to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(json.dumps({k: report[k] for k in ("slopes", "icc", "stable_wrong_mode")}, indent=2))
    print(f"\nwrote figures + reliability.json / reliability_summary.csv -> {run}")


if __name__ == "__main__":
    main()
