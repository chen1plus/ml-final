"""Reliability analysis: response curve, variance decomposition, reachability.

The unit of analysis is the prompt x seed distribution, not the prompt.  Everything
here uses the `main` arm (numeral phrasing, plain scene, no layout hint, k = 16 seeds):
it is the only cell with enough seeds per prompt to measure a within-prompt
distribution.

  python -m countprobe.analyze_reliability --run results/study --conf 0.25

Outputs (in --out, default <run>/reliability):
  reliability_summary.csv   per model x N: mean count, exact rate, reachability, success@k
  reliability.json          slope + CI, ICC per N, reachability, held-out success@k
  response_curve.png        E[k_hat] vs N against the identity line
  icc_by_n.png              share of count variance that is between-prompt
  reachability.png          fraction of prompts with at least one correct seed
  success_at_k.png          in-sample vs held-out success@k
  human_overlay.png         only with --labels: the same curve measured on human counts
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MAIN_FILTER = dict(phrasing="numeral", scene="plain", layout="none")
REACH_UPPER_BOUND = 0.19  # rule of three, 0/16 successes -> 95% upper bound ~ 18.8%


# ---------------------------------------------------------------- data


def load(run: Path, conf: float) -> pd.DataFrame:
    """Manifest + detector counts, joined on the image path."""
    from countprobe.generate import MODELS

    # Only the per-model generators' manifests, so helper manifests written into the same
    # run directory (a subset of prompts, the labelled subset) cannot duplicate images.
    manifests = [run / f"manifest_{m}.jsonl" for m in MODELS if (run / f"manifest_{m}.jsonl").exists()]
    if not manifests:
        raise SystemExit(f"no manifest_<model>.jsonl under {run}")
    frames = []
    for path in manifests:
        frames.append(pd.read_json(path, lines=True))
    man = pd.concat(frames, ignore_index=True)

    judge_path = run / "yolo_counts.jsonl"
    if not judge_path.exists():
        raise SystemExit(f"missing {judge_path}; run python -m countprobe.judges first")
    judge = pd.read_json(judge_path, lines=True)
    key = str(conf)
    if key not in judge["pred"].iloc[0]:
        raise SystemExit(f"confidence {conf} not in judge preds {list(judge['pred'].iloc[0])}")
    judge["pred"] = judge["pred"].apply(lambda d: int(d[key]))

    df = man.merge(judge[["image", "pred"]], on="image", how="inner", validate="one_to_one")
    # The same prompt id exists once per model; qualify it so prompt-level groupings and
    # counts never merge SD1.5's 16 seeds with SDXL's 8.
    df["prompt_id"] = df["prompt_id"].astype(str) + "@" + df["model"].astype(str)
    df["exact"] = df["pred"] == df["n"]
    df["err"] = df["pred"] - df["n"]
    return df


def main_arm(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col, want in MAIN_FILTER.items():
        out = out[out[col].astype(str) == want]
    return out.reset_index(drop=True)


def load_labels(path: Path) -> pd.DataFrame:
    lab = pd.read_csv(path)
    lab["human_count"] = pd.to_numeric(lab["human_count"], errors="coerce")
    lab = lab.dropna(subset=["human_count"])
    if lab["annotator"].nunique() > 1:
        lab = (
            lab.groupby(["image", "n", "category", "model"], as_index=False)
            .agg(human_count=("human_count", "mean"))
        )
        lab["human_count"] = np.floor(lab["human_count"] + 0.5)
    lab["human_exact"] = lab["human_count"] == lab["n"]
    return lab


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
    by_id = {i: g for i, g in pm.groupby("prompt_id")}
    boots = []
    for _ in range(n_boot):
        take = rng.choice(ids, size=len(ids), replace=True)
        sample = pd.concat([by_id[i] for i in take], ignore_index=True)
        if sample["n"].nunique() >= 2:
            boots.append(fit(sample))
    lo, hi = (np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan))
    return {"slope": point, "lo": float(lo), "hi": float(hi)}


def success_at_k(c: int, m: int, k: int) -> float:
    """P(at least one correct image in k draws) for a prompt with c correct of m."""
    if m <= 0:
        return float("nan")
    if c >= m:
        return 1.0
    if k > m:
        return float(c > 0)
    return 1.0 - math.comb(m - c, k) / math.comb(m, k)


def reachability(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, n), g in df.groupby(["model", "n"]):
        per_prompt = g.groupby("prompt_id")["exact"].agg(["sum", "size"])
        c = per_prompt["sum"].to_numpy()
        m = per_prompt["size"].to_numpy()
        max_k = int(m.max())
        curve = [float(np.mean([success_at_k(ci, mi, k) for ci, mi in zip(c, m)]))
                 for k in range(1, max_k + 1)]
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
                "unreachable_rate": float((c == 0).mean()),
                "success@k": curve,
                "images_per_success": [k / p if p > 0 else float("inf") for k, p in enumerate(curve, 1)],
            }
        )
    return pd.DataFrame(rows)


def heldout_success(df: pd.DataFrame, split: int = 8) -> pd.DataFrame:
    """Estimate each prompt's success probability on `split` seeds, score on the rest.

    This removes the circularity of measuring success@k on the same seeds that define
    reachability.
    """
    rows = []
    for (model, n), g in df.groupby(["model", "n"]):
        est, obs = [], {k: [] for k in range(1, split + 1)}
        for _, pg in g.groupby("prompt_id"):
            pg = pg.sort_values("seed")
            if len(pg) < 2 * split:
                continue
            est_part = pg.iloc[:split]["exact"].to_numpy()
            test_part = pg.iloc[split:]["exact"].to_numpy()
            # Laplace-smoothed per-prompt success probability from the estimation half.
            p_hat = (est_part.sum() + 0.5) / (len(est_part) + 1.0)
            est.append(p_hat)
            for k in range(1, split + 1):
                obs[k].append(1.0 - (1.0 - p_hat) ** k)
        if not est:
            continue
        row = {"model": model, "n": int(n), "prompts": len(est), "mean_p_hat": float(np.mean(est))}
        for k in range(1, split + 1):
            row[f"heldout_success@{k}"] = float(np.mean(obs[k]))
        rows.append(row)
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


def plot_response(summary: pd.DataFrame, slopes: dict, run: Path, labels: pd.DataFrame | None = None) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    for model, g in summary.groupby("model"):
        g = g.sort_values("n")
        line = ax.errorbar(
            g["n"], g["mean_count"], yerr=g["sd_count"], marker="o", capsize=3,
            label=f"{model}: slope {slopes[model]['slope']:.2f} "
                  f"[{slopes[model]['lo']:.2f}, {slopes[model]['hi']:.2f}]",
        )
        if labels is not None and len(labels):
            hm = labels[labels["model"] == model].groupby("n")["human_count"].mean()
            if len(hm):
                # Same colour as the model's line, so the human points read as that model.
                ax.plot(hm.index, hm.values, "*", ms=10, ls="none",
                        color=line.lines[0].get_color(),
                        label=f"{model}: human labels ({len(labels[labels['model'] == model])})")
    hi = int(summary["n"].max())
    ax.plot([0, hi], [0, hi], "k--", lw=0.8, label="ideal (slope 1)")
    ax.set(xlabel="requested count N", ylabel="mean counted k\u0302",
           title="Number-response curve (main arm, 16 seeds/prompt)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(run / "response_curve.png", dpi=160)
    if labels is not None and len(labels):
        plot_human_overlay(summary, labels, run)


def plot_human_overlay(summary: pd.DataFrame, labels: pd.DataFrame, run: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    for model, g in summary.groupby("model"):
        g = g.sort_values("n")
        axes[0].plot(g["n"], g["mean_count"], marker="o", label=f"YOLO ({model})")
        h = labels[labels["model"] == model].groupby("n")["human_count"].mean()
        axes[0].plot(h.index, h.values, marker="*", ls=":", label=f"human ({model})")
    hi = int(summary["n"].max())
    axes[0].plot([0, hi], [0, hi], "k--", lw=0.8, label="ideal")
    axes[0].set(xlabel="requested N", ylabel="mean counted", title="E[count] under two instruments")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=7)

    for model, g in summary.groupby("model"):
        g = g.sort_values("n")
        axes[1].plot(g["n"], g["exact_rate"], marker="o", label=f"YOLO ({model})")
        h = labels[labels["model"] == model].groupby("n")["human_exact"].mean()
        axes[1].plot(h.index, h.values, marker="*", ls=":", label=f"human ({model})")
    axes[1].set(xlabel="requested N", ylabel="exact-count rate",
                title="Accuracy under two instruments")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(run / "human_overlay.png", dpi=160)


def plot_icc(df: pd.DataFrame, run: Path) -> None:
    rows = []
    for (model, n), g in df.groupby(["model", "n"]):
        rows.append({"model": model, "n": int(n), "icc": icc_oneway(g)})
    icc = pd.DataFrame(rows)
    icc.to_csv(run / "icc_by_n.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for model, g in icc.groupby("model"):
        g = g.sort_values("n")
        ax.plot(g["n"], g["icc"], marker="o", label=model)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set(xlabel="requested count N", ylabel="ICC (between-prompt variance share)",
           ylim=(-0.05, 1.0), title="How much of the error is structural?")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(run / "icc_by_n.png", dpi=160)


def plot_reachability(summary: pd.DataFrame, run: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    for model, g in summary.groupby("model"):
        g = g.sort_values("n")
        ax.plot(g["n"], g["reachable_rate"], marker="o", label=model)
    ax.axhline(REACH_UPPER_BOUND, color="grey", lw=0.8, ls=":",
               label="95% upper bound for 0/16")
    ax.set(xlabel="requested count N", ylabel="fraction of prompts with \u2265 1 correct seed",
           ylim=(-0.02, 1.02), title="Reachability in 16 seeds")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(run / "reachability.png", dpi=160)


def plot_success(summary: pd.DataFrame, held: pd.DataFrame, run: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    for model, g in summary.groupby("model"):
        for n in sorted(g["n"].unique()):
            curve = g[g["n"] == n]["success@k"].iloc[0]
            axes[0].plot(range(1, len(curve) + 1), curve, marker=".", lw=1.1, label=f"{model} N={n}")
            axes[0].set(xlabel="images generated k", title="in-sample success@k")
    if len(held):
        for model, g in held.groupby("model"):
            for _, row in g.sort_values("n").iterrows():
                ks = [c for c in held.columns if c.startswith("heldout_success@")]
                xs = [int(c.split("@")[1]) for c in ks]
                axes[1].plot(xs, row[ks].to_numpy(float), marker=".", lw=1.1,
                             label=f"{model} N={int(row['n'])}")
                axes[1].set(xlabel="images generated k",
                            title="held-out success@k (8/8 seed split)")
    for ax in axes:
        ax.set_ylabel("success@k")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=5.5, ncol=2)
    fig.tight_layout()
    fig.savefig(run / "success_at_k.png", dpi=160)


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/study")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--labels", default="", help="optional human labels CSV for the overlay")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    run = Path(args.run)
    out = Path(args.out) if args.out else run / "reliability"
    out.mkdir(parents=True, exist_ok=True)

    df = main_arm(load(run, args.conf))
    if not len(df):
        raise SystemExit("main arm is empty; check the manifest filters")

    summary = reachability(df)
    summary.to_csv(out / "reliability_summary.csv", index=False)
    held = heldout_success(df)
    held.to_csv(out / "heldout_success.csv", index=False)

    slopes = {m: slope_with_ci(g, n_boot=args.boot) for m, g in df.groupby("model")}
    report = {
        "conf": args.conf,
        "arm": MAIN_FILTER,
        "images": int(len(df)),
        "images_by_model": {m: int(len(g)) for m, g in df.groupby("model")},
        "prompts_by_model": {m: int(g["prompt_id"].nunique()) for m, g in df.groupby("model")},
        "seeds_per_prompt_by_model": {
            m: int(g.groupby("prompt_id").size().median()) for m, g in df.groupby("model")
        },
        "slopes": slopes,
        "icc": {m: icc_oneway(g) for m, g in df.groupby("model")},
        "icc_by_n_range": {
            m: [float(min(v)), float(max(v))]
            for m, v in (
                (m, [icc_oneway(gg) for _, gg in g.groupby("n")]) for m, g in df.groupby("model")
            )
        },
        "stable_wrong_mode": {m: stable_wrong_mode(g) for m, g in df.groupby("model")},
        "reachable_overall": {m: float(g.groupby("prompt_id")["exact"].max().mean())
                              for m, g in df.groupby("model")},
        "unreachable_share_by_n": {
            m: {int(n): float((g.groupby("prompt_id")["exact"].max() == 0).mean())
                for n, g in d.groupby("n")}
            for m, d in df.groupby("model")
        },
        "reach_upper_bound_for_zero_success": REACH_UPPER_BOUND,
    }
    labels = None
    if args.labels and Path(args.labels).exists():
        labels = load_labels(Path(args.labels))
        report["human_labels"] = int(len(labels))
        merged = labels.merge(df[["image", "pred", "n", "model"]], on="image", how="inner")
        report["human_vs_judge_exact_agreement"] = (
            float((merged["human_count"] == merged["pred"]).mean()) if len(merged) else None
        )
        report["human_vs_judge_labeled_images"] = int(len(merged))
    (out / "reliability.json").write_text(json.dumps(report, indent=2, default=float))

    plot_response(summary, slopes, out, labels)
    plot_icc(df, out)
    plot_reachability(summary, out)
    plot_success(summary, held, out)

    show = summary[["model", "n", "prompts", "seeds", "mean_count", "exact_rate",
                    "reachable_rate", "unreachable_rate"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(json.dumps({"slopes": slopes, "icc": report["icc"],
                      "stable_wrong_mode": report["stable_wrong_mode"]}, indent=2))
    print(f"\nwrote figures + reliability.json -> {out}")


if __name__ == "__main__":
    main()
