"""Analyse a CountProbe run: exact-match accuracy, bias, and p(k_hat | N).

Usage:
  python -m countprobe.analyze --run results/pilot --conf 0.25
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load(run: Path, conf: float) -> pd.DataFrame:
    rows = []
    for line in (run / "yolo_counts.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        r["pred"] = r["pred"][str(conf)] if str(conf) in r["pred"] else r["pred"][str(float(conf))]
        rows.append(r)
    df = pd.DataFrame(rows)
    df["exact"] = df["pred"] == df["n"]
    df["err"] = df["pred"] - df["n"]
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["model", "n"])
    out = g.agg(
        images=("exact", "size"),
        exact=("exact", "mean"),
        mean_pred=("pred", "mean"),
        bias=("err", "mean"),
        abs_err=("err", lambda s: s.abs().mean()),
        sd_pred=("pred", "std"),
    ).reset_index()
    out["over"] = g.apply(lambda d: (d["err"] > 0).mean(), include_groups=False).values
    out["under"] = g.apply(lambda d: (d["err"] < 0).mean(), include_groups=False).values
    return out


def plots(df: pd.DataFrame, summary: pd.DataFrame, run: Path) -> None:
    models = sorted(df["model"].unique())
    n_vals = sorted(df["n"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    for m in models:
        s = summary[summary["model"] == m]
        axes[0].plot(s["n"], s["exact"], marker="o", label=m)
    axes[0].set(xlabel="requested count N", ylabel="exact-match rate", ylim=(0, 1.02))
    axes[0].set_xticks(n_vals)
    axes[0].set_title("Exact-count accuracy")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False)

    for m in models:
        s = summary[summary["model"] == m]
        axes[1].plot(s["n"], s["bias"], marker="o", label=m)
    axes[1].axhline(0, color="k", lw=0.8, ls="--")
    axes[1].set(xlabel="requested count N", ylabel="mean (k\u0302 - N)")
    axes[1].set_xticks(n_vals)
    axes[1].set_title("Signed counting bias")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(run / "accuracy_vs_n.png", dpi=160)

    vmax = int(max(df["pred"].max(), max(n_vals)))
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.4), squeeze=False)
    for ax, m in zip(axes[0], models):
        sub = df[df["model"] == m]
        mat = np.zeros((len(n_vals), vmax + 1))
        for i, n in enumerate(n_vals):
            vals = sub[sub["n"] == n]["pred"].clip(0, vmax)
            for v in vals:
                mat[i, int(v)] += 1
        mat = mat / mat.sum(axis=1, keepdims=True)
        im = ax.imshow(mat, aspect="auto", cmap="magma", vmin=0, vmax=mat.max())
        ax.set_xticks(range(vmax + 1))
        ax.set_xticklabels(range(vmax + 1), fontsize=7)
        ax.set_yticks(range(len(n_vals)))
        ax.set_yticklabels(n_vals)
        ax.set(xlabel="counted k\u0302", ylabel="requested N", title=f"p(k\u0302 | N) — {m}")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(run / "count_distribution.png", dpi=160)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/pilot")
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()
    run = Path(args.run)
    df = load(run, args.conf)
    s = summarize(df)
    s.to_csv(run / "summary.csv", index=False)
    plots(df, s, run)
    print(s.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print(f"\nwrote {run/'summary.csv'}, {run/'accuracy_vs_n.png'}, {run/'count_distribution.png'}")


if __name__ == "__main__":
    main()
