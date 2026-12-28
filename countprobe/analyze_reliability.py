"""Reliability analysis: response curve, variance decomposition, reachability.

The unit of analysis is the prompt x seed distribution, not the prompt.  Everything
here uses the `main` arm (numeral phrasing, plain scene, no layout hint).  The seed
budget differs by model: SD1.5 has 16 seeds/prompt and SDXL has 8 seeds/prompt, so
sampled-k quantities are labelled with each model's k and every matched-budget
comparison uses the first k = 8 seeds.

  python -m countprobe.analyze_reliability --run results/study --conf 0.25 \\
      --labels results/labels/labels.csv

Outputs (in --out, default <run>/reliability):
  reliability_summary.csv   per model x N: mean count, exact rate, reachability,
                            success@k, Wilson CIs for reachable/unreachable rates and
                            prompt-cluster bootstrap CIs for success@4 / success@8
  heldout_success.csv       per model x N: held-out success@k scored on the untouched
                            last 8 seeds of each prompt with >= 16 seeds (SD1.5 only)
  reachability_matched.csv  per model x N and overall: reachability at a matched
                            budget of k = 8 seeds (first 8; SD1.5 all-subset average too)
  icc_by_n.csv              per model x N: ICC(1) with prompt-cluster bootstrap CI
  reliability.json          slopes + CI, ICC per N + CIs, reachability + CIs, matched-k
                            reachability, held-out success@k, exact zero-success bounds
  response_curve.png        E[k_hat] vs N against the identity line
  icc_by_n.png              share of count variance that is between-prompt
  reachability.png          sampled-k reachability and matched-k = 8 reachability
  success_at_k.png          in-sample vs held-out success@k
  human_overlay.png         only with --labels: YOLO vs the human audit
                            reference labels (file name kept for compatibility)

Methods:
  * ICC(1) uses the unbalanced-group ANOVA variance components.
  * Slopes and ICC CIs are prompt-cluster bootstrap percentile intervals: prompts are
    resampled with replacement within model x N (or within model for the pooled ICC),
    2,000 replicates.
  * Reachable/unreachable rates are proportions over prompts with Wilson score 95%
    intervals; success@4 and success@8 use a prompt-cluster bootstrap interval.
  * A prompt with 0 successes in n seeds gets the exact one-sided 95% Clopper-Pearson
    upper bound on its per-seed success probability: 1 - alpha**(1/n).  For 0/16 this
    is 17.1% and for 0/8 it is 31.2%.  The rule of three is not used.
  * The 400 reference labels in --labels are human audit labels (one annotator, blind to N), not
    hand labels; the legacy CSV column `human_count` stores the reference count.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MAIN_FILTER = dict(phrasing="numeral", scene="plain", layout="none")
ALPHA = 0.05
MATCHED_K = 8
MODEL_LABELS = {"sd15": "SD1.5", "sdxl": "SDXL", "flux": "FLUX.1-schnell"}


def _model_label(model: str) -> str:
    """Readable model label for figure text; raw model ids stay in CSV/JSON keys."""
    return MODEL_LABELS.get(str(model), str(model))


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
    """Load the human audit reference labels used for the overlay.

    The 400 reference labels are counts by one human annotator, blind to N.
    The CSV's legacy `human_count` / `human_exact` names are kept for compatibility.
    """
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


def _icc_from_groups(groups: list[np.ndarray]) -> float:
    """ICC(1) from a list of group value arrays, unbalanced-group ANOVA form."""
    groups = [np.asarray(g, dtype=float) for g in groups if len(g) > 1]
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


def icc_oneway(df: pd.DataFrame, value: str = "pred", group: str = "prompt_id") -> float:
    """ICC(1) for unbalanced groups, ANOVA variance components."""
    groups = [g[value].to_numpy(float) for _, g in df.groupby(group) if len(g) > 1]
    return _icc_from_groups(groups)


def icc_with_ci(
    df: pd.DataFrame,
    value: str = "pred",
    group: str = "prompt_id",
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = ALPHA,
) -> dict:
    """ICC(1) with a prompt-cluster bootstrap percentile CI.

    Prompts are resampled with replacement within the supplied cell (model x N);
    resampled copies are treated as separate clusters so duplicate prompt ids do not
    get merged back together.
    """
    groups = [g[value].to_numpy(float) for _, g in df.groupby(group) if len(g) > 1]
    point = _icc_from_groups(groups)
    result = {"icc": point, "ci_lo": float("nan"), "ci_hi": float("nan"),
              "n_boot": int(n_boot), "ci_method": "prompt_cluster_bootstrap_percentile_95"}
    if len(groups) < 2:
        return result
    rng = np.random.default_rng(seed)
    k = len(groups)
    boots = []
    for _ in range(n_boot):
        take = rng.integers(0, k, size=k)
        value_boot = _icc_from_groups([groups[i] for i in take])
        if math.isfinite(value_boot):
            boots.append(value_boot)
    if boots:
        lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        result["ci_lo"] = float(lo)
        result["ci_hi"] = float(hi)
    return result


def clopper_pearson_upper_zero(n: int, alpha: float = ALPHA) -> float:
    """Exact one-sided (1 - alpha) Clopper-Pearson upper bound for p with 0/n successes.

    With P(X = 0 | p) = (1 - p)**n, solving (1 - p)**n = alpha gives
    p_upper = 1 - alpha**(1/n).  For 0/16 this is 17.1% and for 0/8 it is 31.2%.
    This is the exact binomial bound, not the rule of three (which would give ~18.8%
    for 0/16).  The bound is on a prompt's per-seed success probability, not on the
    fraction of prompts that are reachable.
    """
    if n <= 0:
        raise ValueError("n must be a positive integer")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    return float(1.0 - alpha ** (1.0 / n))


def wilson_ci(successes: int, trials: int, alpha: float = ALPHA) -> tuple[float, float]:
    """Wilson score interval for a proportion over prompts (default 95%)."""
    if trials <= 0:
        return float("nan"), float("nan")
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    p = successes / trials
    z2 = z * z
    denom = 1.0 + z2 / trials
    centre = (p + z2 / (2.0 * trials)) / denom
    half = z * math.sqrt(p * (1.0 - p) / trials + z2 / (4.0 * trials * trials)) / denom
    lo = 0.0 if successes <= 0 else max(0.0, centre - half)
    hi = 1.0 if successes >= trials else min(1.0, centre + half)
    return lo, hi


def prompt_bootstrap_ci(
    values: np.ndarray | list[float],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = ALPHA,
) -> tuple[float, float, float]:
    """Mean and prompt-cluster bootstrap percentile CI of prompt-level values."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan"), float("nan"), float("nan")
    point = float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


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
    """Hypergeometric P(at least one correct image in a random k-subset of m seeds)."""
    if m <= 0:
        return float("nan")
    if c >= m:
        return 1.0
    if k > m:
        return float(c > 0)
    return 1.0 - math.comb(m - c, k) / math.comb(m, k)


def reachability(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per model x N reachability and success@k, with prompt-level CIs.

    Reachable/unreachable rates are prompt-level proportions with Wilson score 95%
    intervals.  success@4 and success@8 get prompt-cluster bootstrap percentile 95%
    intervals (prompts resampled with replacement within model x N).
    """
    rows = []
    for (model, n), g in df.groupby(["model", "n"]):
        per_prompt = g.groupby("prompt_id")["exact"].agg(["sum", "size"])
        c = per_prompt["sum"].to_numpy()
        m = per_prompt["size"].to_numpy()
        max_k = int(m.max())
        curve = [float(np.mean([success_at_k(ci, mi, k) for ci, mi in zip(c, m)]))
                 for k in range(1, max_k + 1)]
        reachable = c > 0
        reach_lo, reach_hi = wilson_ci(int(reachable.sum()), len(reachable))
        unreach_lo, unreach_hi = wilson_ci(int((~reachable).sum()), len(reachable))
        row = {
            # Existing columns, kept in their original order for compatibility.
            "model": model,
            "n": int(n),
            "prompts": len(per_prompt),
            "seeds": int(m.mean()),
            "mean_count": float(g["pred"].mean()),
            "sd_count": float(g["pred"].std()),
            "exact_rate": float(g["exact"].mean()),
            "reachable_rate": float(reachable.mean()),
            "unreachable_rate": float((~reachable).mean()),
            "success@k": curve,
            "images_per_success": [k / p if p > 0 else float("inf") for k, p in enumerate(curve, 1)],
            # New prompt-level CI columns.
            "reachable_rate_ci_lo": reach_lo,
            "reachable_rate_ci_hi": reach_hi,
            "unreachable_rate_ci_lo": unreach_lo,
            "unreachable_rate_ci_hi": unreach_hi,
        }
        for k in (4, 8):
            vals = np.array([success_at_k(ci, mi, k) for ci, mi in zip(c, m)], dtype=float)
            _, lo, hi = prompt_bootstrap_ci(vals, n_boot=n_boot, seed=seed)
            row[f"success@{k}_ci_lo"] = lo
            row[f"success@{k}_ci_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def reachability_overall(df: pd.DataFrame) -> dict:
    """Overall prompt reachability per model, with Wilson 95% CIs over prompts."""
    out = {}
    for model, g in df.groupby("model"):
        per_prompt = g.groupby("prompt_id")["exact"].max().to_numpy(bool)
        prompts = int(per_prompt.size)
        reach = int(per_prompt.sum())
        reach_lo, reach_hi = wilson_ci(reach, prompts)
        unreach_lo, unreach_hi = wilson_ci(prompts - reach, prompts)
        out[model] = {
            "prompts": prompts,
            "seeds_per_prompt": int(g.groupby("prompt_id").size().median()),
            "reachable_rate": float(reach / prompts) if prompts else float("nan"),
            "reachable_rate_ci": [reach_lo, reach_hi],
            "unreachable_rate": float((prompts - reach) / prompts) if prompts else float("nan"),
            "unreachable_rate_ci": [unreach_lo, unreach_hi],
        }
    return out


def _matched_row(model: str, scope: str, n_value, first: list[float],
                 subset: list[float], seeds: list[int], k: int,
                 n_boot: int, seed: int) -> dict:
    f = np.asarray(first, dtype=float)
    s = np.asarray(subset, dtype=float)
    total = int(f.size)
    reach = int(f.sum())
    reach_lo, reach_hi = wilson_ci(reach, total)
    unreach_lo, unreach_hi = wilson_ci(total - reach, total)
    subset_point, subset_lo, subset_hi = prompt_bootstrap_ci(s, n_boot=n_boot, seed=seed)
    return {
        "model": model,
        "scope": scope,
        "n": n_value,
        "prompts": total,
        "seeds_per_prompt": int(np.median(seeds)) if seeds else 0,
        "k": int(k),
        "reachable_first_k": float(reach / total) if total else float("nan"),
        "unreachable_first_k": float((total - reach) / total) if total else float("nan"),
        "reachable_first_k_ci_lo": reach_lo,
        "reachable_first_k_ci_hi": reach_hi,
        "unreachable_first_k_ci_lo": unreach_lo,
        "unreachable_first_k_ci_hi": unreach_hi,
        "reachable_subset_avg": subset_point,
        "reachable_subset_avg_ci_lo": subset_lo,
        "reachable_subset_avg_ci_hi": subset_hi,
        "ci_method": (
            "reachable_first_k: Wilson score 95% over prompts; "
            "reachable_subset_avg: prompt-cluster bootstrap percentile 95%"
        ),
    }


def matched_reachability(
    df: pd.DataFrame,
    k: int = MATCHED_K,
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Reachability at a matched seed budget of k seeds per prompt.

    `reachable_first_k` uses the first k seeds (sorted by seed) of each prompt: the
    first 8 of SD1.5's 16 seeds and all 8 SDXL seeds, so the two models are compared
    at equal budget.  `reachable_subset_avg` is the expected reachability under a
    uniformly random k-subset of each prompt's full seed set, i.e. the hypergeometric
    success@k of the prompt's observed full seed set; it equals the average over all
    C(m, k) subsets and equals the first-k value when m = k (SDXL).  For SD1.5 this
    averages over all 8-subsets of the 16 seeds for each prompt.

    The first-k rates use Wilson 95% intervals over prompts; the subset-average uses a
    prompt-cluster bootstrap percentile 95% interval.
    """
    rows = []
    for model, d in df.groupby("model"):
        by_n: dict[int, tuple[list[float], list[float], list[int]]] = {}
        all_first: list[float] = []
        all_subset: list[float] = []
        all_seeds: list[int] = []
        for n, g in d.groupby("n"):
            first: list[float] = []
            subset: list[float] = []
            seeds: list[int] = []
            for _, pg in g.groupby("prompt_id"):
                pg = pg.sort_values("seed")
                m = len(pg)
                if m < k:
                    continue
                ex = pg["exact"].to_numpy(bool)
                c = int(ex.sum())
                first.append(float(ex[:k].any()))
                subset.append(success_at_k(c, m, k))
                seeds.append(m)
            if not first:
                continue
            by_n[int(n)] = (first, subset, seeds)
            all_first.extend(first)
            all_subset.extend(subset)
            all_seeds.extend(seeds)
        for n in sorted(by_n):
            first, subset, seeds = by_n[n]
            rows.append(_matched_row(model, "by_n", n, first, subset, seeds, k, n_boot, seed))
        if all_first:
            rows.append(_matched_row(model, "overall", "overall", all_first,
                                     all_subset, all_seeds, k, n_boot, seed))
    return pd.DataFrame(rows)


def heldout_success(
    df: pd.DataFrame,
    split: int = 8,
    n_boot: int = 2000,
    seed: int = 0,
) -> pd.DataFrame:
    """Score success@k on the untouched last `split` seeds of every 16-seed prompt.

    For each prompt with at least 2*split seeds, the first `split` seeds are the
    estimation half and the remaining seeds are the held-out test half.  The held-out
    metric is the hypergeometric success@k of the test half alone:

        heldout_success@k = 1 - C(m_test - c_test, k) / C(m_test, k),

    averaged over prompts.  No Laplace smoothing and no extrapolation from the
    estimation-half success rate enter the held-out metric.  `mean_p_hat` is just the
    observed exact rate on the estimation half, recorded as a diagnostic.  Prompts
    with fewer than 2*split seeds are skipped, so SDXL (8 seeds/prompt) is absent.
    The held-out success@4 and success@8 intervals are prompt-cluster bootstrap
    percentile 95% intervals over prompts.
    """
    rows = []
    for (model, n), g in df.groupby(["model", "n"]):
        train_rates: list[float] = []
        obs: dict[int, list[float]] = {k: [] for k in range(1, split + 1)}
        test_seeds: list[int] = []
        for _, pg in g.groupby("prompt_id"):
            pg = pg.sort_values("seed")
            if len(pg) < 2 * split:
                continue
            train_part = pg.iloc[:split]["exact"].to_numpy(bool)
            test_part = pg.iloc[split:]["exact"].to_numpy(bool)
            m_test = int(test_part.size)
            c_test = int(test_part.sum())
            if m_test <= 0:
                continue
            train_rates.append(float(train_part.mean()))
            test_seeds.append(m_test)
            for k in range(1, split + 1):
                obs[k].append(success_at_k(c_test, m_test, k))
        if not train_rates:
            continue
        row = {
            "model": model,
            "n": int(n),
            "prompts": len(train_rates),
            "mean_p_hat": float(np.mean(train_rates)),
        }
        for k in range(1, split + 1):
            row[f"heldout_success@{k}"] = float(np.mean(obs[k]))
        for k in (4, 8):
            if k <= split:
                _, lo, hi = prompt_bootstrap_ci(obs[k], n_boot=n_boot, seed=seed)
                row[f"heldout_success@{k}_ci_lo"] = lo
                row[f"heldout_success@{k}_ci_hi"] = hi
        row["train_seeds"] = int(split)
        row["test_seeds"] = int(np.mean(test_seeds))
        rows.append(row)
    return pd.DataFrame(rows)


def icc_by_n(df: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Per model x N ICC(1) with prompt-cluster bootstrap CIs."""
    rows = []
    for (model, n), g in df.groupby(["model", "n"]):
        res = icc_with_ci(g, n_boot=n_boot, seed=seed)
        rows.append({
            "model": model,
            "n": int(n),
            "icc": res["icc"],
            "icc_ci_lo": res["ci_lo"],
            "icc_ci_hi": res["ci_hi"],
            "n_boot": res["n_boot"],
            "ci_method": res["ci_method"],
        })
    return pd.DataFrame(rows)


def _curve_value(curve, k: int):
    """Value of an in-sample success@k curve at k, or None if the curve is shorter."""
    values = list(curve)
    return float(values[k - 1]) if len(values) >= k else None


def heldout_report(held: pd.DataFrame, split: int = 8, all_models: list[str] | None = None) -> dict:
    """JSON-friendly held-out block; models without a 16-seed split are null."""
    out = {
        "split": int(split),
        "definition": (
            f"Hypergeometric success@k on the untouched last {split} seeds of each prompt "
            f"with >= {2 * split} seeds: 1 - C(m_test - c_test, k) / C(m_test, k), averaged "
            "over prompts; no Laplace smoothing and no train-half success-rate extrapolation"
        ),
        "ci_method": (
            "prompt-cluster bootstrap percentile 95% over prompts, resample prompts within "
            "model x N, 2000 reps (for k = 4 and k = 8)"
        ),
        "models": {},
        "note": (
            "SDXL has 8 seeds/prompt (no prompt has >= 16 seeds), so SDXL is null: "
            "there is no 8/8 split for it. Models without >= 16 seeds/prompt are absent."
        ),
    }
    models = list(all_models) if all_models is not None else sorted(held["model"].unique()) if len(held) else []
    for model in models:
        out["models"].setdefault(model, None)
    if len(held):
        ks = list(range(1, split + 1))
        for model, g in held.groupby("model"):
            by_n = {}
            for _, row in g.sort_values("n").iterrows():
                entry = {
                    "prompts": int(row["prompts"]),
                    "mean_p_hat": float(row["mean_p_hat"]),
                }
                for k in ks:
                    col = f"heldout_success@{k}"
                    entry[col] = float(row[col])
                for k in (4, 8):
                    lo_col = f"heldout_success@{k}_ci_lo"
                    hi_col = f"heldout_success@{k}_ci_hi"
                    if lo_col in row and hi_col in row:
                        entry[f"heldout_success@{k}_ci"] = [float(row[lo_col]), float(row[hi_col])]
                entry["train_seeds"] = int(row["train_seeds"])
                entry["test_seeds"] = int(row["test_seeds"])
                by_n[str(int(row["n"]))] = entry
            seeds_per_prompt = (
                int(held[held["model"] == model]["train_seeds"].iloc[0]
                    + held[held["model"] == model]["test_seeds"].iloc[0])
            )
            out["models"][model] = {"seeds_per_prompt": seeds_per_prompt, "by_n": by_n}
    return out


def matched_report(matched: pd.DataFrame, k: int = MATCHED_K) -> dict:
    """JSON-friendly matched-k reachability block."""
    out = {
        "k": int(k),
        "definition": (
            "Reachability at an equal seed budget of k seeds: reachable_first_k uses the "
            "first k seeds (sorted by seed) of each prompt (first 8 of SD1.5's 16, all 8 of "
            "SDXL's 8); reachable_subset_avg is the expected reachability under a uniformly "
            "random k-subset of each prompt's full seed set (average over all C(m, k) "
            "subsets, i.e. hypergeometric success@k of the observed seeds), averaged over prompts"
        ),
        "reachable_first_k_ci_method": "Wilson score 95% interval over prompts",
        "reachable_subset_avg_ci_method": (
            "prompt-cluster bootstrap percentile 95% over prompts, resample prompts within "
            "model x N, 2000 reps"
        ),
        "models": {},
    }
    for model, g in matched.groupby("model"):
        block = {"seeds_per_prompt": int(g["seeds_per_prompt"].iloc[0]), "by_n": {}}
        for _, row in g.iterrows():
            entry = {
                "prompts": int(row["prompts"]),
                "reachable_first_k": float(row["reachable_first_k"]),
                "reachable_first_k_ci": [float(row["reachable_first_k_ci_lo"]),
                                         float(row["reachable_first_k_ci_hi"])],
                "unreachable_first_k": float(row["unreachable_first_k"]),
                "unreachable_first_k_ci": [float(row["unreachable_first_k_ci_lo"]),
                                           float(row["unreachable_first_k_ci_hi"])],
                "reachable_subset_avg": float(row["reachable_subset_avg"]),
                "reachable_subset_avg_ci": [float(row["reachable_subset_avg_ci_lo"]),
                                            float(row["reachable_subset_avg_ci_hi"])],
            }
            if row["scope"] == "overall":
                block["prompts"] = entry["prompts"]
                for key, value in entry.items():
                    if key != "prompts":
                        block[f"{key}_overall"] = value
            else:
                block["by_n"][str(int(row["n"]))] = entry
        out["models"][model] = block
    return out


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
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    seed_desc = ", ".join(
        f"{_model_label(m)} {int(round(g['seeds'].iloc[0]))}" for m, g in summary.groupby("model")
    )
    for model, g in summary.groupby("model"):
        g = g.sort_values("n")
        seeds = int(round(g["seeds"].iloc[0]))
        line = ax.errorbar(
            g["n"], g["mean_count"], yerr=g["sd_count"], marker="o", capsize=3,
            label=f"{_model_label(model)} ({seeds} seeds/prompt): slope {slopes[model]['slope']:.2f} "
                  f"[{slopes[model]['lo']:.2f}, {slopes[model]['hi']:.2f}]",
        )
        if labels is not None and len(labels):
            hm = labels[labels["model"] == model].groupby("n")["human_count"].mean()
            if len(hm):
                # Same colour as the model's line, so the human reference points read as that model.
                ax.plot(hm.index, hm.values, "*", ms=10, ls="none",
                        color=line.lines[0].get_color(),
                        label=f"{_model_label(model)}: human reference labels "
                              f"(n={len(labels[labels['model'] == model])})")
    hi = int(summary["n"].max())
    ax.plot([0, hi], [0, hi], "k--", lw=0.8, label="ideal (slope 1)")
    ax.set(xlabel="requested count N", ylabel="mean counted k\u0302",
           title=f"Number-response curve (main arm)\nseeds/prompt: {seed_desc}")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7,
              title="error bars: \u00b11 SD across images (not a CI)", title_fontsize=6.5)
    fig.tight_layout()
    fig.savefig(run / "response_curve.png", dpi=160)
    if labels is not None and len(labels):
        plot_human_overlay(summary, labels, run)


def plot_human_overlay(summary: pd.DataFrame, labels: pd.DataFrame, run: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    for model, g in summary.groupby("model"):
        g = g.sort_values("n")
        axes[0].plot(g["n"], g["mean_count"], marker="o",
                     label=f"YOLO ({_model_label(model)})")
        h = labels[labels["model"] == model].groupby("n")["human_count"].mean()
        axes[0].plot(h.index, h.values, marker="*", ls=":",
                     label=f"human reference labels ({_model_label(model)})")
    hi = int(summary["n"].max())
    axes[0].plot([0, hi], [0, hi], "k--", lw=0.8, label="ideal")
    axes[0].set(xlabel="requested N", ylabel="mean counted",
                title="Mean count: YOLO vs human reference labels")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=7)

    for model, g in summary.groupby("model"):
        g = g.sort_values("n")
        axes[1].plot(g["n"], g["exact_rate"], marker="o",
                     label=f"YOLO ({_model_label(model)})")
        h = labels[labels["model"] == model].groupby("n")["human_exact"].mean()
        axes[1].plot(h.index, h.values, marker="*", ls=":",
                     label=f"human reference labels ({_model_label(model)})")
    axes[1].set(xlabel="requested N", ylabel="exact-count rate",
                title="Exact-count rate: YOLO vs human reference labels")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=7)
    fig.text(
        0.5, 0.012,
        "Human reference labels are 400 counts by one human annotator, blind to N (no second human annotator).",
        ha="center", va="bottom", fontsize=7, color="0.3",
    )
    fig.tight_layout(rect=(0, 0.055, 1, 1))
    fig.savefig(run / "human_overlay.png", dpi=160)


def plot_icc(icc: pd.DataFrame, run: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 4.0))
    for model, g in icc.groupby("model"):
        g = g.sort_values("n")
        y = g["icc"].to_numpy(float)
        yerr = np.vstack([
            np.maximum(0.0, y - g["icc_ci_lo"].to_numpy(float)),
            np.maximum(0.0, g["icc_ci_hi"].to_numpy(float) - y),
        ])
        ax.errorbar(g["n"], y, yerr=yerr, marker="o", capsize=3,
                    label=_model_label(model))
    ax.axhline(0, color="k", lw=0.8, ls="--")
    lo = min(-0.05, float(icc["icc_ci_lo"].min()) - 0.05)
    hi = min(1.05, max(1.0, float(icc["icc_ci_hi"].max()) + 0.05))
    ax.set(xlabel="requested count N", ylabel="ICC (between-prompt variance share)",
           ylim=(lo, hi), title="How much of the error is structural?")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8,
              title="bars: 95% prompt-cluster bootstrap CI", title_fontsize=7)
    fig.tight_layout()
    fig.savefig(run / "icc_by_n.png", dpi=160)


def plot_reachability(summary: pd.DataFrame, matched: pd.DataFrame, run: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    sampled_desc = ", ".join(
        f"{_model_label(m)}: k={int(round(g['seeds'].iloc[0]))}"
        for m, g in summary.groupby("model")
    )
    for model, g in summary.groupby("model"):
        g = g.sort_values("n")
        seeds = int(round(g["seeds"].iloc[0]))
        y = g["reachable_rate"].to_numpy(float)
        yerr = np.vstack([
            np.maximum(0.0, y - g["reachable_rate_ci_lo"].to_numpy(float)),
            np.maximum(0.0, g["reachable_rate_ci_hi"].to_numpy(float) - y),
        ])
        axes[0].errorbar(g["n"], y, yerr=yerr, marker="o", capsize=3,
                         label=f"{_model_label(model)} (k={seeds} seeds/prompt)")
    axes[0].set(xlabel="requested count N",
                ylabel="fraction of prompts with \u2265 1 exact seed",
                ylim=(-0.02, 1.02),
                title=f"Sampled seeds per prompt ({sampled_desc})")
    axes[0].grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=7.5,
                   title="bars: Wilson 95% CI over prompts", title_fontsize=6.5)

    by_n = matched[matched["scope"] == "by_n"]
    for model, g in by_n.groupby("model"):
        g = g.sort_values("n")
        y = g["reachable_first_k"].to_numpy(float)
        yerr = np.vstack([
            np.maximum(0.0, y - g["reachable_first_k_ci_lo"].to_numpy(float)),
            np.maximum(0.0, g["reachable_first_k_ci_hi"].to_numpy(float) - y),
        ])
        axes[1].errorbar(g["n"], y, yerr=yerr, marker="o", capsize=3,
                         label=f"{_model_label(model)}: first 8 seeds")
        subset = g["reachable_subset_avg"].to_numpy(float)
        if not np.allclose(subset, y, atol=1e-12):
            subset_err = np.vstack([
                np.maximum(0.0, subset - g["reachable_subset_avg_ci_lo"].to_numpy(float)),
                np.maximum(0.0, g["reachable_subset_avg_ci_hi"].to_numpy(float) - subset),
            ])
            axes[1].errorbar(g["n"], subset, yerr=subset_err, marker="s", ls="--",
                             lw=1.1, markersize=4, capsize=2, alpha=0.8,
                             label=f"{_model_label(model)}: avg over all 8-subsets")
    axes[1].set(xlabel="requested count N",
                ylabel="fraction of prompts reachable",
                ylim=(-0.02, 1.02),
                title="Matched seed budget: k = 8 seeds per prompt")
    axes[1].grid(alpha=0.25)
    axes[1].legend(frameon=False, fontsize=7.5,
                   title="bars: 95% CI (Wilson / prompt bootstrap)", title_fontsize=6.5)

    bound16 = clopper_pearson_upper_zero(16)
    bound8 = clopper_pearson_upper_zero(8)
    fig.text(
        0.5, 0.012,
        "Prompt-level p bound (not a reachability fraction): 0/16 exact seeds -> "
        f"p \u2264 {bound16:.1%}; 0/8 -> p \u2264 {bound8:.1%} "
        "(exact one-sided 95% Clopper-Pearson; rule of three not used).",
        ha="center", va="bottom", fontsize=7.2, color="0.3",
    )
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(run / "reachability.png", dpi=160)


def plot_success(summary: pd.DataFrame, held: pd.DataFrame, run: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), sharey=True)
    k_desc = ", ".join(
        f"{_model_label(m)}: {int(round(g['seeds'].iloc[0]))} seeds"
        for m, g in summary.groupby("model")
    )
    for model, g in summary.groupby("model"):
        for n in sorted(g["n"].unique()):
            curve = g[g["n"] == n]["success@k"].iloc[0]
            axes[0].plot(range(1, len(curve) + 1), curve, marker=".", lw=1.1,
                         label=f"{_model_label(model)} N={n}")
    axes[0].set(xlabel="images generated k",
                title=f"In-sample success@k (all seeds; {k_desc})")
    held_models = (
        ", ".join(_model_label(m) for m in sorted(held["model"].unique())) if len(held) else "none"
    )
    axes[1].set(xlabel="images generated k",
                title=f"Held-out success@k ({held_models}; 8/8 seed split)")
    if len(held):
        ks = sorted(
            (c for c in held.columns
             if c.startswith("heldout_success@") and c.split("@")[1].isdigit()),
            key=lambda c: int(c.split("@")[1]),
        )
        xs = [int(c.split("@")[1]) for c in ks]
        for model, g in held.groupby("model"):
            for _, row in g.sort_values("n").iterrows():
                axes[1].plot(xs, row[ks].to_numpy(float), marker=".", lw=1.1,
                             label=f"{_model_label(model)} N={int(row['n'])}")
        missing = [m for m in sorted(summary["model"].unique()) if m not in set(held["model"])]
        if missing:
            axes[1].text(
                0.98, 0.02,
                "Not shown: " + ", ".join(_model_label(m) for m in missing)
                + " (8 seeds/prompt; no held-out split)",
                transform=axes[1].transAxes, ha="right", va="bottom",
                fontsize=7, color="0.35",
            )
    else:
        axes[1].text(0.5, 0.5, "No prompts with >= 16 seeds",
                     transform=axes[1].transAxes, ha="center", va="center",
                     fontsize=8, color="0.35")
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
    ap.add_argument(
        "--labels", default="",
        help="optional human audit reference labels CSV for the overlay "
             "(the legacy CSV column human_count is the reference count)",
    )
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    run = Path(args.run)
    out = Path(args.out) if args.out else run / "reliability"
    out.mkdir(parents=True, exist_ok=True)

    df = main_arm(load(run, args.conf))
    if not len(df):
        raise SystemExit("main arm is empty; check the manifest filters")

    summary = reachability(df, n_boot=args.boot)
    summary.to_csv(out / "reliability_summary.csv", index=False)
    held = heldout_success(df, n_boot=args.boot)
    held.to_csv(out / "heldout_success.csv", index=False)
    matched = matched_reachability(df, k=MATCHED_K, n_boot=args.boot)
    matched.to_csv(out / "reachability_matched.csv", index=False)
    icc_n = icc_by_n(df, n_boot=args.boot)
    icc_n.to_csv(out / "icc_by_n.csv", index=False)

    slopes = {m: slope_with_ci(g, n_boot=args.boot) for m, g in df.groupby("model")}
    icc_point = {m: icc_oneway(g) for m, g in df.groupby("model")}
    icc_overall = {m: icc_with_ci(g, n_boot=args.boot) for m, g in df.groupby("model")}
    reach_overall = reachability_overall(df)
    seeds_by_model = {
        m: int(g.groupby("prompt_id").size().median()) for m, g in df.groupby("model")
    }
    zero_bounds = {
        m: clopper_pearson_upper_zero(n) for m, n in seeds_by_model.items()
    }
    report = {
        "conf": args.conf,
        "arm": MAIN_FILTER,
        "images": int(len(df)),
        "images_by_model": {m: int(len(g)) for m, g in df.groupby("model")},
        "prompts_by_model": {m: int(g["prompt_id"].nunique()) for m, g in df.groupby("model")},
        "seeds_per_prompt_by_model": seeds_by_model,
        "slopes": slopes,
        "icc": icc_point,
        "icc_by_n_range": {
            m: [float(g["icc"].min()), float(g["icc"].max())]
            for m, g in icc_n.groupby("model")
        },
        "icc_by_n": {
            "ci_method": (
                "prompt-cluster bootstrap percentile 95%, resample prompts within "
                "model x N, 2000 reps"
            ),
            "n_boot": int(args.boot),
            "models": {
                m: {
                    str(int(row["n"])): {
                        "icc": float(row["icc"]),
                        "ci": [float(row["icc_ci_lo"]), float(row["icc_ci_hi"])],
                    }
                    for _, row in g.sort_values("n").iterrows()
                }
                for m, g in icc_n.groupby("model")
            },
        },
        "icc_overall_ci": {
            "ci_method": (
                "prompt-cluster bootstrap percentile 95%, resample prompts within "
                "model, 2000 reps"
            ),
            "n_boot": int(args.boot),
            "models": {
                m: {
                    "icc": float(icc_overall[m]["icc"]),
                    "ci": [float(icc_overall[m]["ci_lo"]), float(icc_overall[m]["ci_hi"])],
                }
                for m in sorted(icc_overall)
            },
        },
        "stable_wrong_mode": {m: stable_wrong_mode(g) for m, g in df.groupby("model")},
        "reachable_overall": {m: float(reach_overall[m]["reachable_rate"])
                              for m in sorted(reach_overall)},
        "unreachable_share_by_n": {
            m: {int(n): float((g.groupby("prompt_id")["exact"].max() == 0).mean())
                for n, g in d.groupby("n")}
            for m, d in df.groupby("model")
        },
        "reachability": {
            "reachable_rate_ci_method": (
                "Wilson score 95% interval over prompts (prompt-level binary outcome)"
            ),
            "success_at_k_ci_method": (
                "prompt-cluster bootstrap percentile 95%, resample prompts within "
                "model x N, 2000 reps"
            ),
            "success_at_k_ci_ks": [4, 8],
            "models": {
                m: {
                    str(int(row["n"])): {
                        "prompts": int(row["prompts"]),
                        "seeds": int(row["seeds"]),
                        "reachable_rate": float(row["reachable_rate"]),
                        "reachable_rate_ci": [float(row["reachable_rate_ci_lo"]),
                                              float(row["reachable_rate_ci_hi"])],
                        "unreachable_rate": float(row["unreachable_rate"]),
                        "unreachable_rate_ci": [float(row["unreachable_rate_ci_lo"]),
                                                float(row["unreachable_rate_ci_hi"])],
                        "success@4": _curve_value(row["success@k"], 4),
                        "success@4_ci": [float(row["success@4_ci_lo"]),
                                         float(row["success@4_ci_hi"])],
                        "success@8": _curve_value(row["success@k"], 8),
                        "success@8_ci": [float(row["success@8_ci_lo"]),
                                         float(row["success@8_ci_hi"])],
                    }
                    for _, row in g.sort_values("n").iterrows()
                }
                for m, g in summary.groupby("model")
            },
            "overall": reach_overall,
        },
        "reachability_k8": matched_report(matched, k=MATCHED_K),
        "heldout_success": heldout_report(
            held, split=8, all_models=sorted(seeds_by_model)
        ),
        "zero_success_upper_bound": {
            "method": (
                "exact one-sided 95% Clopper-Pearson upper bound for 0 successes in n "
                "seeds: p_upper = 1 - alpha**(1/n), alpha = 0.05; rule of three not used"
            ),
            "alpha": ALPHA,
            "rule_of_three_used": False,
            "applies_to": (
                "per-prompt per-seed success probability p (not the fraction of prompts "
                "that are reachable)"
            ),
            "by_seed_count": {
                str(n): clopper_pearson_upper_zero(n)
                for n in sorted(set(seeds_by_model.values()))
            },
            "by_model": {
                m: {
                    "seeds_per_prompt": int(n),
                    "upper_bound": float(zero_bounds[m]),
                }
                for m, n in seeds_by_model.items()
            },
        },
    }
    labels = None
    if args.labels and Path(args.labels).exists():
        labels = load_labels(Path(args.labels))
        merged = labels.merge(df[["image", "pred", "n", "model"]], on="image", how="inner")
        agreement = (
            float((merged["human_count"] == merged["pred"]).mean()) if len(merged) else None
        )
        report["reference_labels"] = int(len(labels))
        report["reference_label_source"] = (
            "human audit labels (400 counts by one human annotator, blind to N)"
        )
        report["reference_vs_judge_exact_agreement"] = agreement
        report["reference_vs_judge_labeled_images"] = int(len(merged))
        # Legacy key names retained for backward compatibility with older consumers.
        report["human_labels"] = int(len(labels))
        report["human_vs_judge_exact_agreement"] = agreement
        report["human_vs_judge_labeled_images"] = int(len(merged))
    (out / "reliability.json").write_text(json.dumps(report, indent=2, default=float))

    plot_response(summary, slopes, out, labels)
    plot_icc(icc_n, out)
    plot_reachability(summary, matched, out)
    plot_success(summary, held, out)

    show = summary[["model", "n", "prompts", "seeds", "mean_count", "exact_rate",
                    "reachable_rate", "unreachable_rate"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nheld-out success@k (SD1.5 only; 8/8 seed split):")
    if len(held):
        print(held.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    else:
        print("  (no prompts with >= 16 seeds)")
    print("\nmatched k=8 reachability (overall):")
    overall = matched[matched["scope"] == "overall"]
    if len(overall):
        cols = ["model", "prompts", "reachable_first_k", "reachable_first_k_ci_lo",
                "reachable_first_k_ci_hi", "reachable_subset_avg",
                "reachable_subset_avg_ci_lo", "reachable_subset_avg_ci_hi"]
        print(overall[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(json.dumps({
        "slopes": slopes,
        "icc": report["icc"],
        "stable_wrong_mode": report["stable_wrong_mode"],
        "zero_success_upper_bound_by_model": {
            m: {"seeds_per_prompt": n, "upper_bound": zero_bounds[m]}
            for m, n in seeds_by_model.items()
        },
    }, indent=2))
    print(f"\nwrote figures + reliability.json -> {out}")


if __name__ == "__main__":
    main()
