"""Detector calibration audit: YOLO counts against human reference labels, stratified by N.

The headline reliability numbers are measured with the automatic counter, so they
inherit the counter's errors.  If the counter's own error grows with the requested
count, then "accuracy falls as N grows" could be a detector artefact rather than a
property of the generator.  This module calibrates the counter on the labelled audit
sample (TA feedback: "report the count accuracy on the labelled images, stratified by
requested count") and re-measures the trend with the human reference labels.

The primary reference is results/labels/labels_human.csv: 400 counts by one human
annotator (annotator H), blind to N.  An earlier AI-generated label set on the same 400
images (annotator A, results/labels/labels.csv) is kept for comparison; passing both
files' rows in one CSV reports human-vs-AI agreement under `annotator_agreement`.
The CSV column ``human_count`` and the JSON keys ``human_*`` hold the reference count
whatever the annotator; figures and notes call it the "human reference labels" when
the human file is used.

Usage:
  python -m countprobe.audit --labels results/labels/labels_human.csv \
      --judge results/study/yolo_counts.jsonl --conf 0.25 --out results/study/audit

Outputs (in --out):
  audit_by_n.csv          per requested count: agreement, bias + CI, MAE, kappas,
                          the paired judge-minus-reference difference, and the crude
                          bias-corrected rates for the unlabelled images
  audit_by_category.csv   the same headline numbers per category (secondary)
  audit.json              every headline number plus the sensitivity verdict
  response_curve_by_n.csv per model x N detector/reference means, exact rates and
                          slopes on the labelled subset (also in audit.json)
  judge_vs_human_by_n.png YOLO vs human reference-label exact-count rate by N, with 95% CIs
  judge_bias_by_n.png     signed bias (judge - reference) by N, with 95% CI
  agreement_by_n.png      exact agreement, Cohen's kappa, quadratic weighted kappa

Data contracts (fixed):
  labels.csv        image,prompt_id,model,n,category,seed,phrasing,scene,layout,
                    annotator,human_count   (one row per image x annotator)
  yolo_counts.jsonl one row per image; `pred` maps confidence strings to counts

Confidence intervals are percentile prompt-cluster bootstraps: the resampling unit is
the (model, prompt_id) prompt cluster, resampled with replacement within each
model x N stratum while keeping every image of a selected prompt.  All estimates for
a stratum come from the same resamples, so the paired judge-minus-reference
difference is paired by construction.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are written to disk, never shown
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

LABEL_COLUMNS = [
    "image",
    "prompt_id",
    "model",
    "n",
    "category",
    "seed",
    "phrasing",
    "scene",
    "layout",
    "annotator",
    "human_count",
]

# Muted palette: one colour per quantity, reused across the three figures.
C_JUDGE = "#3F6E8C"
C_HUMAN = "#A9793F"
C_BIAS = "#9C4F45"
C_KAPPA = "#5C7A5C"
C_WKAPPA = "#8A6A8E"
C_ZERO = "#6E6E6E"

# |slope| below this many accuracy units per requested object counts as "flat".
DEFAULT_FLAT_TOL = 0.01

METRIC_KEYS = (
    "agree_exact",
    "judge_exact",
    "human_exact",
    "paired_diff",
    "bias",
    "mae",
    "kappa",
    "wkappa",
)

BY_N_COLUMNS = [
    "n",
    "n_images",
    "agree_exact",
    "agree_exact_lo",
    "agree_exact_hi",
    "judge_exact",
    "judge_exact_lo",
    "judge_exact_hi",
    "human_exact",
    "human_exact_lo",
    "human_exact_hi",
    "paired_diff",
    "paired_diff_lo",
    "paired_diff_hi",
    "bias",
    "bias_lo",
    "bias_hi",
    "mae",
    "mae_lo",
    "mae_hi",
    "kappa",
    "kappa_lo",
    "kappa_hi",
    "wkappa",
    "wkappa_lo",
    "wkappa_hi",
]


# ---------------------------------------------------------------- small helpers


def pred_at_conf(pred, conf: float) -> int:
    """Count stored in a judge row's ``pred`` mapping under confidence ``conf``.

    The keys are strings written by ``countprobe.judges`` ("0.15", "0.25", "0.5").
    String formatting is tried first, then a numeric match, so "0.250" also works.
    """
    if not isinstance(pred, dict):
        raise TypeError(f"`pred` must map confidence -> count, got {type(pred).__name__}")
    want = float(conf)
    if str(want) in pred:
        return int(pred[str(want)])
    for key, val in pred.items():
        try:
            if abs(float(key) - want) <= 1e-9:
                return int(val)
        except (TypeError, ValueError):
            continue
    raise KeyError(
        f"confidence {conf:g} not found in pred keys {sorted(map(str, pred))}; "
        "regenerate yolo_counts.jsonl with that --confs value"
    )


def _fmt(x, nd: int = 2) -> str:
    """Format a number for stdout; an em dash for missing values."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "–"
    return "–" if not np.isfinite(v) else f"{v:.{nd}f}"


def _ci_text(lo, hi, nd: int = 2) -> str:
    try:
        a, b = float(lo), float(hi)
    except (TypeError, ValueError):
        return "–"
    if not (np.isfinite(a) and np.isfinite(b)):
        return "–"
    return f"[{round(a, nd) or 0.0:.{nd}f}, {round(b, nd) or 0.0:.{nd}f}]"


def _sstr(x, nd: int = 4) -> str:
    """Format a slope with an explicit sign; collapse -0.0 to 0.0."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "–"
    if not np.isfinite(v):
        return "–"
    return f"{(round(v, nd) or 0.0):+.{nd}f}"


def _round_half_up(x: float) -> int:
    return int(np.floor(float(x) + 0.5))


# ---------------------------------------------------------------- agreement stats


def cohen_kappa(a, b) -> float:
    """Cohen's kappa for two binary labels (used on exact-match correctness)."""
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    if a.size == 0:
        return float("nan")
    po = float((a == b).mean())
    pa = float(a.mean())
    pb = float(b.mean())
    pe = pa * pb + (1.0 - pa) * (1.0 - pb)
    if pe >= 1.0 - 1e-12:  # both labels constant -> kappa undefined
        return float("nan")
    return (po - pe) / (1.0 - pe)


def weighted_kappa(a, b, weight: str = "quadratic") -> float:
    """Weighted Cohen's kappa on ordinal counts (quadratic or linear weights)."""
    a = np.asarray(a, dtype=int)
    b = np.asarray(b, dtype=int)
    if a.size < 2:
        return float("nan")
    lo = int(min(a.min(), b.min()))
    hi = int(max(a.max(), b.max()))
    if hi <= lo:  # every count identical -> no ordinal range to disagree over
        return float("nan")
    if weight not in ("quadratic", "linear"):
        raise ValueError(f"weight must be 'quadratic' or 'linear', got {weight!r}")
    k = hi - lo + 1
    obs = np.bincount((a - lo) * k + (b - lo), minlength=k * k).reshape(k, k).astype(float)
    total = obs.sum()
    exp = np.outer(obs.sum(axis=1), obs.sum(axis=0)) / total  # expected counts under independence
    idx = np.arange(k, dtype=float)
    dist = np.abs(idx[:, None] - idx[None, :])
    w = dist**2 if weight == "quadratic" else dist
    denom = float((w * exp).sum())
    if denom <= 0:
        return float("nan")
    return float(1.0 - (w * obs).sum() / denom)


def _spearman(x, y) -> float:
    """Spearman rank correlation (average ranks for ties), NaN when undefined."""
    rx = pd.Series(np.asarray(x, dtype=float)).rank().to_numpy()
    ry = pd.Series(np.asarray(y, dtype=float)).rank().to_numpy()
    if rx.size < 3 or np.std(rx) == 0 or np.std(ry) == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _slope(y, x) -> float:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    ok = np.isfinite(y) & np.isfinite(x)
    if ok.sum() < 2 or np.ptp(x[ok]) == 0:
        return float("nan")
    return float(np.polyfit(x[ok], y[ok], 1)[0])


def _direction(slope: float, tol: float) -> str:
    if not np.isfinite(slope):
        return "undetermined"
    if slope <= -tol:
        return "decreasing"
    if slope >= tol:
        return "increasing"
    return "flat"


def _ci(values, lo: float = 2.5, hi: float = 97.5, min_valid: int = 50):
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < min_valid:
        return float("nan"), float("nan")
    p = np.percentile(arr, [lo, hi])
    return float(p[0]), float(p[1])


def _cluster_key(value) -> str:
    """Stable string key for a cluster label (scalar or tuple)."""
    if isinstance(value, (tuple, list)):
        return "|".join(str(v) for v in value)
    return str(value)


def _cluster_keys(frame: pd.DataFrame) -> list[str]:
    """Prompt-cluster key ``(model, prompt_id)`` for each row of ``frame``.

    ``prompt_id`` alone is shared between SD1.5 and SDXL (e.g. both models have a
    prompt ``dog_n2_numeral_plain``), so the model is part of the cluster key.  Rows
    with a missing prompt_id fall back to their image path so they never merge.
    """
    model = frame["model"].astype(str) if "model" in frame.columns else pd.Series(
        "all", index=frame.index
    )
    if "prompt_id" in frame.columns:
        prompt = frame["prompt_id"].astype(object)
    else:
        prompt = pd.Series(index=frame.index, dtype=object)
    if "image" in frame.columns:
        prompt = prompt.where(prompt.notna(), frame["image"].astype(object))
    prompt = prompt.where(prompt.notna(), pd.Series(frame.index.astype(str), index=frame.index))
    return [_cluster_key((m, p)) for m, p in zip(model.tolist(), prompt.tolist())]


def _strata_keys(frame: pd.DataFrame) -> list[str]:
    """Model x N stratum keys for each row of ``frame`` (both design strata kept)."""
    model = frame["model"].astype(str) if "model" in frame.columns else pd.Series(
        "all", index=frame.index
    )
    if "n" in frame.columns:
        n = frame["n"].astype(str)
    else:
        n = pd.Series("all", index=frame.index)
    return [_cluster_key((m, nn)) for m, nn in zip(model.tolist(), n.tolist())]


def cluster_groups(clusters, strata=None) -> list[list[np.ndarray]]:
    """Group row positions into prompt clusters nested in strata.

    Returns one group per stratum, sorted by stratum key; inside a stratum each prompt
    cluster is one array of row positions, sorted by cluster key.  The deterministic
    ordering makes the bootstrap invariant to the input row order.  Every image of a
    selected cluster is carried by that cluster's index array, so resampling clusters
    keeps the cluster whole.
    """
    clusters = [_cluster_key(c) for c in clusters]
    n = len(clusters)
    if strata is None:
        strata = ["all"] * n
    else:
        strata = [_cluster_key(s) for s in strata]
        if len(strata) != n:
            raise ValueError(
                f"clusters and strata must have the same length ({n} != {len(strata)})"
            )
    buckets: dict[str, dict[str, list[int]]] = {}
    for pos, (stratum, cluster) in enumerate(zip(strata, clusters)):
        buckets.setdefault(stratum, {}).setdefault(cluster, []).append(pos)
    groups: list[list[np.ndarray]] = []
    for stratum in sorted(buckets):
        by_cluster = buckets[stratum]
        groups.append(
            [np.asarray(sorted(by_cluster[key]), dtype=int) for key in sorted(by_cluster)]
        )
    return groups


def resample_cluster_indices(groups: list[list[np.ndarray]], rng: np.random.Generator) -> np.ndarray:
    """One prompt-cluster bootstrap draw: resample clusters inside every stratum.

    A stratum with k prompt clusters draws k clusters with replacement and keeps all
    images of every selected cluster.  Strata (e.g. model x N cells) are never mixed
    or dropped, so their composition is preserved in every replicate.
    """
    parts: list[np.ndarray] = []
    for group in groups:
        k = len(group)
        if k == 0:
            continue
        picks = rng.integers(0, k, k)
        for pick in picks:
            parts.append(group[int(pick)])
    if not parts:
        return np.empty(0, dtype=int)
    return np.concatenate(parts)


# ---------------------------------------------------------------- metrics


def _metrics(pred: np.ndarray, human: np.ndarray, n: np.ndarray) -> dict:
    """All stratum metrics from parallel arrays (pred/human/n per image)."""
    if pred.size == 0:
        return {key: float("nan") for key in METRIC_KEYS}
    judge_correct = pred == n
    human_correct = human == n
    err = pred - human
    return {
        "agree_exact": float((pred == human).mean()),
        "judge_exact": float(judge_correct.mean()),
        "human_exact": float(human_correct.mean()),
        "paired_diff": float(judge_correct.mean() - human_correct.mean()),
        "bias": float(err.mean()),
        "mae": float(np.abs(err).mean()),
        "kappa": cohen_kappa(judge_correct, human_correct),
        "wkappa": weighted_kappa(pred, human),
    }


def bootstrap_ci(pred, human, n, n_boot: int = 2000, seed: int = 0,
                 clusters=None, strata=None) -> dict:
    """Percentile bootstrap CIs for every metric, resampling prompt clusters.

    ``pred``, ``human`` and ``n`` are per-image arrays.  When ``clusters`` is given,
    the resampling unit is the prompt cluster (with every one of its images kept) and
    clusters are resampled within each stratum given by ``strata``; a stratum's
    cluster count is preserved.  When ``clusters`` is None the old image-level
    bootstrap is used (each image is its own cluster).
    """
    ci = {f"{key}_{side}": float("nan") for key in METRIC_KEYS for side in ("lo", "hi")}
    pred = np.asarray(pred, dtype=float)
    human = np.asarray(human, dtype=float)
    n = np.asarray(n, dtype=float)
    m = int(pred.size)
    if n_boot <= 0 or m < 3:
        return ci
    rng = np.random.default_rng(seed)
    if clusters is None and strata is None:
        groups = None
    else:
        if clusters is None:
            clusters = np.arange(m)
        groups = cluster_groups(clusters, strata)
    samples = {key: [] for key in METRIC_KEYS}
    for _ in range(n_boot):
        if groups is None:
            idx = rng.integers(0, m, m)
        else:
            idx = resample_cluster_indices(groups, rng)
            if idx.size == 0:
                continue
        point = _metrics(pred[idx], human[idx], n[idx])
        for key in METRIC_KEYS:
            samples[key].append(point[key])
    for key in METRIC_KEYS:
        lo, hi = _ci(samples[key])
        ci[f"{key}_lo"], ci[f"{key}_hi"] = lo, hi
    return ci


def stratum_row(sub: pd.DataFrame, label, n_boot: int, seed: int) -> dict:
    """One row of the per-N / per-category table.

    With the audit frames the interval uses the prompt-cluster bootstrap: the
    (model, prompt_id) clusters are resampled with replacement within model x N
    strata.  A per-N stratum has a single N, so its clusters are resampled within
    each model at that N; the overall row keeps every model x N cell.
    """
    pred = sub["judge"].to_numpy(dtype=float)
    human = sub["human"].to_numpy(dtype=float)
    n = sub["n"].to_numpy(dtype=float)
    row = {"n": label, "n_images": int(len(sub))}
    row.update(_metrics(pred, human, n))
    if n_boot > 0 and {"model", "prompt_id"} <= set(sub.columns):
        clusters = _cluster_keys(sub)
        strata = _strata_keys(sub)
    else:
        clusters = strata = None
    row.update(bootstrap_ci(pred, human, n, n_boot=n_boot, seed=seed,
                            clusters=clusters, strata=strata))
    return row


# ---------------------------------------------------------------- loading


def load_judge(paths: list[Path], conf: float) -> pd.DataFrame:
    """Read one or more yolo_counts.jsonl files and select the requested confidence."""
    rows = []
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"judge file not found: {path}")
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            try:
                pred = pred_at_conf(rec["pred"], conf)
            except KeyError as exc:
                raise KeyError(f"{path}: {exc}") from None
            rows.append(
                {
                    "image": str(rec["image"]),
                    "prompt_id": rec.get("prompt_id"),
                    "model": rec.get("model"),
                    "category": rec.get("category"),
                    "n": int(rec["n"]),
                    "judge": pred,
                }
            )
    if not rows:
        raise ValueError(f"no rows found in judge file(s): {', '.join(map(str, paths))}")
    frame = pd.DataFrame(rows)
    dup = frame["image"].duplicated()
    if dup.any():
        examples = frame.loc[dup, "image"].head(3).tolist()
        raise ValueError(
            f"judge rows contain {int(dup.sum())} duplicate image(s), e.g. {examples}; "
            "yolo_counts.jsonl must hold one row per image (concatenate, do not repeat runs)"
        )
    return frame


def load_labels(path: Path) -> pd.DataFrame:
    """Read labels.csv and enforce the fixed contract."""
    if not path.exists():
        raise FileNotFoundError(f"labels file not found: {path}")
    df = pd.read_csv(path, dtype={"image": str, "annotator": str})
    missing = [c for c in LABEL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"{path} is missing required column(s) {missing}; "
            f"the contract is exactly {LABEL_COLUMNS}"
        )
    df = df[LABEL_COLUMNS].copy()
    if df.empty:
        raise ValueError(f"{path} has no rows")
    df["image"] = df["image"].astype(str).str.strip()
    if df["image"].eq("").any():
        raise ValueError(f"{path} has {int(df['image'].eq('').sum())} row(s) with an empty image path")
    for col in ("n", "human_count"):
        try:
            df[col] = pd.to_numeric(df[col], errors="raise")
        except (TypeError, ValueError):
            bad = df[col].iloc[0] if col in df.columns else "?"
            raise ValueError(f"{path} column {col!r} is not numeric (first value: {bad!r})") from None
    if df["human_count"].isna().any():
        raise ValueError(
            f"{path} has {int(df['human_count'].isna().sum())} empty human_count value(s); "
            "label every sampled image before running the audit"
        )
    df["human_count"] = df["human_count"].astype(int)
    df["n"] = df["n"].astype(int)
    df["annotator"] = df["annotator"].fillna("unknown").astype(str).str.strip().replace("", "unknown")

    dup = int(df.duplicated(subset=["image", "annotator"]).sum())
    if dup:
        df = df.drop_duplicates(subset=["image", "annotator"], keep="first").copy()

    # One image cannot have two different requested counts / categories in one file.
    for col in ("n", "category", "model"):
        bad = df.groupby("image")[col].nunique()
        if (bad > 1).any():
            images = list(bad[bad > 1].index[:5])
            raise ValueError(
                f"{path} gives the same image more than one {col!r} value "
                f"({len(bad[bad > 1])} image(s), e.g. {images})"
            )
    df.attrs["duplicates_dropped"] = dup
    return df


def aggregate_labels(labels: pd.DataFrame) -> pd.DataFrame:
    """One row per image: the mean reference count (rounded) across annotators."""
    agg = (
        labels.groupby("image", sort=False)
        .agg(
            prompt_id=("prompt_id", "first"),
            model=("model", "first"),
            n=("n", "first"),
            category=("category", "first"),
            human_mean=("human_count", "mean"),
            n_annotators=("annotator", "nunique"),
        )
        .reset_index()
    )
    agg["human"] = [_round_half_up(v) for v in agg["human_mean"]]
    agg["n_annotators"] = agg["n_annotators"].astype(int)
    return agg


def annotator_agreement(labels: pd.DataFrame) -> dict:
    """Inter-annotator agreement over every pair of annotators on the same image."""
    per_image = labels.groupby("image")["annotator"].nunique()
    pairs = []
    for _, group in labels.groupby("image"):
        values = [int(v) for v in group["human_count"]]
        if len(values) >= 2:
            pairs.extend(combinations(values, 2))

    out = {
        "annotators": sorted(labels["annotator"].unique().tolist()),
        "images_total": int(per_image.size),
        "images_with_multiple_annotators": int((per_image > 1).sum()),
        "images_per_annotator_count": {
            str(int(k)): int(v) for k, v in per_image.value_counts().sort_index().items()
        },
        "n_pairs": len(pairs),
    }
    if not pairs:
        out.update(
            {
                "exact_agreement": None,
                "mean_abs_diff": None,
                "max_abs_diff": None,
                "kappa_quadratic": None,
                "kappa_linear": None,
                "note": "only one annotator per image; agreement not estimable",
            }
        )
        return out
    a = np.array([p[0] for p in pairs], dtype=int)
    b = np.array([p[1] for p in pairs], dtype=int)
    out.update(
        {
            "exact_agreement": float((a == b).mean()),
            "mean_abs_diff": float(np.abs(a - b).mean()),
            "max_abs_diff": int(np.abs(a - b).max()),
            "kappa_quadratic": weighted_kappa(a, b, "quadratic"),
            "kappa_linear": weighted_kappa(a, b, "linear"),
        }
    )
    return out


def join_verified(labels_agg: pd.DataFrame, judge: pd.DataFrame) -> pd.DataFrame:
    """Inner-join labels to judge rows on image, verifying shared metadata."""
    merged = labels_agg.merge(judge, on="image", how="inner", suffixes=("_label", "_judge"))
    if merged.empty:
        raise ValueError(
            "no image in --labels matched a row in --judge; "
            "check that both files use identical image paths"
        )

    problems = []
    for col in ("n", "category", "model"):
        a = merged[f"{col}_label"]
        b = merged[f"{col}_judge"]
        null = b.isna()
        if null.any():
            problems.append(f"{col}: {int(null.sum())} judge row(s) have no {col!r} value")
        if col == "n":
            mask = pd.to_numeric(a, errors="coerce") != pd.to_numeric(b, errors="coerce")
        else:
            mask = a.astype(str).str.strip() != b.astype(str).str.strip()
        mask = mask & ~null
        if mask.any():
            examples = merged.loc[mask, ["image", f"{col}_label", f"{col}_judge"]].head(5)
            detail = "; ".join(
                f"{row[0]}: labels={row[1]!r} judge={row[2]!r}"
                for row in examples.itertuples(index=False)
            )
            problems.append(f"{col} disagrees on {int(mask.sum())} image(s) — {detail}")
    if problems:
        raise ValueError(
            "labels and judge rows disagree about the same image; refusing to calibrate "
            "on inconsistent metadata:\n  " + "\n  ".join(problems)
        )

    matched = pd.DataFrame(
        {
            "image": merged["image"].to_numpy(),
            "prompt_id": merged["prompt_id_judge"].to_numpy(),
            "model": merged["model_judge"].astype(str).to_numpy(),
            "category": merged["category_judge"].astype(str).to_numpy(),
            "n": merged["n_judge"].astype(int).to_numpy(),
            "judge": merged["judge"].astype(int).to_numpy(),
            "human": merged["human"].astype(int).to_numpy(),
            "n_annotators": merged["n_annotators"].astype(int).to_numpy(),
        }
    )
    matched["err"] = matched["judge"] - matched["human"]
    return matched


# ---------------------------------------------------------------- sensitivity


def sensitivity(matched: pd.DataFrame, by_n: pd.DataFrame, n_boot: int, seed: int, flat_tol: float) -> dict:
    """Does the N-trend of exact-count accuracy depend on who counts: YOLO or the human reference labels?

    Both rates are on the same labeled images, per N, so the difference is paired.
    A bootstrapped slope (resampling (model, prompt_id) prompt clusters within each
    N stratum, keeping every image of a selected prompt) says whether the trend
    direction is robust to measurement instrument.  The paired slope difference is
    judge minus reference label.
    """
    ns = by_n["n"].to_numpy(dtype=float)
    rate_j = by_n["judge_exact"].to_numpy(dtype=float)
    rate_h = by_n["human_exact"].to_numpy(dtype=float)

    slope_j = _slope(rate_j, ns)
    slope_h = _slope(rate_h, ns)
    rho_j = _spearman(ns, rate_j)
    rho_h = _spearman(ns, rate_h)

    # Paired prompt-cluster bootstrap: resample (model, prompt_id) clusters within each
    # N stratum (model-balanced), refit both slopes on the same resample.
    boot_j, boot_h, boot_d = [], [], []
    strata = [(int(n), sub) for n, sub in matched.groupby("n")]
    if n_boot > 0 and len(strata) >= 2:
        rng = np.random.default_rng(seed + 1009)
        prepared = []
        for n, sub in strata:
            sub = sub.reset_index(drop=True)
            groups = cluster_groups(_cluster_keys(sub), sub["model"].astype(str).tolist())
            prepared.append(
                (
                    float(n),
                    groups,
                    sub["judge"].to_numpy(dtype=float),
                    sub["human"].to_numpy(dtype=float),
                )
            )
        for _ in range(n_boot):
            xs, js, hs = [], [], []
            for n_val, groups, pred, human in prepared:
                idx = resample_cluster_indices(groups, rng)
                xs.append(n_val)
                js.append(float((pred[idx] == n_val).mean()))
                hs.append(float((human[idx] == n_val).mean()))
            x = np.asarray(xs)
            sj = _slope(np.asarray(js), x)
            sh = _slope(np.asarray(hs), x)
            boot_j.append(sj)
            boot_h.append(sh)
            boot_d.append(sj - sh)

    def block(point, samples):
        lo, hi = _ci(samples)
        return {"slope": point, "lo": lo, "hi": hi}

    diff_lo, diff_hi = _ci(boot_d)
    direction_j = _direction(slope_j, flat_tol)
    direction_h = _direction(slope_h, flat_tol)
    changes = direction_j != direction_h
    separated = np.isfinite(diff_lo) and np.isfinite(diff_hi) and (diff_lo > 0 or diff_hi < 0)

    claim = "exact-count accuracy falls as the requested count N grows"
    supported_j = direction_j == "decreasing"
    supported_h = direction_h == "decreasing"

    if changes:
        verdict = (
            f"NOT robust: YOLO-measured accuracy is {direction_j} in N (slope {_sstr(slope_j)}/count) "
            f"but reference-label accuracy is {direction_h} in N (slope {_sstr(slope_h)}/count); "
            "the direction of the N-trend flips with the counting instrument."
        )
    elif direction_j == "flat" and direction_h == "flat":
        verdict = "consistent: neither measure shows a trend in N on the labeled subset."
    elif separated:
        verdict = (
            f"same direction ({direction_j}) but the slopes differ: judge {_sstr(slope_j)}/count vs "
            f"reference labels {_sstr(slope_h)}/count, difference CI "
            f"{_ci_text(diff_lo, diff_hi, 4)} excludes 0. "
            "The trend is not an artefact of the detector, but its steepness is."
        )
    else:
        verdict = (
            f"same direction ({direction_j}); the judge-minus-reference slope difference "
            f"{_ci_text(diff_lo, diff_hi, 4)} includes 0, so detector error does not "
            "explain the trend."
        )

    worst = by_n.loc[by_n["paired_diff"].abs().idxmax()] if len(by_n) else None
    return {
        "headline_claim": claim,
        "claim_supported_by_judge": bool(supported_j),
        "claim_supported_by_human": bool(supported_h),
        "flat_tolerance_per_count": flat_tol,
        "slope_judge": block(slope_j, boot_j),
        "slope_human": block(slope_h, boot_h),
        "slope_difference": {"value": (slope_j - slope_h) if np.isfinite(slope_j) and np.isfinite(slope_h) else float("nan"), "lo": diff_lo, "hi": diff_hi},
        "spearman_judge": rho_j,
        "spearman_human": rho_h,
        "direction_judge": direction_j,
        "direction_human": direction_h,
        "trend_direction_changes": bool(changes),
        "largest_gap": None
        if worst is None
        else {
            "n": int(worst["n"]),
            "paired_diff": float(worst["paired_diff"]),
            "paired_diff_lo": float(worst["paired_diff_lo"]),
            "paired_diff_hi": float(worst["paired_diff_hi"]),
        },
        "paired_diff_by_n": [
            {
                "n": int(r.n),
                "judge_exact": float(r.judge_exact),
                "human_exact": float(r.human_exact),
                "paired_diff": float(r.paired_diff),
                "paired_diff_lo": float(r.paired_diff_lo),
                "paired_diff_hi": float(r.paired_diff_hi),
            }
            for r in by_n.itertuples(index=False)
        ],
        "verdict": verdict,
    }


# ---------------------------------------------------------------- response curve


def response_curve(matched: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> dict:
    """Detector vs human-reference response curve on the labelled subset, by model.

    For each model, computes the detector's mean count and the reference-label mean
    count at every requested N on the same labelled images, the OLS slope of each
    per-N mean on N, and a paired prompt-cluster bootstrap (resampling (model,
    prompt_id) clusters within each N, keeping all images of a selected prompt) 95%
    CI for each slope and for the paired label-minus-detector slope difference.
    Also reports both means at N = 10 and the per-N values in machine-readable form.
    """
    df = matched.copy()
    df["model"] = df["model"].astype(str)
    n_boot = int(n_boot)
    rng = np.random.default_rng(seed + 2027)
    models_out: dict[str, dict] = {}
    for model in sorted(df["model"].unique()):
        sub = df[df["model"] == model].reset_index(drop=True)
        ns = sorted(int(n) for n in sub["n"].unique())
        blocks = []
        per_n_rows = []
        for n in ns:
            cell = sub[sub["n"] == n].reset_index(drop=True)
            judge = cell["judge"].to_numpy(dtype=float)
            reference = cell["human"].to_numpy(dtype=float)
            det_mean = float(judge.mean())
            ref_mean = float(reference.mean())
            det_exact = float((judge == n).mean())
            ref_exact = float((reference == n).mean())
            n_prompts = int(cell["prompt_id"].nunique()) if "prompt_id" in cell.columns else int(len(cell))
            per_n_rows.append(
                {
                    "n": int(n),
                    "n_images": int(len(cell)),
                    "n_prompts": n_prompts,
                    "detector_mean": det_mean,
                    "label_mean": ref_mean,
                    "label_minus_detector_mean": ref_mean - det_mean,
                    "detector_exact": det_exact,
                    "label_exact": ref_exact,
                }
            )
            groups = cluster_groups(_cluster_keys(cell), None)
            blocks.append((float(n), groups, judge, reference))

        det_means = np.asarray([r["detector_mean"] for r in per_n_rows], dtype=float)
        ref_means = np.asarray([r["label_mean"] for r in per_n_rows], dtype=float)
        x = np.asarray(ns, dtype=float)
        det_slope = _slope(det_means, x)
        ref_slope = _slope(ref_means, x)
        boot_det, boot_ref, boot_diff = [], [], []
        if n_boot > 0 and len(ns) >= 2:
            for _ in range(n_boot):
                dm, rm = [], []
                for n_val, groups, judge, reference in blocks:
                    idx = resample_cluster_indices(groups, rng)
                    dm.append(float(judge[idx].mean()))
                    rm.append(float(reference[idx].mean()))
                sd = _slope(np.asarray(dm), x)
                sr = _slope(np.asarray(rm), x)
                boot_det.append(sd)
                boot_ref.append(sr)
                boot_diff.append(sr - sd)  # label minus detector, paired on prompt clusters
        det_lo, det_hi = _ci(boot_det)
        ref_lo, ref_hi = _ci(boot_ref)
        diff_lo, diff_hi = _ci(boot_diff)
        diff_point = (
            float(ref_slope - det_slope)
            if np.isfinite(ref_slope) and np.isfinite(det_slope)
            else float("nan")
        )
        n10 = next((r for r in per_n_rows if r["n"] == 10), None)
        n10_means = (
            {
                "detector": n10["detector_mean"],
                "label": n10["label_mean"],
                "difference": n10["label_minus_detector_mean"],
            }
            if n10 is not None
            else None
        )
        models_out[model] = {
            "n_values": ns,
            "n_images": int(len(sub)),
            "n_prompts": int(sub["prompt_id"].nunique()) if "prompt_id" in sub.columns else int(len(sub)),
            "by_n": per_n_rows,
            "detector_mean_by_n": [
                {"n": r["n"], "mean": r["detector_mean"]} for r in per_n_rows
            ],
            "label_mean_by_n": [{"n": r["n"], "mean": r["label_mean"]} for r in per_n_rows],
            "detector_slope": {"slope": det_slope, "lo": det_lo, "hi": det_hi},
            "label_slope": {"slope": ref_slope, "lo": ref_lo, "hi": ref_hi},
            "slope_difference": {
                "value": diff_point,
                "label_minus_detector": diff_point,
                "lo": diff_lo,
                "hi": diff_hi,
                "excludes_zero": bool(
                    np.isfinite(diff_lo) and np.isfinite(diff_hi) and (diff_lo > 0 or diff_hi < 0)
                ),
            },
            "n10_means": n10_means,
        }
    return {
        "note": (
            "Human reference labels vs the YOLO detector on the same labelled images. "
            "Slopes are OLS slopes of the per-N mean count on N (each N weighted equally); "
            "the paired difference is label minus detector and its bootstrap resamples "
            "(model, prompt_id) prompt clusters within each N, keeping all images of a "
            "selected prompt."
        ),
        "slope_unit": "counted objects per requested object (slope of mean count on N)",
        "bootstrap": {
            "n_boot": n_boot,
            "seed": int(seed),
            "interval": "95% percentile",
            "unit": "(model, prompt_id) prompt cluster resampled within each (model, N) cell",
        },
        "models": models_out,
    }


# ---------------------------------------------------------------- bias correction


def bias_correction(judge: pd.DataFrame, matched: pd.DataFrame, n_boot: int, seed: int, flat_tol: float) -> dict:
    """Crude linear-bias correction for the unlabelled images, per N.

    For each N, subtract the labeled subset's mean signed bias (judge - reference) from
    the judge count, round to the nearest integer, and recompute the exact rate.
    This is a first-order correction: it assumes the bias at a given N is additive
    and constant, which is exactly the assumption the sensitivity table tests.
    Report it next to the raw numbers, never instead of them.
    """
    bias_by_n = matched.groupby("n")["err"].mean().to_dict()
    labelled = set(matched["image"].tolist())
    judge = judge.copy()
    judge["labelled"] = judge["image"].isin(labelled)
    unlabelled = judge[~judge["labelled"]].copy()

    rows = []
    for n, sub in unlabelled.groupby("n"):
        bias = bias_by_n.get(int(n), float("nan"))
        raw = float((sub["judge"] == n).mean())
        if np.isfinite(bias):
            corrected_counts = np.floor(sub["judge"].to_numpy(dtype=float) - bias + 0.5).astype(int)
            corrected = float((corrected_counts == n).mean())
        else:
            corrected = float("nan")
        rows.append(
            {
                "n": int(n),
                "n_images": int(len(sub)),
                "judge_bias_applied": bias,
                "raw_exact": raw,
                "corrected_exact": corrected,
            }
        )
    rows.sort(key=lambda r: r["n"])

    # Bootstrap the corrected-vs-raw gap over unlabelled prompt clusters, within N and
    # model strata (all images of a selected prompt stay together).
    def _aggregate(sample: pd.DataFrame) -> tuple[float, float]:
        raws, cors = [], []
        for n, sub in sample.groupby("n"):
            bias = bias_by_n.get(int(n), float("nan"))
            raws.extend((sub["judge"] == n).astype(float).tolist())
            if np.isfinite(bias):
                fixed = np.floor(sub["judge"].to_numpy(dtype=float) - bias + 0.5)
                cors.extend((fixed == n).astype(float).tolist())
        return float(np.mean(raws)) if raws else float("nan"), float(np.mean(cors)) if cors else float("nan")

    raw_all, corr_all = _aggregate(unlabelled) if len(unlabelled) else (float("nan"), float("nan"))
    gaps = []
    if n_boot > 0 and len(unlabelled) >= 3:
        rng = np.random.default_rng(seed + 7)
        cell_groups = []
        for n, sub in unlabelled.groupby("n"):
            sub = sub.reset_index(drop=True)
            groups = cluster_groups(_cluster_keys(sub), sub["model"].astype(str).tolist())
            cell_groups.append((sub, groups))
        for _ in range(n_boot):
            parts = []
            for sub, groups in cell_groups:
                idx = resample_cluster_indices(groups, rng)
                parts.append(sub.iloc[idx])
            sample = pd.concat(parts, ignore_index=True)
            raw_b, corr_b = _aggregate(sample)
            gaps.append(corr_b - raw_b)
    gap_lo, gap_hi = _ci(gaps)

    raw_slope = _slope([r["raw_exact"] for r in rows], [r["n"] for r in rows])
    corr_slope = _slope([r["corrected_exact"] for r in rows], [r["n"] for r in rows])
    dir_raw = _direction(raw_slope, flat_tol)
    dir_corr = _direction(corr_slope, flat_tol)

    return {
        "method": (
            "crude linear bias correction: per-N mean (judge - reference label) from the labeled "
            "subset is subtracted from each judge count, rounded, then compared with N"
        ),
        "caveat": (
            "assumes an additive, constant per-N bias; it is a crude first-order "
            "correction and is reported only alongside the raw rates"
        ),
        "n_images": int(len(unlabelled)),
        "n_images_without_bias_estimate": int(
            sum(r["n_images"] for r in rows if not np.isfinite(r["judge_bias_applied"]))
        ),
        "strata_without_bias_estimate": [
            int(r["n"]) for r in rows if not np.isfinite(r["judge_bias_applied"])
        ],
        "by_n": rows,
        "overall": {
            "raw_exact": raw_all,
            "corrected_exact": corr_all,
            "difference": (corr_all - raw_all)
            if np.isfinite(raw_all) and np.isfinite(corr_all)
            else float("nan"),
            "difference_lo": gap_lo,
            "difference_hi": gap_hi,
        },
        "trend": {
            "raw_slope": raw_slope,
            "corrected_slope": corr_slope,
            "raw_direction": dir_raw,
            "corrected_direction": dir_corr,
            "direction_changes": dir_raw != dir_corr,
        },
    }


# ---------------------------------------------------------------- plots


def _clean(ax, legend: bool = True) -> None:
    ax.grid(alpha=0.25, lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if legend:
        ax.legend(frameon=False, fontsize=8.5)


def plot_rates(by_n: pd.DataFrame, overall: dict, out: Path) -> None:
    """YOLO vs human reference-label exact-count rate by requested count, 95% CIs."""
    ns = by_n["n"].to_numpy(dtype=int)
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    series = (
        ("judge_exact", "judge_exact_lo", "judge_exact_hi", C_JUDGE, "o", "YOLO counter"),
        ("human_exact", "human_exact_lo", "human_exact_hi", C_HUMAN, "s", "human reference labels"),
    )
    for col, lo_col, hi_col, colour, marker, label in series:
        y = by_n[col].to_numpy(dtype=float)
        lo = by_n[lo_col].to_numpy(dtype=float)
        hi = by_n[hi_col].to_numpy(dtype=float)
        yerr = np.vstack([np.nan_to_num(y - lo, nan=0.0), np.nan_to_num(hi - y, nan=0.0)])
        overall_rate = overall.get(col, float("nan"))
        ax.errorbar(
            ns,
            y,
            yerr=yerr,
            marker=marker,
            color=colour,
            lw=1.5,
            ms=5,
            capsize=3,
            elinewidth=1.0,
            label=f"{label} (all N: {_fmt(overall_rate)})",
        )
        if np.isfinite(overall_rate):
            ax.axhline(overall_rate, color=colour, lw=0.9, ls=":", alpha=0.65)
    ax.set_xticks(ns)
    ax.set_ylim(-0.03, 1.05)
    ax.set(
        xlabel="requested count N",
        ylabel="exact-count rate (counted = requested)",
        title="Exact-count accuracy: counter vs human reference labels",
    )
    _clean(ax)
    fig.tight_layout()
    fig.savefig(out / "judge_vs_human_by_n.png", dpi=160)
    plt.close(fig)


def plot_bias(by_n: pd.DataFrame, out: Path) -> None:
    """Signed bias (judge - reference label) by requested count, 95% CI, zero line."""
    ns = by_n["n"].to_numpy(dtype=int)
    bias = by_n["bias"].to_numpy(dtype=float)
    lo = by_n["bias_lo"].to_numpy(dtype=float)
    hi = by_n["bias_hi"].to_numpy(dtype=float)
    yerr = np.vstack([np.nan_to_num(bias - lo, nan=0.0), np.nan_to_num(hi - bias, nan=0.0)])

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.axhline(0.0, color=C_ZERO, lw=0.9, ls="--", alpha=0.8)
    ax.errorbar(
        ns,
        bias,
        yerr=yerr,
        marker="o",
        color=C_BIAS,
        lw=1.5,
        ms=5,
        capsize=3,
        elinewidth=1.0,
        label="mean (YOLO count − reference count), 95% CI",
    )
    ax.set_xticks(ns)
    ax.set(
        xlabel="requested count N",
        ylabel="signed bias (counted − reference)",
        title="Counter bias against the human reference count",
    )
    _clean(ax)
    fig.tight_layout()
    fig.savefig(out / "judge_bias_by_n.png", dpi=160)
    plt.close(fig)


def plot_agreement(by_n: pd.DataFrame, out: Path) -> None:
    """Exact agreement, Cohen's kappa (correctness), quadratic weighted kappa (counts)."""
    ns = by_n["n"].to_numpy(dtype=int)
    agree = by_n["agree_exact"].to_numpy(dtype=float)
    a_lo = by_n["agree_exact_lo"].to_numpy(dtype=float)
    a_hi = by_n["agree_exact_hi"].to_numpy(dtype=float)
    yerr = np.vstack([np.nan_to_num(agree - a_lo, nan=0.0), np.nan_to_num(a_hi - agree, nan=0.0)])

    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    ax.axhline(0.0, color=C_ZERO, lw=0.9, ls="--", alpha=0.7)
    ax.errorbar(
        ns,
        agree,
        yerr=yerr,
        marker="o",
        color=C_JUDGE,
        lw=1.5,
        ms=5,
        capsize=3,
        elinewidth=1.0,
        label="exact agreement judge = reference, 95% CI",
    )
    ax.plot(ns, by_n["kappa"], marker="^", color=C_KAPPA, lw=1.3, ms=5, ls="-",
            label="Cohen's κ (exact-match correctness)")
    ax.plot(ns, by_n["wkappa"], marker="D", color=C_WKAPPA, lw=1.3, ms=4, ls="--",
            label="quadratic weighted κ (counts)")

    vals = np.concatenate([agree, by_n["kappa"].to_numpy(float), by_n["wkappa"].to_numpy(float)])
    vals = vals[np.isfinite(vals)]
    y_lo = min(0.0, float(vals.min()) - 0.05) if vals.size else -0.1
    ax.set_xticks(ns)
    ax.set_ylim(y_lo, 1.05)
    ax.set(
        xlabel="requested count N",
        ylabel="rate / kappa",
        title="Judge–reference agreement by requested count",
    )
    _clean(ax)
    fig.tight_layout()
    fig.savefig(out / "agreement_by_n.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- json


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return None if not np.isfinite(value) else round(value, 6)
    return obj


# ---------------------------------------------------------------- main


def _print_table(by_n: pd.DataFrame, overall: dict, correction: dict, agreement: dict,
                 info: dict, sensitivity_result: dict,
                 response_curve_result: dict | None = None) -> None:
    print()
    print(f"Detector calibration vs human reference labels · conf={info['conf']:g} · "
          f"{info['matched_images']} labeled image(s) matched")
    if info["dropped_judge_rows_without_label"] or info["dropped_label_images_without_judge"]:
        print(f"  dropped: {info['dropped_judge_rows_without_label']} judge row(s) with no label, "
              f"{info['dropped_label_images_without_judge']} label image(s) with no judge row")
    print()

    header = (
        f"{'N':>3s} {'imgs':>5s} {'agree':>6s} {'YOLO@N':>7s} {'ref@N':>8s} "
        f"{'bias':>7s} {'95% CI':>17s} {'MAE':>6s} {'k':>6s} {'w-k':>6s} {'diff':>7s}"
    )
    print(header)
    print("-" * len(header))
    for row in by_n.itertuples(index=False):
        print(
            f"{int(row.n):3d} {int(row.n_images):5d} {_fmt(row.agree_exact):>6s} "
            f"{_fmt(row.judge_exact):>7s} {_fmt(row.human_exact):>8s} "
            f"{_fmt(row.bias):>7s} {_ci_text(row.bias_lo, row.bias_hi):>17s} "
            f"{_fmt(row.mae):>6s} {_fmt(row.kappa):>6s} {_fmt(row.wkappa):>6s} "
            f"{_fmt(row.paired_diff):>7s}"
        )
    print("-" * len(header))
    print(
        f"{'all':>3s} {int(overall['n_images']):5d} {_fmt(overall['agree_exact']):>6s} "
        f"{_fmt(overall['judge_exact']):>7s} {_fmt(overall['human_exact']):>8s} "
        f"{_fmt(overall['bias']):>7s} {_ci_text(overall['bias_lo'], overall['bias_hi']):>17s} "
        f"{_fmt(overall['mae']):>6s} {_fmt(overall['kappa']):>6s} {_fmt(overall['wkappa']):>6s} "
        f"{_fmt(overall['paired_diff']):>7s}"
    )
    print()
    print("columns: agree = judge count == reference count; YOLO@N / ref@N = exact vs requested N;")
    print("         bias = mean(judge - reference); k = Cohen's kappa; w-k = quadratic weighted kappa;")
    print("         diff = YOLO@N - ref@N (paired); CIs are prompt-cluster bootstrap 95% CIs")
    print()

    print(f"inter-annotator: {agreement['images_with_multiple_annotators']}/"
          f"{agreement['images_total']} image(s) double-coded · "
          f"{agreement['n_pairs']} pair(s)")
    if agreement.get("exact_agreement") is not None:
        print(f"  exact agreement {_fmt(agreement['exact_agreement'])} · "
              f"mean |diff| {_fmt(agreement['mean_abs_diff'])} · "
              f"weighted κ {_fmt(agreement['kappa_quadratic'])}")
    print()

    sens = sensitivity_result
    print(f"sensitivity: claim = {sens['headline_claim']}")
    print(f"  slope judge {_sstr(sens['slope_judge']['slope'])}/count "
          f"{_ci_text(sens['slope_judge']['lo'], sens['slope_judge']['hi'], 4)} "
          f"→ {sens['direction_judge']}")
    print(f"  slope reference labels {_sstr(sens['slope_human']['slope'])}/count "
          f"{_ci_text(sens['slope_human']['lo'], sens['slope_human']['hi'], 4)} "
          f"→ {sens['direction_human']}")
    print(f"  judge - reference slope difference "
          f"{_sstr(sens['slope_difference']['value'])}/count "
          f"{_ci_text(sens['slope_difference']['lo'], sens['slope_difference']['hi'], 4)}")
    print(f"  direction changes: {sens['trend_direction_changes']} · {sens['verdict']}")
    print()

    if response_curve_result:
        print("response curve on the labelled subset (mean count vs N, OLS slope on N):")
        for model, block in response_curve_result["models"].items():
            ds = block["detector_slope"]
            ls = block["label_slope"]
            sd = block["slope_difference"]
            n10 = block.get("n10_means")
            n10_text = (
                f" · N=10 detector {_fmt(n10['detector'])} vs labels {_fmt(n10['label'])}"
                if n10
                else ""
            )
            print(
                f"  {model}: detector {_sstr(ds['slope'])} "
                f"{_ci_text(ds['lo'], ds['hi'], 3)} · labels {_sstr(ls['slope'])} "
                f"{_ci_text(ls['lo'], ls['hi'], 3)} · label - detector "
                f"{_sstr(sd['value'])} {_ci_text(sd['lo'], sd['hi'], 3)}{n10_text}"
            )
        print()

    if correction["n_images"]:
        print(f"crude bias correction on {correction['n_images']} unlabelled image(s) "
              "(subtract per-N mean bias; see audit.json caveat):")
        for row in correction["by_n"]:
            print(f"  N={row['n']:>2d}  n={row['n_images']:>4d}  "
                  f"raw {_fmt(row['raw_exact'])} → corrected {_fmt(row['corrected_exact'])}  "
                  f"(bias {row['judge_bias_applied']:+.2f})")
        overall_corr = correction["overall"]
        print(f"  all   raw {_fmt(overall_corr['raw_exact'])} → "
              f"corrected {_fmt(overall_corr['corrected_exact'])}")
        print(f"  unlabelled trend: raw {correction['trend']['raw_direction']}, "
              f"corrected {correction['trend']['corrected_direction']} "
              f"(changes: {correction['trend']['direction_changes']})")
    else:
        print("crude bias correction: no unlabelled images in --judge, nothing to correct")
    print()


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Calibrate YOLO counts against human reference labels, by requested count."
    )
    ap.add_argument("--labels", default="results/labels/labels_human.csv")
    ap.add_argument("--judge", default="results/study/yolo_counts.jsonl",
                    help="one yolo_counts.jsonl, or several separated by commas")
    ap.add_argument("--conf", type=float, default=0.25, help="confidence key to read from `pred` (0.15, 0.25, 0.5)")
    ap.add_argument("--out", default="results/study/audit")
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples (0 disables CIs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flat-tol", type=float, default=DEFAULT_FLAT_TOL,
                    help="|slope| below this (accuracy per requested object) counts as no trend")
    args = ap.parse_args()

    labels_path = Path(args.labels)
    judge_paths = [Path(p.strip()) for p in str(args.judge).split(",") if p.strip()]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    labels = load_labels(labels_path)
    judge = load_judge(judge_paths, args.conf)
    labels_agg = aggregate_labels(labels)
    agreement = annotator_agreement(labels)
    matched = join_verified(labels_agg, judge)

    dropped_judge = int((~judge["image"].isin(set(labels_agg["image"]))).sum())
    dropped_label = int((~labels_agg["image"].isin(set(judge["image"]))).sum())

    by_n = pd.DataFrame(
        [stratum_row(sub, int(n), args.n_boot, args.seed) for n, sub in matched.groupby("n")]
    ).sort_values("n", ignore_index=True)

    overall = stratum_row(matched, "all", args.n_boot, args.seed)
    overall.pop("n")

    cat_rows = []
    for cat, sub in matched.groupby("category"):
        row = stratum_row(sub, cat, 0, args.seed)
        row["category"] = row.pop("n")
        cat_rows.append(row)
    by_category = pd.DataFrame(cat_rows).sort_values("n_images", ascending=False, ignore_index=True)

    sens = sensitivity(matched, by_n, args.n_boot, args.seed, args.flat_tol)
    response = response_curve(matched, args.n_boot, args.seed)
    correction = bias_correction(judge, matched, args.n_boot, args.seed, args.flat_tol)

    # Machine-readable per-N response-curve table (label and detector means/slopes).
    rc_rows = []
    for model, block in response["models"].items():
        ds, ls, sd = block["detector_slope"], block["label_slope"], block["slope_difference"]
        for row in block["by_n"]:
            rc_rows.append(
                {
                    "model": model,
                    **row,
                    "detector_slope": ds["slope"],
                    "detector_slope_lo": ds["lo"],
                    "detector_slope_hi": ds["hi"],
                    "label_slope": ls["slope"],
                    "label_slope_lo": ls["lo"],
                    "label_slope_hi": ls["hi"],
                    "slope_difference": sd["value"],
                    "slope_difference_lo": sd["lo"],
                    "slope_difference_hi": sd["hi"],
                }
            )
    pd.DataFrame(rc_rows).to_csv(out / "response_curve_by_n.csv", index=False)

    # Per-N table: raw labeled numbers first, the crude unlabelled correction last.
    corr_by_n = {int(r["n"]): r for r in correction["by_n"]}
    by_n["unlabeled_images"] = [int(corr_by_n.get(int(n), {}).get("n_images", 0)) for n in by_n["n"]]
    by_n["unlabeled_judge_exact"] = [
        float(corr_by_n.get(int(n), {}).get("raw_exact", float("nan"))) for n in by_n["n"]
    ]
    by_n["unlabeled_corrected_exact"] = [
        float(corr_by_n.get(int(n), {}).get("corrected_exact", float("nan"))) for n in by_n["n"]
    ]
    columns = BY_N_COLUMNS + ["unlabeled_images", "unlabeled_judge_exact", "unlabeled_corrected_exact"]
    by_n = by_n[columns]
    by_n.to_csv(out / "audit_by_n.csv", index=False)
    by_category[
        ["category", "n_images", "agree_exact", "judge_exact", "human_exact", "paired_diff", "bias", "mae", "kappa", "wkappa"]
    ].to_csv(out / "audit_by_category.csv", index=False)

    info = {
        "conf": args.conf,
        "judge_rows": int(len(judge)),
        "label_rows": int(len(labels)),
        "label_images": int(len(labels_agg)),
        "matched_images": int(len(matched)),
        "dropped_judge_rows_without_label": dropped_judge,
        "dropped_label_images_without_judge": dropped_label,
        "images_with_multiple_annotators": int((labels_agg["n_annotators"] > 1).sum()),
        "duplicate_label_rows_dropped": int(labels.attrs.get("duplicates_dropped", 0)),
        "annotators": agreement["annotators"],
    }

    report = {
        "conf": args.conf,
        "sources": {"labels": str(labels_path), "judge": [str(p) for p in judge_paths], "out": str(out)},
        "bootstrap": {
            "n_boot": int(args.n_boot),
            "seed": int(args.seed),
            "interval": (
                "95% percentile; (model, prompt_id) prompt clusters resampled with "
                "replacement within each model x N stratum, keeping all images of a "
                "selected cluster"
            ),
            "unit": "(model, prompt_id) prompt cluster; all images of a selected prompt kept",
            "strata": "model x N; both model and N strata are preserved",
        },
        "counts": info,
        "annotator_agreement": agreement,
        "overall": overall,
        "by_n": by_n.to_dict(orient="records"),
        "by_category": by_category.to_dict(orient="records"),
        "sensitivity": sens,
        "response_curve": response,
        "bias_correction": correction,
        "figures": ["judge_vs_human_by_n.png", "judge_bias_by_n.png", "agreement_by_n.png"],
        "notes": [
            "the reference labels are 400 counts by one human annotator (H), blind to N, on the "
            "main-arm sample; there is no second human annotator, so no inter-human kappa; an "
            "earlier AI-generated label set on the same images is kept in results/labels/labels.csv "
            "for comparison only",
            "the reference count per image is the mean across annotators, rounded half up "
            "(stored in the legacy human_count column)",
            "strata are unweighted per-N rates; the trend slope is the OLS slope of rate on N",
            "per-N, overall and sensitivity CIs resample (model, prompt_id) prompt clusters with "
            "replacement within model x N strata (keeping every image of a selected prompt); "
            "the old image-level bootstrap ignored the 2-3 images shared by each prompt",
            "response_curve reports the detector's per-N mean count and the human reference-label "
            "mean on the same labelled images, their OLS slopes on N, and a paired cluster "
            "bootstrap CI for each slope and for label minus detector; slope is the OLS slope "
            "of the per-N mean count on N (each N weighted equally)",
            "the bias-correction gap interval resamples unlabelled prompt clusters within N "
            "and model strata",
            "kappa is NaN when a stratum is degenerate (all correct or all wrong for both raters)",
            "the bias-corrected rates are a crude linear correction for unlabelled images and "
            "are reported next to, never instead of, the raw rates",
        ],
    }
    (out / "audit.json").write_text(json.dumps(_jsonable(report), indent=2) + "\n")

    plot_rates(by_n, overall, out)
    plot_bias(by_n, out)
    plot_agreement(by_n, out)

    _print_table(by_n, overall, correction, agreement, info, sens, response)
    print(f"wrote {out/'audit_by_n.csv'}")
    print(f"      {out/'audit_by_category.csv'}")
    print(f"      {out/'response_curve_by_n.csv'}")
    print(f"      {out/'audit.json'}")
    print(f"      {out/'judge_vs_human_by_n.png'}")
    print(f"      {out/'judge_bias_by_n.png'}")
    print(f"      {out/'agreement_by_n.png'}")


if __name__ == "__main__":
    main()
