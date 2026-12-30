"""Prompt-intervention analysis: do phrasing, scene and layout move the count?

The three intervention arms (see ``countprobe/design.py``) are read against the
reference cell -- numeral template, plain table, no layout instruction -- at the same
requested count N and the same category.  Two kinds of number come out:

  * per-arm summaries (``interventions_by_arm.csv``): exact rate, mean counted objects,
    over/under rate, between- and within-prompt spread, images per success, and
    success@4 / success@8 -- the chance that at least one of four (or eight) randomly
    drawn seeds is exact, computed per prompt with the hypergeometric formula of
    ``analyze_reliability.reachability`` and averaged over prompts;
  * paired contrasts (``interventions.json``): the treatment-minus-reference difference
    in exact rate, mean count and images per success, with a 95% cluster bootstrap over
    prompts.  Reference and treatment are paired on category x N and share every
    resample, so the two arms of a contrast are compared like for like.  A level is
    called "effective" by a heuristic set before the intervention results were analysed
    (not written in the original proposal) when the exact-rate CI and the mean-count CI both
    exclude 0.  All contrasts are exploratory: no multiplicity correction is applied.

Decision rule (also written into ``decision_rule.md``): a policy heuristic, likewise set
before the intervention results were analysed and not written in the proposal, recommends a remedy only when its
empirical success probability is at least 2x the reference's (retrying the same prompt);
otherwise "retry" is kept.  The reference cell is numeral + plain + no layout.
Interventions were only run on sd15 (SD1.5) at N = 4 and N = 8; for every other
model x N cell prompt-side remedies were not tested and retry is the reference.

Usage:
  python -m countprobe.analyze_interventions --run results/study --conf 0.25
  python -m countprobe.analyze_interventions --run results/study --conf 0.25 --boot 500 --seed 1

Outputs (in --out, default <run>/interventions):
  interventions_by_arm.csv      per model x arm level x N summary
  interventions.json            paired contrasts, effectiveness verdicts, decision rows
  interventions_exact_rate.png  exact rate vs N by phrasing template, one panel per model
  interventions_mean_count.png  E[counted] vs N by phrasing template, one panel per model
  scene_effect.png              plain / cluttered / realistic at N = 4, 8; two metric rows
                                (exact rate, mean count) x one column per model
  cost_of_remedies.png          images per success for retry, rephrase, change scene and
                                layout at N = 4, 8, per model
  decision_rule.md              generated remedy table with the recommendation per N

Assumptions:
  * the reference cell carries k = 16 seeds while phrasing / scene / layout cells carry
    k = 8, so success probabilities are per generated image, not per prompt;
  * a contrast pools the paired (category, N) units that both arms share; the difference
    of pooled means is the paired estimator and the bootstrap resamples those units;
  * arms, models or levels missing from the run are skipped with a printed warning; the
    JSON records which arm levels were actually present (``arm_levels``) and carries an
    empty ``models`` block for an arm the run does not have;
  * the cells in ``EXCLUDED_CELLS`` are dropped on load.  The car realistic-scene prompt
    asks for "other cars in the background", so a count of cars cannot be matched to
    the N requested; the exclusion was decided after the run and is recorded in
    ``interventions.json`` (``excluded_cells``).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: figures are written to disk, never shown
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import pandas as pd  # noqa: E402

from countprobe.audit import pred_at_conf  # noqa: E402
from countprobe.design import ARM_ORDER  # noqa: E402
from countprobe.prompts import PHRASINGS, SCENES  # noqa: E402

# The cell every intervention is compared against: the plain numeral request.
REFERENCE = {"phrasing": "numeral", "scene": "plain", "layout": "none"}

# Cells left out of every analysis here, decided after the run.  The car realistic scene
# reads "parked on a street with buildings and other cars in the background": the prompt
# itself asks for extra cars, so counting cars no longer measures the requested N.
EXCLUDED_CELLS = (
    {
        "category": "car",
        "scene": "realistic",
        "reason": "the prompt asks for other cars in the background, so the car count "
                  "cannot be matched to the requested N",
    },
)

# Remedies in reporting order; "retry" is the reference cell (same prompt, new seeds).
REMEDIES = ("retry", "rephrase", "change scene", "layout")

# Policy heuristic set before the intervention results were analysed (not written in the
# original proposal): a remedy must at least double the reference success probability to be recommended under this rule.
RECOMMEND_FACTOR = 2.0

# Seed budgets whose chance-of-a-correct-seed figure is reported.
SUCCESS_KS = (4, 8)

# Summary column -> per-image column, for the prompt bootstrap behind the error bars.
PER_IMAGE = {"exact_rate": "exact", "mean_count": "pred"}

# Muted palette, matching `countprobe/audit.py`.
C_REF = "#6E6E6E"
PALETTE = ("#3F6E8C", "#A9793F", "#9C4F45", "#5C7A5C", "#8A6A8E")
C_TEXT = "#4A4A4A"

SUMMARY_COLUMNS = [
    "model",
    "arm",
    "level",
    "n",
    "images",
    "prompts",
    "seeds_per_prompt",
    "mean_count",
    "exact_rate",
    "over_rate",
    "under_rate",
    "sd_between_prompts",
    "mean_within_prompt_sd",
    "images_per_success",
    "success@4",
    "success@8",
]

SUM_COLUMNS = (
    "images_t",
    "images_r",
    "exact_t",
    "exact_r",
    "count_t",
    "count_r",
    "abs_err_t",
    "abs_err_r",
)


# ---------------------------------------------------------------- data


def find_manifests(run: Path) -> dict[str, Path]:
    """Model name -> ``manifest_<model>.jsonl`` path, discovered from the run directory."""
    manifests: dict[str, Path] = {}
    for path in sorted(run.glob("manifest_*.jsonl")):
        model = path.stem[len("manifest_") :]
        if model:
            manifests[model] = path
    return manifests


def load_joined(run: Path, conf: float) -> pd.DataFrame:
    """Manifest metadata joined to the judge's count at ``conf``; one row per image.

    The manifest is authoritative for prompt metadata; ``yolo_counts.jsonl`` only
    supplies ``pred``.  Rows without a usable count at this confidence are dropped with
    a warning, so a partially judged run still analyses.
    """
    manifests = find_manifests(run)
    if not manifests:
        raise FileNotFoundError(
            f"no manifest_<model>.jsonl in {run}; generate the study first or pass --run"
        )

    frames = []
    for model, path in manifests.items():
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not rows:
            print(f"warning: {path} is empty; skipping model {model!r}")
            continue
        frame = pd.DataFrame(rows)
        if "model" not in frame.columns:
            frame["model"] = model
        frames.append(frame)
    if not frames:
        raise ValueError(f"every manifest in {run} is empty; nothing to analyse")

    manifest = pd.concat(frames, ignore_index=True)
    required = ("prompt_id", "image", "n", "category", "phrasing", "scene")
    missing_cols = [col for col in required if col not in manifest.columns]
    if missing_cols:
        raise ValueError(f"manifest rows are missing required column(s) {missing_cols}")
    if "layout" not in manifest.columns:
        manifest["layout"] = "none"
    manifest["layout"] = manifest["layout"].fillna("none").replace("", "none")
    manifest["n"] = manifest["n"].astype(int)

    judge_path = run / "yolo_counts.jsonl"
    if not judge_path.exists():
        raise FileNotFoundError(f"judge file not found: {judge_path}")
    counts: dict[str, int] = {}
    unusable = 0
    for line in judge_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        try:
            counts[str(rec.get("image"))] = pred_at_conf(rec["pred"], conf)
        except (KeyError, TypeError):
            unusable += 1
    if unusable:
        print(f"warning: {unusable} judge row(s) have no count at conf={conf:g}; ignored")
    if not counts:
        raise ValueError(
            f"no usable counts at conf={conf:g} in {judge_path}; "
            "regenerate yolo_counts.jsonl with that --confs value"
        )

    df = manifest.copy()
    df["image"] = df["image"].astype(str)
    df["pred"] = df["image"].map(counts)
    unjudged = df["pred"].isna()
    if unjudged.any():
        print(f"warning: {int(unjudged.sum())} manifest image(s) have no judge row; dropped")
    straight = set(df["image"].astype(str))
    extra = len(set(counts) - straight)
    if extra:
        print(f"warning: {extra} judge image(s) are not in any manifest; ignored")
    df = df.loc[~unjudged].copy()
    if df.empty:
        raise ValueError(f"no manifest image in {run} has a judge row; nothing to analyse")

    duplicated = df["image"].astype(str).duplicated()
    if duplicated.any():
        print(f"warning: {int(duplicated.sum())} duplicate image row(s); kept the first")
        df = df.loc[~duplicated].copy()

    df = drop_excluded(df)

    df["model"] = df["model"].astype(str)
    df["pred"] = df["pred"].astype(int)
    df["exact"] = df["pred"] == df["n"]
    df["err"] = df["pred"] - df["n"]
    df["abs_err"] = df["err"].abs()
    df["over"] = df["err"] > 0
    df["under"] = df["err"] < 0
    return df[
        [
            "model",
            "prompt_id",
            "category",
            "n",
            "phrasing",
            "scene",
            "layout",
            "seed",
            "image",
            "pred",
            "exact",
            "err",
            "abs_err",
            "over",
            "under",
        ]
    ].reset_index(drop=True)


def drop_excluded(df: pd.DataFrame) -> pd.DataFrame:
    """Remove the rows of every cell in ``EXCLUDED_CELLS``, printing how many went."""
    for cell in EXCLUDED_CELLS:
        keys = {k: v for k, v in cell.items() if k != "reason"}
        mask = np.ones(len(df), dtype=bool)
        for col, value in keys.items():
            mask &= (df[col] == value).to_numpy()
        if mask.any():
            label = ", ".join(f"{k}={v}" for k, v in keys.items())
            print(f"note: excluded {int(mask.sum())} image(s) with {label}: {cell['reason']}")
            df = df.loc[~mask].copy()
    return df


# ---------------------------------------------------------------- arms


def arm_frame(df: pd.DataFrame, arm: str, level: str) -> pd.DataFrame:
    """Rows of one arm level, with the other two factors held at their reference value.

    ``arm="main"`` is the reference cell itself (one level); the intervention arms only
    contribute the levels they add, so no row appears in two arms.
    """
    ref = REFERENCE
    if arm == "main":
        mask = (
            (df["phrasing"] == ref["phrasing"])
            & (df["scene"] == ref["scene"])
            & (df["layout"] == ref["layout"])
        )
    elif arm == "phrasing":
        mask = (
            (df["phrasing"] == level)
            & (df["scene"] == ref["scene"])
            & (df["layout"] == ref["layout"])
        )
    elif arm == "scene":
        mask = (
            (df["phrasing"] == ref["phrasing"])
            & (df["scene"] == level)
            & (df["layout"] == ref["layout"])
        )
    elif arm == "layout":
        mask = (
            (df["phrasing"] == ref["phrasing"])
            & (df["scene"] == ref["scene"])
            & (df["layout"] == level)
        )
    else:
        raise ValueError(f"unknown arm {arm!r}; choose from {list(ARM_ORDER)}")
    return df.loc[mask]


def _ordered(values, canonical) -> list[str]:
    """Canonical order first, then any unexpected levels sorted (data-driven, no crash)."""
    present = [str(v) for v in values]
    ordered: list[str] = []
    for value in canonical:
        if value in present and value not in ordered:
            ordered.append(value)
    for value in sorted(present):
        if value not in ordered:
            ordered.append(value)
    return ordered


def discover_arm_levels(df: pd.DataFrame) -> dict[str, list[str]]:
    """Arm levels actually present in the run, reference level excluded from interventions."""
    levels: dict[str, list[str]] = {"main": [], "phrasing": [], "scene": [], "layout": []}
    if len(arm_frame(df, "main", REFERENCE["phrasing"])):
        levels["main"] = [REFERENCE["phrasing"]]

    phrasing = df.loc[(df["scene"] == REFERENCE["scene"]) & (df["layout"] == REFERENCE["layout"]), "phrasing"]
    levels["phrasing"] = [l for l in _ordered(phrasing.unique(), PHRASINGS) if l != REFERENCE["phrasing"]]

    scene = df.loc[(df["phrasing"] == REFERENCE["phrasing"]) & (df["layout"] == REFERENCE["layout"]), "scene"]
    levels["scene"] = [l for l in _ordered(scene.unique(), SCENES) if l != REFERENCE["scene"]]

    layout = df.loc[(df["phrasing"] == REFERENCE["phrasing"]) & (df["scene"] == REFERENCE["scene"]), "layout"]
    levels["layout"] = [l for l in _ordered(layout.unique(), ("none", "row")) if l != REFERENCE["layout"]]

    return levels


# ---------------------------------------------------------------- statistics


def success_at_k(exact_sum: np.ndarray, images: np.ndarray, k: int) -> float:
    """P(at least one exact seed in a random k-subset), averaged over prompts.

    Same hypergeometric formula as ``analyze_reliability.reachability``: with c exact
    seeds out of m, ``1 - C(m-c, k) / C(m, k)``; a prompt with fewer than k seeds
    contributes 1 when it has any exact seed and 0 otherwise.
    """
    probs = []
    for c, m in zip(exact_sum, images):
        c, m = int(c), int(m)
        if m >= k:
            probs.append(1.0 - math.comb(m - c, k) / math.comb(m, k))
        else:
            probs.append(float(c > 0))
    return float(np.mean(probs)) if probs else float("nan")


def _ci(values, lo: float = 2.5, hi: float = 97.5, min_valid: int = 50) -> tuple[float, float]:
    """Percentile interval over the finite bootstrap values; nan when too few remain."""
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size < min_valid:
        return float("nan"), float("nan")
    p = np.percentile(arr, [lo, hi])
    return float(p[0]), float(p[1])


def _excludes_zero(lo: float, hi: float) -> bool:
    return bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0))


def cluster_ci(df: pd.DataFrame, value: str, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    """95% percentile CI for the image-weighted mean of ``value``, resampling prompts.

    Prompts, not images, are the resampling unit: seeds of one prompt are correlated, so
    an image-level bootstrap would understate the interval.
    """
    per_prompt = df.groupby("prompt_id", sort=True)
    sums = per_prompt[value].sum().to_numpy(float)
    sizes = per_prompt.size().to_numpy(float)
    n_prompts = sums.size
    if n_boot <= 0 or n_prompts < 2:
        return float("nan"), float("nan")
    draws = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_prompts, n_prompts)
        total = sizes[idx].sum()
        draws[b] = sums[idx].sum() / total if total > 0 else float("nan")
    return _ci(draws)


# ---------------------------------------------------------------- per-arm summary


def summarize_cell(model: str, arm: str, level: str, n: int, sub: pd.DataFrame) -> dict:
    """Every per-arm number reported for one model x arm level x N cell."""
    per_prompt = sub.groupby("prompt_id", sort=True)
    sizes = per_prompt.size().to_numpy(float)
    prompt_means = per_prompt["pred"].mean().to_numpy(float)
    exact_sum = per_prompt["exact"].sum().to_numpy(float)
    within = per_prompt["pred"].std(ddof=1).to_numpy(float)
    within = within[np.isfinite(within)]

    exact_rate = float(sub["exact"].mean())
    row = {
        "model": model,
        "arm": arm,
        "level": level,
        "n": int(n),
        "images": int(len(sub)),
        "prompts": int(len(sizes)),
        "seeds_per_prompt": float(len(sub) / len(sizes)),
        "mean_count": float(sub["pred"].mean()),
        "exact_rate": exact_rate,
        "over_rate": float(sub["over"].mean()),
        "under_rate": float(sub["under"].mean()),
        "sd_between_prompts": float(prompt_means.std(ddof=1)) if prompt_means.size > 1 else float("nan"),
        "mean_within_prompt_sd": float(within.mean()) if within.size else float("nan"),
        # 1/exact_rate is undefined at zero: reported as nan and flagged ">k" in print.
        "images_per_success": (1.0 / exact_rate) if exact_rate > 0 else float("nan"),
    }
    for k in SUCCESS_KS:
        row[f"success@{k}"] = success_at_k(exact_sum, sizes, k)
    return row


def summarize_by_arm(df: pd.DataFrame) -> pd.DataFrame:
    """One row per model x arm level x requested count N, in canonical arm order."""
    levels = discover_arm_levels(df)
    rows: list[dict] = []
    for model in sorted(df["model"].unique()):
        for arm in ARM_ORDER:
            for level in levels.get(arm, []):
                sub = arm_frame(df, arm, level)
                sub = sub[sub["model"] == model]
                if sub.empty:
                    print(
                        f"warning: model {model!r} has no rows for arm {arm!r} "
                        f"level {level!r}; skipped"
                    )
                    continue
                for n, cell in sub.groupby("n", sort=True):
                    rows.append(summarize_cell(model, arm, level, int(n), cell))

    if not rows:
        raise ValueError("no arm cell found in the run: cannot summarise interventions")

    out = pd.DataFrame(rows)
    out["_arm_order"] = out["arm"].map({arm: i for i, arm in enumerate(ARM_ORDER)})
    out = out.sort_values(["model", "_arm_order", "level", "n"], kind="stable")
    return out[SUMMARY_COLUMNS].reset_index(drop=True)


# ---------------------------------------------------------------- paired contrasts


def _unit_table(treat: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    """One row per category x N pair shared by the treatment and the reference cell."""
    keys = ["category", "n"]

    def aggregate(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.groupby(keys, sort=True).agg(
            exact=("exact", "sum"),
            images=("exact", "size"),
            count=("pred", "sum"),
            abs_err=("abs_err", "sum"),
        )

    left = aggregate(treat).add_suffix("_t")
    right = aggregate(ref).add_suffix("_r")
    return left.join(right, how="inner").reset_index()


def _metrics(sums: dict[str, float]) -> dict[str, float]:
    """Contrast metrics from summed counts over the resampled pair units."""
    blank = {
        key: float("nan")
        for key in ("exact_t", "exact_r", "exact_diff", "count_t", "count_r", "count_diff",
                    "ips_t", "ips_r", "ips_diff", "closer_diff")
    }
    t_images, r_images = sums["images_t"], sums["images_r"]
    if t_images <= 0 or r_images <= 0:
        return blank

    exact_t = sums["exact_t"] / t_images
    exact_r = sums["exact_r"] / r_images
    count_t = sums["count_t"] / t_images
    count_r = sums["count_r"] / r_images
    ips_t = 1.0 / exact_t if exact_t > 0 else float("nan")
    ips_r = 1.0 / exact_r if exact_r > 0 else float("nan")
    blank.update(
        exact_t=exact_t,
        exact_r=exact_r,
        exact_diff=exact_t - exact_r,
        count_t=count_t,
        count_r=count_r,
        count_diff=count_t - count_r,
        ips_t=ips_t,
        ips_r=ips_r,
        ips_diff=(ips_t - ips_r) if np.isfinite(ips_t) and np.isfinite(ips_r) else float("nan"),
        # > 0 when the treatment count is closer to the requested N than the reference.
        closer_diff=sums["abs_err_r"] / r_images - sums["abs_err_t"] / t_images,
    )
    return blank


def _bootstrap_metrics(table: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Bootstrap the paired difference in exact rate, mean count and images per success."""
    track = ("exact_diff", "count_diff", "ips_diff")
    draws = {key: np.full(max(n_boot, 0), np.nan) for key in track}
    units = len(table)
    if n_boot <= 0 or units < 2:
        return draws
    arrays = {name: table[name].to_numpy(float) for name in SUM_COLUMNS}
    for b in range(n_boot):
        idx = rng.integers(0, units, units)
        point = _metrics({name: float(arr[idx].sum()) for name, arr in arrays.items()})
        for key in track:
            draws[key][b] = point[key]
    return draws


def _contrast_block(point: dict, draws: dict[str, np.ndarray], prefix: str) -> dict:
    """Treatment, reference, paired difference and 95% CI for one metric."""
    lo, hi = _ci(draws.get(f"{prefix}_diff", []))
    return {
        "treatment": point[f"{prefix}_t"],
        "reference": point[f"{prefix}_r"],
        "difference": point[f"{prefix}_diff"],
        "lo": lo,
        "hi": hi,
        "excludes_zero": _excludes_zero(lo, hi),
    }


def paired_contrast(treat: pd.DataFrame, ref: pd.DataFrame, n_boot: int,
                    rng: np.random.Generator) -> dict | None:
    """One arm level against the reference cell, paired on category x N.

    Returns ``None`` when the two arms share no (category, N) unit.  With a single unit
    the bootstrap cannot say anything, so the interval is nan but the point estimate
    is still reported.
    """
    if treat.empty or ref.empty:
        return None
    table = _unit_table(treat, ref)
    if table.empty:
        return None

    point = _metrics({name: float(table[name].sum()) for name in SUM_COLUMNS})
    draws = _bootstrap_metrics(table, n_boot, rng)

    exact = _contrast_block(point, draws, "exact")
    count = _contrast_block(point, draws, "count")
    ips = _contrast_block(point, draws, "ips")

    effective = exact["excludes_zero"] and count["excludes_zero"]
    if not effective:
        direction = "inconclusive"
    elif point["exact_diff"] > 0 and point["closer_diff"] > 0:
        direction = "improves"
    elif point["exact_diff"] < 0 and point["closer_diff"] < 0:
        direction = "worsens"
    else:
        direction = "mixed"

    per_n = {}
    for n, sub_table in table.groupby("n", sort=True):
        n_point = _metrics({name: float(sub_table[name].sum()) for name in SUM_COLUMNS})
        n_draws = _bootstrap_metrics(sub_table, n_boot, rng)
        n_exact = _contrast_block(n_point, n_draws, "exact")
        n_count = _contrast_block(n_point, n_draws, "count")
        per_n[int(n)] = {
            "units": int(len(sub_table)),
            "exact_rate": n_exact,
            "mean_count": n_count,
            "images_per_success": _contrast_block(n_point, n_draws, "ips"),
            "effective": bool(n_exact["excludes_zero"] and n_count["excludes_zero"]),
        }

    return {
        "units": int(len(table)),
        "units_by_n": {int(n): int(c) for n, c in table.groupby("n", sort=True).size().items()},
        "images": {"treatment": int(len(treat)), "reference": int(len(ref))},
        "paired_images": {
            "treatment": int(table["images_t"].sum()),
            "reference": int(table["images_r"].sum()),
        },
        "exact_rate": exact,
        "mean_count": count,
        "images_per_success": ips,
        "mean_abs_error_change": float(point["closer_diff"]),
        "effective": bool(effective),
        "effective_by_n": {int(n): bool(block["effective"]) for n, block in per_n.items()},
        "direction": direction,
        "per_n": per_n,
    }


def reference_block(summary: pd.DataFrame, model: str) -> list[dict]:
    """The reference cell's per-N numbers, for the decision rule and the JSON."""
    sub = summary[(summary["model"] == model) & (summary["arm"] == "main")].sort_values("n")
    out = []
    for _, row in sub.iterrows():
        out.append(
            {
                "n": int(row["n"]),
                "images": int(row["images"]),
                "prompts": int(row["prompts"]),
                "seeds_per_prompt": float(row["seeds_per_prompt"]),
                "exact_rate": float(row["exact_rate"]),
                "mean_count": float(row["mean_count"]),
                "images_per_success": float(row["images_per_success"]),
                **{f"success@{k}": float(row[f"success@{k}"]) for k in SUCCESS_KS},
            }
        )
    return out


def paired_contrasts(df: pd.DataFrame, summary: pd.DataFrame, n_boot: int, seed: int) -> dict:
    """Every intervention family against the reference cell, per model and level.

    Each model draws from its own generator started at ``seed``, so adding a model to the
    run (e.g. FLUX.1-schnell's phrasing arm) leaves the other models' intervals unchanged.
    """
    rngs: dict[str, np.random.Generator] = {}
    levels = discover_arm_levels(df)
    ref_all = arm_frame(df, "main", REFERENCE["phrasing"])
    families: dict[str, dict] = {}

    for family in ARM_ORDER:
        if family == "main":
            continue
        family_out: dict = {"models": {}}
        if not levels.get(family):
            # main() warns once about the absent arm; keep the block so consumers see it.
            families[family] = family_out
            continue

        for model in sorted(df["model"].unique()):
            ref = ref_all[ref_all["model"] == model]
            model_out: dict = {"levels": {}, "effective_levels": []}
            for level in levels[family]:
                treat = arm_frame(df, family, level)
                treat = treat[treat["model"] == model]
                if ref.empty or treat.empty:
                    missing = "reference" if ref.empty else "treatment"
                    print(
                        f"warning: {family} contrast for model {model!r} level {level!r} has no "
                        f"{missing} rows; skipped"
                    )
                    continue
                rng = rngs.setdefault(model, np.random.default_rng(seed))
                contrast = paired_contrast(treat, ref, n_boot, rng)
                if contrast is None:
                    print(
                        f"warning: {family} contrast for model {model!r} level {level!r} shares no "
                        "category x N unit with the reference; skipped"
                    )
                    continue
                contrast["level"] = level
                model_out["levels"][level] = contrast
                if contrast["effective"]:
                    model_out["effective_levels"].append(level)
                model_out.setdefault("effective_cells", []).extend(
                    {"level": level, "n": int(n)}
                    for n, flag in contrast["effective_by_n"].items()
                    if flag
                )

            if model_out["levels"]:
                family_out["models"][model] = model_out
            else:
                print(f"warning: model {model!r} has no usable {family} level; skipped")

        family_out["effective_any"] = any(
            bool(block.get("effective_levels")) for block in family_out["models"].values()
        )
        families[family] = family_out

    return {"families": families}


# ---------------------------------------------------------------- decision rule


def _arm_lookup(summary: pd.DataFrame, model: str, arm: str, level: str, n: int):
    """The summary row for one exact cell, or ``None`` when the run does not have it."""
    hit = summary[
        (summary["model"] == model)
        & (summary["arm"] == arm)
        & (summary["level"] == level)
        & (summary["n"] == n)
    ]
    return None if hit.empty else hit.iloc[0]


def _best_level(summary: pd.DataFrame, model: str, arm: str, n: int):
    """Highest exact-rate level of an intervention arm at one N (ties keep file order)."""
    sub = summary[(summary["model"] == model) & (summary["arm"] == arm) & (summary["n"] == n)]
    sub = sub.sort_values("exact_rate", ascending=False, kind="stable")
    if sub.empty:
        return None, None
    return str(sub.iloc[0]["level"]), sub.iloc[0]


def remedy_probs(summary: pd.DataFrame, model: str, n: int) -> dict[str, dict]:
    """Empirical success probability of every remedy at one (model, N).

    ``tested`` is False when the run has no cell for that remedy at this model x N
    (prompt-side interventions were only run on a subset of cells).  An untested
    remedy keeps a NaN probability, so it is never silently treated as a zero rate.
    """
    out: dict[str, dict] = {}
    retry = _arm_lookup(summary, model, "main", REFERENCE["phrasing"], n)
    out["retry"] = {
        "level": REFERENCE["phrasing"],
        "prob": float(retry["exact_rate"]) if retry is not None else float("nan"),
        "seeds_per_prompt": float(retry["seeds_per_prompt"]) if retry is not None else float("nan"),
        "images": int(retry["images"]) if retry is not None else 0,
        "tested": retry is not None,
    }
    for name, arm in (("rephrase", "phrasing"), ("change scene", "scene"), ("layout", "layout")):
        level, row = _best_level(summary, model, arm, n)
        out[name] = {
            "level": level if level is not None else "",
            "prob": float(row["exact_rate"]) if row is not None else float("nan"),
            "seeds_per_prompt": float(row["seeds_per_prompt"]) if row is not None else float("nan"),
            "images": int(row["images"]) if row is not None else 0,
            "tested": row is not None,
        }
    return out


def _cheapest(probs: dict[str, dict]) -> tuple[str | None, float]:
    """Remedy with the highest success probability (fewest images per success)."""
    available = [(name, data["prob"]) for name, data in probs.items() if np.isfinite(data["prob"])]
    if not available:
        return None, float("nan")
    # Ties prefer "retry": it needs no prompt change, so it is the cheapest to try.
    name, prob = max(available, key=lambda item: (item[1], -REMEDIES.index(item[0])))
    return name, float(prob)


def _ips(prob: float) -> float:
    """Images per success (1 / exact rate); NaN when the rate is 0 or unknown."""
    return (1.0 / prob) if np.isfinite(prob) and prob > 0 else float("nan")


def _ips_text(prob: float, seeds: float) -> str:
    """Expected images per success, or '>k' when no observed seed was exact."""
    if np.isfinite(prob) and prob > 0:
        return f"{1.0 / prob:.1f}"
    k = int(round(seeds)) if np.isfinite(seeds) else 0
    return f">{k}" if k else ">k"


def decision_rows(summary: pd.DataFrame) -> list[dict]:
    """Per model x N: tested vs untested cells, costs, and the heuristic recommendation.

    Prompt-side interventions were run only on a subset of model x N cells.  In an
    untested cell the alternative remedies have no row in the run, so no comparison
    against retry is made: the row is marked ``tested = False`` and the recommendation
    says so rather than presenting retry as the highest-probability remedy.

    The 2x recommendation factor is a policy heuristic set before the intervention
    results were analysed; it is not written in the original proposal.  For tested cells the row reports the retry exact rate and the
    best alternative exact rate separately, plus separate images-per-success values for
    retry and for the best alternative, and the recommendation states explicitly when
    the alternative is cheaper in images per success while still falling below 2x.
    """
    rows: list[dict] = []
    alt_names = ("rephrase", "change scene", "layout")
    for model in sorted(summary["model"].unique()):
        ns = sorted(int(n) for n in summary.loc[summary["model"] == model, "n"].unique())
        for n in ns:
            probs = remedy_probs(summary, model, n)
            reference = probs["retry"]["prob"]
            retry_seeds = probs["retry"]["seeds_per_prompt"]
            retry_ips = _ips(reference)
            cheapest, cheapest_prob = _cheapest(probs)
            tested_remedies = [name for name in alt_names if probs[name]["tested"]]
            tested = bool(tested_remedies)

            alt_candidates = [
                (name, probs[name])
                for name in tested_remedies
                if np.isfinite(probs[name]["prob"])
            ]
            if alt_candidates:
                best_alternative, best_alt_data = max(
                    alt_candidates,
                    key=lambda item: (item[1]["prob"], -REMEDIES.index(item[0])),
                )
                best_alt_prob = float(best_alt_data["prob"])
                best_alt_level = best_alt_data["level"] or None
                best_alt_seeds = float(best_alt_data["seeds_per_prompt"])
                best_alt_ips = _ips(best_alt_prob)
                ratio = (
                    best_alt_prob / reference
                    if np.isfinite(reference) and reference > 0
                    else (float("inf") if best_alt_prob > 0 else float("nan"))
                )
            else:
                best_alternative = None
                best_alt_prob = float("nan")
                best_alt_level = None
                best_alt_seeds = float("nan")
                best_alt_ips = float("nan")
                ratio = float("nan")

            if not tested:
                recommended = "retry"
                if np.isfinite(reference):
                    recommendation = (
                        "not tested for prompt-side remedies; retry is the reference "
                        f"(exact rate {reference:.2f} per image, "
                        f"{_ips_text(reference, retry_seeds)} images/success)"
                    )
                else:
                    recommendation = (
                        "not tested for prompt-side remedies; retry is the reference "
                        "(no reference cell at this N)"
                    )
            else:
                where = (
                    f"{best_alternative} ({best_alt_level})"
                    if best_alt_level
                    else str(best_alternative)
                )
                clears_gate = bool(
                    np.isfinite(best_alt_prob)
                    and (
                        not np.isfinite(reference)
                        or reference <= 0
                        or best_alt_prob >= RECOMMEND_FACTOR * reference
                    )
                )
                if clears_gate:
                    recommended = str(best_alternative)
                    ratio_text = (
                        f"{ratio:.1f}x" if np.isfinite(ratio) else "undefined ratio"
                    )
                    recommendation = (
                        f"use {where} under the 2x policy heuristic: exact rate "
                        f"{best_alt_prob:.2f} vs retry {reference:.2f} ({ratio_text}); "
                        f"images/success {_ips_text(best_alt_prob, best_alt_seeds)} vs retry "
                        f"{_ips_text(reference, retry_seeds)}"
                    )
                else:
                    recommended = "retry"
                    if not np.isfinite(reference):
                        recommendation = (
                            "under the 2x policy heuristic, keep retry: no retry "
                            "reference rate at this N"
                        )
                    elif not np.isfinite(best_alt_prob):
                        recommendation = (
                            "under the 2x policy heuristic, keep retry: the tested "
                            "alternatives have no usable exact-rate estimate at this N"
                        )
                    elif reference <= 0 and best_alt_prob <= 0:
                        recommendation = (
                            "under the 2x policy heuristic, keep retry: neither retry "
                            "nor the tested alternatives produced an exact count at this N"
                        )
                    else:
                        if (
                            np.isfinite(best_alt_ips)
                            and np.isfinite(retry_ips)
                            and best_alt_ips < retry_ips
                        ):
                            cost = (
                                "best alternative is cheaper in images/success "
                                f"({best_alt_ips:.1f} vs {retry_ips:.1f})"
                            )
                        elif (
                            np.isfinite(best_alt_ips)
                            and np.isfinite(retry_ips)
                            and best_alt_ips > retry_ips
                        ):
                            cost = (
                                "retry is cheaper in images/success "
                                f"({retry_ips:.1f} vs {best_alt_ips:.1f})"
                            )
                        elif np.isfinite(best_alt_ips) and np.isfinite(retry_ips):
                            cost = f"images/success are equal ({retry_ips:.1f})"
                        else:
                            cost = "images/success are not both defined"
                        ratio_text = f"{ratio:.2f}x" if np.isfinite(ratio) else "undefined ratio"
                        recommendation = (
                            "under the 2x policy heuristic, keep retry: best alternative "
                            f"{where} has exact rate {best_alt_prob:.2f} vs retry {reference:.2f} "
                            f"({ratio_text}, below 2x); {cost}"
                        )

            rows.append(
                {
                    "model": model,
                    "n": n,
                    "tested": tested,
                    "tested_remedies": tested_remedies,
                    "remedies": probs,
                    "reference_prob": float(reference),
                    "retry_exact_rate": float(reference),
                    "retry_images_per_success": retry_ips,
                    "best_alternative": best_alternative,
                    "best_alternative_level": best_alt_level,
                    "best_alternative_exact_rate": best_alt_prob,
                    "best_alternative_images_per_success": best_alt_ips,
                    "best_alternative_to_retry_ratio": ratio,
                    "cheapest": cheapest,
                    "cheapest_prob": cheapest_prob,
                    "cheapest_images_per_success": _ips(cheapest_prob),
                    "recommended": recommended,
                    "recommendation": recommendation,
                    "policy": (
                        "policy heuristic (2x reference exact rate), set before the "
                        "intervention results were analysed; not written in the original proposal"
                    ),
                }
            )
    return rows


# ---------------------------------------------------------------- plots


def _family_canonical(family: str) -> tuple[str, ...]:
    """Display order of a family's levels, from the prompt suite's own ordering."""
    if family == "phrasing":
        return PHRASINGS
    if family == "scene":
        return SCENES
    return ("none", "row")


def _clean(ax, legend: bool = True, fontsize: float = 8.0) -> None:
    ax.grid(alpha=0.25, lw=0.7)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize=fontsize)


def _asymmetric(center, lo, hi) -> np.ndarray:
    """yerr matrix for errorbar; missing intervals become zero-length whiskers."""
    center = np.asarray(center, dtype=float)
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    lower = np.clip(np.nan_to_num(center - lo, nan=0.0), 0.0, None)
    upper = np.clip(np.nan_to_num(hi - center, nan=0.0), 0.0, None)
    return np.vstack([lower, upper])


def _empty_panel(ax, message: str) -> None:
    ax.text(0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center",
            fontsize=8.5, color=C_TEXT)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)


def _phrasing_levels(summary: pd.DataFrame) -> list[str]:
    present = summary.loc[summary["arm"] == "phrasing", "level"].tolist()
    return [l for l in _ordered(present, PHRASINGS)]


def _draw_phrasing_series(ax, summary: pd.DataFrame, df: pd.DataFrame, model: str, value: str,
                          n_boot: int, rng: np.random.Generator) -> None:
    """Reference (dashed) and every phrasing template as errorbar lines, one model."""
    sub = summary[summary["model"] == model]

    ref = sub[sub["arm"] == "main"].sort_values("n")
    if ref.empty:
        _empty_panel(ax, "no reference cell in this run")
        return
    ns = ref["n"].to_numpy(int)
    ys = ref[value].to_numpy(float)
    ref_lo, ref_hi = [], []
    for n in ns:
        ci = cluster_ci(arm_frame(df, "main", REFERENCE["phrasing"]).query("model == @model and n == @n"),
                        PER_IMAGE[value], n_boot, rng)
        ref_lo.append(ci[0])
        ref_hi.append(ci[1])
    ax.errorbar(ns, ys, yerr=_asymmetric(ys, ref_lo, ref_hi), marker="o", color=C_REF, ls="--",
                lw=1.4, ms=5, capsize=3, elinewidth=1.0, label="numeral (reference)")

    for i, level in enumerate(_phrasing_levels(summary)):
        series = sub[(sub["arm"] == "phrasing") & (sub["level"] == level)].sort_values("n")
        if series.empty:
            continue
        xs = series["n"].to_numpy(int)
        vals = series[value].to_numpy(float)
        los, his = [], []
        cell = arm_frame(df, "phrasing", level)
        for n in xs:
            lo, hi = cluster_ci(cell.query("model == @model and n == @n"), PER_IMAGE[value], n_boot, rng)
            los.append(lo)
            his.append(hi)
        ax.errorbar(xs, vals, yerr=_asymmetric(vals, los, his), marker="s", color=PALETTE[i % len(PALETTE)],
                    lw=1.4, ms=4.5, capsize=3, elinewidth=1.0, label=level)


def plot_by_phrasing(summary: pd.DataFrame, df: pd.DataFrame, out: Path, value: str, ylabel: str,
                     title: str, filename: str, n_boot: int, seed: int, identity: bool = False) -> None:
    """Exact rate or mean count vs N, one panel per model, one line per template."""
    models = sorted(summary["model"].unique())
    if not models:
        print("warning: nothing to plot by phrasing")
        return
    fig, axes = plt.subplots(1, len(models), figsize=(5.6 * len(models), 4.3),
                             squeeze=False, sharey=True)
    all_ns = sorted(int(n) for n in summary["n"].unique())
    for col, (ax, model) in enumerate(zip(axes[0], models)):
        _draw_phrasing_series(ax, summary, df, model, value, n_boot, np.random.default_rng(seed + 101))
        ax.set_title(model)
        ax.set_xlabel("requested count N")
        ax.set_xticks(all_ns)
        if identity:
            hi = max(all_ns) if all_ns else 10
            ax.plot([0, hi], [0, hi], color=C_REF, ls=":", lw=0.9, label="ideal (counted = N)")
            ax.set_xlim(0, hi * 1.05)
            ax.set_ylim(0, hi * 1.08)
        else:
            ax.set_ylim(-0.03, 1.03)
        _clean(ax, legend=(col == 0))
    axes[0][0].set_ylabel(ylabel)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / filename, dpi=160)
    plt.close(fig)


def plot_exact_rate(summary: pd.DataFrame, df: pd.DataFrame, out: Path, n_boot: int, seed: int) -> None:
    """Exact-count rate vs N for every phrasing template, numeral dashed as the reference."""
    plot_by_phrasing(
        summary, df, out,
        value="exact_rate",
        ylabel="exact-count rate (counted = requested)",
        title="Exact-count accuracy by phrasing template",
        filename="interventions_exact_rate.png",
        n_boot=n_boot, seed=seed,
    )


def plot_mean_count(summary: pd.DataFrame, df: pd.DataFrame, out: Path, n_boot: int, seed: int) -> None:
    """E[counted] vs N for every phrasing template, against the identity line."""
    plot_by_phrasing(
        summary, df, out,
        value="mean_count",
        ylabel="mean counted k\u0302",
        title="Mean counted objects by phrasing template",
        filename="interventions_mean_count.png",
        n_boot=n_boot, seed=seed, identity=True,
    )


def plot_scene_effect(summary: pd.DataFrame, df: pd.DataFrame, out: Path, n_boot: int, seed: int) -> None:
    """Exact rate and mean count for each scene level at N = 4 and N = 8, per model.

    Two rows (one per metric) and one column per model, so each model reads as a panel
    pair; a diamond marks the requested count in the mean-count row.
    """
    models = sorted(summary["model"].unique())
    scenes = [REFERENCE["scene"]] + [l for l in _ordered(
        summary.loc[summary["arm"] == "scene", "level"].tolist(), SCENES)
        if l != REFERENCE["scene"]]
    has_scene = bool(summary.loc[summary["arm"] == "scene", "level"].tolist())

    fig, axes = plt.subplots(2, max(len(models), 1), figsize=(5.8 * max(len(models), 1), 6.8),
                             squeeze=False, sharex="col")

    for col, model in enumerate(models):
        rng = np.random.default_rng(seed + 202)  # per model, so panels do not depend on each other
        sub = summary[summary["model"] == model]
        main_ns = set(int(n) for n in sub.loc[sub["arm"] == "main", "n"].unique())
        treat_ns = set(int(n) for n in sub.loc[sub["arm"] == "scene", "n"].unique())
        ns = sorted(treat_ns & main_ns) or sorted(main_ns)
        ns = [n for n in ns if n in (4, 8)] or ns
        ns = ns[:2]

        for row_i, (value, ylabel) in enumerate(
            (("exact_rate", "exact-count rate"), ("mean_count", "mean counted k\u0302"))
        ):
            ax = axes[row_i][col]
            if not ns or not has_scene:
                _empty_panel(ax, "no scene levels in this run" if not has_scene else "no N = 4 / 8 cells")
                if row_i == 0:
                    ax.set_title(model)
                continue
            x = np.arange(len(ns))
            width = 0.8 / max(len(scenes), 1)
            offsets = (np.arange(len(scenes)) - (len(scenes) - 1) / 2) * width
            for j, level in enumerate(scenes):
                arm = "main" if level == REFERENCE["scene"] else "scene"
                # The main arm's single level is labelled by its phrasing, not by "plain".
                lookup_level = REFERENCE["phrasing"] if arm == "main" else level
                vals, los, his = [], [], []
                for n in ns:
                    hit = _arm_lookup(summary, model, arm, lookup_level, n)
                    if hit is None:
                        vals.append(float("nan"))
                        los.append(float("nan"))
                        his.append(float("nan"))
                        continue
                    vals.append(float(hit[value]))
                    lo, hi = cluster_ci(
                        arm_frame(df, arm, level).query("model == @model and n == @n"),
                        PER_IMAGE[value], n_boot, rng,
                    )
                    los.append(lo)
                    his.append(hi)
                vals_a = np.asarray(vals, float)
                ax.bar(x + offsets[j], vals_a, width, color=PALETTE[j % len(PALETTE)], label=level,
                       yerr=_asymmetric(vals_a, los, his), capsize=3,
                       error_kw={"elinewidth": 1.0, "ecolor": C_TEXT}, alpha=0.92)
            if row_i == 1:
                ax.plot(x, ns, marker="D", ls="none", color="#333333", ms=4, label="requested N")
            if row_i == 0:
                ax.set_title(model)
                ax.set_ylim(-0.03, 1.03)
                ax.set_xticks(x)
                ax.set_xticklabels([f"N={n}" for n in ns])
            ax.set_ylabel(ylabel if col == 0 else "")
            _clean(ax, legend=(col == 0))

    fig.suptitle("Scene complexity at N = 4 and N = 8", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "scene_effect.png", dpi=160)
    plt.close(fig)


def plot_cost_of_remedies(summary: pd.DataFrame, out: Path) -> None:
    """Images per success for every remedy at N = 4 and N = 8, per model.

    The remedy with the highest exact rate among those available is annotated above each
    N group.  Where prompt-side remedies were not run at a model x N cell, only the
    retry reference exists and the annotation says the remedies were not tested rather
    than presenting retry as a winner over alternatives.
    """
    models = sorted(summary["model"].unique())
    if not models:
        print("warning: nothing to plot for the cost of remedies")
        return

    fig, axes = plt.subplots(1, len(models), figsize=(5.8 * len(models), 4.4),
                             squeeze=False, sharey=False)
    for col, (ax, model) in enumerate(zip(axes[0], models)):
        sub = summary[summary["model"] == model]
        all_ns = sorted(int(n) for n in sub["n"].unique())
        treat_ns: set[int] = set()
        for arm in ("phrasing", "scene", "layout"):
            treat_ns |= set(int(n) for n in sub.loc[sub["arm"] == arm, "n"].unique())
        ns = [n for n in all_ns if n in treat_ns] or all_ns
        ns = [n for n in ns if n in (4, 8)] or ns
        ns = ns[:2]

        # Per N: images per success, seeds per prompt, whether the remedy exists, and
        # whether it exists but never produced an exact count.
        groups = []
        for n in ns:
            probs = remedy_probs(summary, model, n)
            ips, seeds, known, never = {}, {}, {}, {}
            for name in REMEDIES:
                prob = probs[name]["prob"]
                seeds[name] = probs[name]["seeds_per_prompt"]
                known[name] = bool(np.isfinite(prob))
                never[name] = bool(known[name] and prob <= 0)
                ips[name] = (1.0 / prob) if known[name] and prob > 0 else float("nan")
            groups.append((n, ips, seeds, known, never))

        finite = [v for _, ips, _, _, _ in groups for v in ips.values() if np.isfinite(v)]
        top = (max(finite) * 1.6) if finite else 10.0
        use_log = bool(finite) and min(finite) > 0 and max(finite) / min(finite) >= 4
        base = 0.9 if use_log else 0.0

        x = np.arange(len(groups))
        width = 0.8 / len(REMEDIES)
        offsets = (np.arange(len(REMEDIES)) - (len(REMEDIES) - 1) / 2) * width
        for i, remedy in enumerate(REMEDIES):
            for gi, (n, ips, seeds, known, never) in enumerate(groups):
                if not known[remedy]:
                    continue  # the run has no cell for this remedy at this N
                value = ips[remedy]
                pos = x[gi] + offsets[i]
                if not np.isfinite(value):
                    censored = top * 0.92
                    ax.bar(pos, censored - base, bottom=base, width=width,
                           color=PALETTE[i % len(PALETTE)], alpha=0.35, hatch="///",
                           edgecolor=PALETTE[i % len(PALETTE)])
                    flag = f">{int(round(seeds[remedy]))}" if np.isfinite(seeds[remedy]) else ">k"
                    ax.text(pos, censored * 1.02, flag, ha="center", va="bottom",
                            fontsize=7, color=C_TEXT)
                else:
                    ax.bar(pos, value - base, bottom=base, width=width,
                           color=PALETTE[i % len(PALETTE)], alpha=0.92,
                           label=remedy if gi == 0 else None)

        for gi, n in enumerate(ns):
            probs = remedy_probs(summary, model, n)
            alternatives_tested = any(
                probs[name]["tested"] for name in ("rephrase", "change scene", "layout")
            )
            cheapest, _ = _cheapest(probs)
            if not alternatives_tested:
                label = "retry (reference; remedies not tested)"
            elif cheapest is None:
                label = "no success"
            elif cheapest == "retry":
                label = "cheapest: retry"
            else:
                level = probs[cheapest]["level"]
                label = f"cheapest: {cheapest}" + (f" ({level})" if level else "")
            ax.annotate(label, (x[gi], 0.98), xycoords=("data", "axes fraction"),
                        ha="center", va="top", fontsize=7.5, color=C_TEXT)

        ax.set_xticks(x)
        ax.set_xticklabels([f"N={n}" for n in ns])
        if use_log:
            ax.set_yscale("log")
            ax.set_ylim(base, top * 1.15)
        else:
            ax.set_ylim(0, top * 1.15)
        ax.set_title(model)
        ax.set_ylabel("images per success (1 / success probability)" if col == 0 else "")
        _clean(ax, legend=False)

    handles = [Patch(facecolor=PALETTE[i % len(PALETTE)], label=remedy) for i, remedy in enumerate(REMEDIES)]
    fig.suptitle("Cost of each remedy: images needed for one exact count", fontsize=11)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.005),
               ncol=len(REMEDIES), frameon=False, fontsize=8)
    fig.savefig(out / "cost_of_remedies.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- report


def _jsonable(obj):
    """JSON-safe copy: numpy scalars unwrapped, non-finite floats -> null."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        value = float(obj)
        return None if not np.isfinite(value) else round(value, 6)
    return obj


def build_report(df: pd.DataFrame, summary: pd.DataFrame, contrasts: dict, decisions: list[dict],
                 conf: float, run: Path, n_boot: int, seed: int) -> dict:
    """The ``interventions.json`` payload."""
    tested_cells = [
        {"model": row["model"], "n": int(row["n"])} for row in decisions if row.get("tested")
    ]
    untested_cells = [
        {"model": row["model"], "n": int(row["n"])} for row in decisions if not row.get("tested")
    ]
    return {
        "conf": conf,
        "run": str(run),
        "bootstrap": {
            "n_boot": int(n_boot),
            "seed": int(seed),
            "interval": "95% percentile",
            "unit": "prompt cluster; reference and treatment share each resample, paired on category x N",
        },
        "reference_cell": dict(REFERENCE),
        "excluded_cells": [dict(cell) for cell in EXCLUDED_CELLS],
        "counts": {
            "images": int(len(df)),
            "prompts": int(df["prompt_id"].nunique()),
            "models": sorted(df["model"].unique().tolist()),
            "n_values": sorted(int(n) for n in df["n"].unique()),
        },
        "arm_levels": discover_arm_levels(df),
        "reference": {model: reference_block(summary, model) for model in sorted(df["model"].unique())},
        "families": contrasts["families"],
        "effectiveness_rule": (
            "heuristic set before the intervention results were analysed (not written in "
            "the original proposal): a level is called "
            "effective when the 95% CI of its exact-rate contrast and the 95% CI of its "
            "mean-count contrast both exclude 0; contrasts are exploratory and no "
            "multiplicity correction is applied"
        ),
        "decision_rule": {
            "rule": (
                f"policy heuristic set before the intervention results were analysed (not "
                f"written in the original proposal): a "
                f"remedy is recommended only when its empirical success probability is at "
                f"least {RECOMMEND_FACTOR:g}x the retry reference's; otherwise retry is kept. "
                "Cells where prompt-side remedies were not run are marked tested=false and "
                "retry is the reference; the 2x factor is a policy heuristic, not a "
                "cost-minimising rule"
            ),
            "factor": RECOMMEND_FACTOR,
            "set_before_results": True,
            "in_original_proposal": False,
            "tested_cells": tested_cells,
            "untested_cells": untested_cells,
            "rows": decisions,
        },
        "figures": [
            "interventions_exact_rate.png",
            "interventions_mean_count.png",
            "scene_effect.png",
            "cost_of_remedies.png",
        ],
        "notes": [
            "reference cell = numeral phrasing + plain scene + no layout, k = 16 seeds",
            "intervention cells carry k = 8 seeds, so success probabilities are per image",
            "prompt-side interventions (phrasing / scene / layout) were run only on the "
            "tested_cells listed in decision_rule; every other model x N cell is untested "
            "for prompt-side remedies, where retry is the reference and no alternative "
            "comparison is claimed",
            "the effectiveness rule and the 2x recommendation factor are heuristics set before "
            "the intervention results were analysed; neither is written in the original proposal",
            "all contrasts are exploratory; no multiplicity correction is applied across the "
            "7 pooled level contrasts plus their 14 per-N contrasts",
            "decision rows report retry and best-alternative exact rates and images-per-success "
            "separately; under the 2x heuristic retry can be kept even when the alternative "
            "is cheaper in images per success",
            "images_per_success is 1/exact_rate and is null when exact_rate == 0",
            "images_per_success contrasts are treatment minus reference, so negative is cheaper",
            "mean_abs_error_change is the reference's mean |counted - N| minus the treatment's, "
            "so positive means the treatment count is closer to N",
            "success@k is P(at least one exact seed in a random k-subset), averaged over prompts",
            "a contrast with fewer than two paired units reports a null interval",
            "excluded_cells were dropped before every table, contrast and figure; the "
            "exclusion was decided after the run",
        ],
    }


def _fmt_prob(x, nd: int = 2) -> str:
    return "–" if not np.isfinite(x) else f"{float(x):.{nd}f}"


def _fmt_ips(prob: float, seeds: float) -> str:
    """Expected images per success; '>k' when no seed was exact."""
    if np.isfinite(prob) and prob > 0:
        return f"{1.0 / prob:.1f}"
    k = int(round(seeds)) if np.isfinite(seeds) else 0
    return f">{k}" if k else ">k"


def write_decision_md(rows: list[dict], out: Path, conf: float, run: Path, n_boot: int,
                      seed: int) -> Path:
    """Generate ``decision_rule.md`` with the tested/untested remedy table per N.

    The markdown distinguishes cells where prompt-side remedies were actually run from
    cells where retry is only the untested reference, and reports retry and best
    alternative images per success in separate columns.  The 2x gate is described as a
    policy heuristic set before the results were analysed but not written in the
    proposal, and untested cells never claim
    retry beat alternatives.
    """
    def _model_display(model: str) -> str:
        return {"sd15": "sd15 (SD1.5)", "sdxl": "sdxl (SDXL)", "flux": "flux (FLUX.1-schnell)"}.get(model, model)

    tested_cells = [(row["model"], row["n"]) for row in rows if row.get("tested")]
    all_models = sorted({row["model"] for row in rows})
    tested_models = sorted({model for model, _ in tested_cells})
    untested_by_model = {
        model: [row["n"] for row in rows if row["model"] == model and not row.get("tested")]
        for model in all_models
    }
    if tested_cells:
        tested_text = "; ".join(
            f"{_model_display(model)} at N = "
            + ", ".join(str(n) for n in sorted({n for m, n in tested_cells if m == model}))
            for model in tested_models
        )
        untested_text = "; ".join(
            f"{_model_display(model)}: N = " + ", ".join(str(n) for n in ns)
            for model, ns in untested_by_model.items()
            if ns
        )
        coverage = (
            "**Coverage.** Prompt-side remedies (rephrase / change scene / layout) were run "
            f"only on {tested_text}. Cells without prompt-side remedies were not tested: "
            f"{untested_text}. Those rows are marked `tested? = no`; retry is the reference "
            "there and no alternative comparison is claimed."
        )
    else:
        coverage = (
            "**Coverage.** No prompt-side remedy cells were present in this run; every row is "
            "untested and retry is the reference."
        )

    lines = [
        "# Decision rule: retry, rephrase, change the scene, or use a layout",
        "",
        f"Generated by `countprobe.analyze_interventions` from `{Path(run).as_posix()}` at confidence "
        f"{conf:g} (bootstrap: {n_boot} resamples, seed {seed}).",
        "",
        "**Rule (policy heuristic set before the intervention results were analysed; not "
        "written in the original proposal).** A "
        "remedy is recommended only when its empirical success probability is at least "
        f"{RECOMMEND_FACTOR:g}x the retry reference's; otherwise `retry` is kept under this "
        "heuristic. The reference is the same prompt again: numeral phrasing, plain scene, no "
        "layout instruction. The 2x factor is a policy heuristic, not a cost-minimising "
        "rule, so it can keep retry even when an alternative has fewer images per success. "
        "The table reports retry and "
        "best-alternative images/success separately, and the recommendation states when the "
        "alternative is cheaper.",
        "",
        "| model | N | tested? | retry exact | retry images/success | best alternative | "
        "best-alt exact | best-alt images/success | recommendation |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        remedies = row["remedies"]
        retry_prob = row.get("reference_prob", remedies["retry"]["prob"])
        retry_seeds = remedies["retry"]["seeds_per_prompt"]
        retry_exact = _fmt_prob(retry_prob)
        retry_ips = (
            _fmt_ips(retry_prob, retry_seeds) if np.isfinite(retry_prob) else "–"
        )
        if row.get("tested") and row.get("best_alternative"):
            alt_name = row["best_alternative"]
            alt_level = row.get("best_alternative_level")
            best_alt = f"{alt_name} ({alt_level})" if alt_level else alt_name
            alt_prob = row.get("best_alternative_exact_rate", float("nan"))
            alt_seeds = remedies[alt_name]["seeds_per_prompt"]
            alt_exact = _fmt_prob(alt_prob)
            alt_ips = _fmt_ips(alt_prob, alt_seeds) if np.isfinite(alt_prob) else "–"
        else:
            best_alt, alt_exact, alt_ips = "not tested", "–", "–"
        lines.append(
            f"| {row['model']} | {row['n']} | {'yes' if row.get('tested') else 'no'} | "
            f"{retry_exact} | {retry_ips} | {best_alt} | {alt_exact} | {alt_ips} | "
            f"{row['recommendation']} |"
        )

    lines += [
        "",
        "One row per model and requested count N present in the run. `tested? = no` means no "
        "prompt-side remedy (rephrase / change scene / layout) was run at that model x N, so "
        "retry is the reference and no alternative is compared; the best-alternative columns "
        "show `not tested`. `images/success` is the expected number of generated images per "
        "exact count for that arm, i.e. 1 / exact rate; lower is cheaper. `>k` means no seed "
        "at that budget was exact, so the observed rate is 0 and the true rate is only "
        "bounded from above.",
        "",
        coverage,
        "",
        "**Seed budgets and inference.** The reference cell carries k = 16 seeds and the "
        "intervention cells k = 8, so all success probabilities are per generated image. The "
        "intervention contrasts in `interventions.json` are exploratory; no multiplicity "
        "correction is applied.",
    ]
    path = out / "decision_rule.md"
    path.write_text("\n".join(lines) + "\n")
    return path


# ---------------------------------------------------------------- printing


def _print_summary(summary: pd.DataFrame) -> None:
    header = (
        f"{'model':5s} {'arm':9s} {'level':10s} {'N':>3s} {'imgs':>5s} {'prmpt':>5s} "
        f"{'k':>4s} {'mean':>6s} {'exact':>6s} {'over':>6s} {'under':>6s} "
        f"{'imgs/succ':>9s} {'s@4':>6s} {'s@8':>6s}"
    )
    print()
    print("Per-arm summaries")
    print(header)
    print("-" * len(header))
    for _, row in summary.iterrows():
        print(
            f"{row['model']:5s} {row['arm']:9s} {row['level']:10s} {int(row['n']):3d} "
            f"{int(row['images']):5d} {int(row['prompts']):5d} {row['seeds_per_prompt']:4.1f} "
            f"{row['mean_count']:6.2f} {row['exact_rate']:6.2f} {row['over_rate']:6.2f} "
            f"{row['under_rate']:6.2f} {_fmt_ips(row['images_per_success'], row['seeds_per_prompt']):>9s} "
            f"{row['success@4']:6.2f} {row['success@8']:6.2f}"
        )
    print("-" * len(header))
    print("columns: imgs/succ = 1/exact-rate; '>k' means exact-rate 0 over k seeds per prompt")
    print("         s@4 / s@8 = chance at least one of 4/8 random seeds is exact, averaged over prompts")


def _print_contrasts(report: dict) -> None:
    print()
    print("Paired contrasts against the reference cell (treatment - reference, 95% CI)")
    header = (
        f"{'family':9s} {'model':5s} {'level':10s} {'units':>5s} {'exact diff':>21s} "
        f"{'count diff':>21s} {'imgs/succ diff':>18s} {'effective':>9s} {'direction':>12s}"
    )
    print(header)
    print("-" * len(header))
    families = report["families"]
    for family in ARM_ORDER:
        if family == "main":
            continue
        models = families.get(family, {}).get("models", {})
        if not models:
            print(f"{family:9s} {'–':5s} {'(arm absent)':10s}")
            continue
        for model in sorted(models):
            levels = models[model]["levels"]
            if not levels:
                print(f"{family:9s} {model:5s} {'(no level)':10s}")
                continue
            for level in _ordered(levels.keys(), _family_canonical(family)):
                c = levels[level]
                exact = c["exact_rate"]
                count = c["mean_count"]
                ips = c["images_per_success"]
                print(
                    f"{family:9s} {model:5s} {level:10s} {c['units']:5d} "
                    f"{_format_block(exact):>21s} {_format_block(count):>21s} "
                    f"{_signed_ips(ips):>18s} {'yes' if c['effective'] else 'no':>9s} "
                    f"{c['direction']:>12s}"
                )
    print("-" * len(header))
    print(
        "effective = heuristic set before the results were analysed (not in the original "
        "proposal): both the "
        "exact-rate and the mean-count CI exclude 0; contrasts are exploratory (no "
        "multiplicity correction)"
    )


def _format_block(block: dict, nd: int = 3) -> str:
    diff, lo, hi = block["difference"], block["lo"], block["hi"]
    if not np.isfinite(diff):
        return "     –"
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return f"{diff:+7.{nd}f} [–, –]"
    return f"{diff:+7.{nd}f} [{lo:+6.{nd}f},{hi:+6.{nd}f}]"


def _print_per_n(report: dict) -> None:
    """Per-N contrasts, where an effect that only exists at one N is visible."""
    print()
    print("Per-N paired contrasts (each level against the reference at the same N)")
    header = (
        f"{'family':9s} {'model':5s} {'level':10s} {'N':>3s} {'units':>5s} "
        f"{'exact diff':>20s} {'count diff':>20s} {'effective':>9s}"
    )
    print(header)
    print("-" * len(header))
    families = report["families"]
    for family in ARM_ORDER:
        if family == "main":
            continue
        models = families.get(family, {}).get("models", {})
        for model in sorted(models):
            levels = models[model]["levels"]
            for level in _ordered(levels.keys(), _family_canonical(family)):
                contrast = levels[level]
                for n in sorted(contrast["per_n"]):
                    cell = contrast["per_n"][n]
                    print(
                        f"{family:9s} {model:5s} {level:10s} {n:3d} {cell['units']:5d} "
                        f"{_format_block(cell['exact_rate']):>20s} "
                        f"{_format_block(cell['mean_count']):>20s} "
                        f"{'yes' if cell['effective'] else 'no':>9s}"
                    )
    print("-" * len(header))
    print("effective per N uses the same heuristic: both CIs exclude 0")


def _signed_ips(block: dict) -> str:
    """Format an images-per-success contrast, tolerating undefined endpoints."""
    diff = block["difference"]
    lo, hi = block["lo"], block["hi"]
    if not np.isfinite(diff):
        return "–"
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return f"{diff:+7.2f} [–, –]"
    return f"{diff:+7.2f} [{lo:+5.2f},{hi:+5.2f}]"


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Paired contrasts for the phrasing, scene and layout intervention arms."
    )
    ap.add_argument("--run", default="results/study")
    ap.add_argument("--conf", type=float, default=0.25,
                    help="confidence key to read from `pred` (0.15, 0.25, 0.5)")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples (0 disables CIs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="output directory (default <run>/interventions)")
    args = ap.parse_args()

    run = Path(args.run)
    out = Path(args.out) if args.out else run / "interventions"
    out.mkdir(parents=True, exist_ok=True)

    df = load_joined(run, args.conf)
    levels = discover_arm_levels(df)
    absent = [arm for arm in ARM_ORDER if not levels.get(arm)]
    if absent:
        print(f"warning: arm(s) {absent} are absent from the run; their tables, contrasts and "
              "figure series are skipped")

    summary = summarize_by_arm(df)
    summary.to_csv(out / "interventions_by_arm.csv", index=False)

    contrasts = paired_contrasts(df, summary, n_boot=args.boot, seed=args.seed)
    decisions = decision_rows(summary)
    report = build_report(df, summary, contrasts, decisions, conf=args.conf, run=run,
                          n_boot=args.boot, seed=args.seed)
    (out / "interventions.json").write_text(json.dumps(_jsonable(report), indent=2) + "\n")

    plot_exact_rate(summary, df, out, args.boot, args.seed)
    plot_mean_count(summary, df, out, args.boot, args.seed)
    plot_scene_effect(summary, df, out, args.boot, args.seed)
    plot_cost_of_remedies(summary, out)

    _print_summary(summary)
    _print_contrasts(report)
    _print_per_n(report)
    md = write_decision_md(decisions, out, args.conf, run, args.boot, args.seed)
    print()
    print(f"wrote {out/'interventions_by_arm.csv'}")
    print(f"      {out/'interventions.json'}")
    print(f"      {out/'interventions_exact_rate.png'}")
    print(f"      {out/'interventions_mean_count.png'}")
    print(f"      {out/'scene_effect.png'}")
    print(f"      {out/'cost_of_remedies.png'}")
    print(f"      {md}")


if __name__ == "__main__":
    main()
