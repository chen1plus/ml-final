"""Threshold sensitivity of the reliability, audit and intervention conclusions.

Re-runs the study's main analyses at the three stored YOLO confidence thresholds
(0.15, 0.25, 0.5) and writes one JSON appendix plus a concise console summary:

  * reliability: main-arm prompt-mean response slopes with prompt-cluster CIs, and
    reachability (overall and per N) from ``countprobe.analyze_reliability`` when its
    public functions are available, otherwise from manifest + YOLO JSON directly;
  * audit: judge and human-reference-label exact-count accuracy slopes by N, overall
    agreement, and the labelled-subset response-curve slopes from ``countprobe.audit``;
  * interventions: every paired intervention contrast (exact rate and mean count,
    pooled and per N) from ``countprobe.analyze_interventions``, plus the decision
    rows so the tested/untested coverage is visible at each threshold.

The script does not write or overwrite the main reliability / audit / intervention
outputs; it only reads the manifests, judge counts and labels.

  python scripts/threshold_sensitivity.py --run results/study \
      --labels results/labels/labels.csv --out results/study/threshold_sensitivity.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from countprobe import analyze_interventions as interventions  # noqa: E402
from countprobe import audit  # noqa: E402

DEFAULT_CONFS = (0.15, 0.25, 0.5)
MAIN_FILTER = {"phrasing": "numeral", "scene": "plain", "layout": "none"}


# ---------------------------------------------------------------- helpers


def _jsonable(obj):
    """JSON-safe copy: numpy scalars unwrapped, non-finite floats -> null."""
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


def _fmt(x, nd: int = 3, signed: bool = False) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "–"
    if not np.isfinite(v):
        return "–"
    return f"{v:+.{nd}f}" if signed else f"{v:.{nd}f}"


def _ci_text(block: dict, nd: int = 3, signed: bool = False) -> str:
    diff = block.get("difference", block.get("value"))
    lo, hi = block.get("lo"), block.get("hi")
    return (
        f"{_fmt(diff, nd, signed)} [{_fmt(lo, nd, signed)}, {_fmt(hi, nd, signed)}]"
    )


def _wilson_ci(successes: int, trials: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if trials <= 0:
        return float("nan"), float("nan")
    p = successes / trials
    denom = 1.0 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * trials)) / trials) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _success_at_k(c: int, m: int, k: int) -> float:
    if m <= 0:
        return float("nan")
    if c >= m:
        return 1.0
    if k > m:
        return float(c > 0)
    return 1.0 - math.comb(m - c, k) / math.comb(m, k)


# ---------------------------------------------------------------- reliability


def _load_main_arm(run: Path, conf: float) -> pd.DataFrame:
    """Manifest + YOLO counts at ``conf``, filtered to the main reference arm."""
    manifests = sorted(run.glob("manifest_*.jsonl"))
    if not manifests:
        raise FileNotFoundError(f"no manifest_<model>.jsonl under {run}")
    frames = []
    for path in manifests:
        model = path.stem[len("manifest_") :]
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not rows:
            continue
        frame = pd.DataFrame(rows)
        if "model" not in frame.columns:
            frame["model"] = model
        frames.append(frame)
    if not frames:
        raise ValueError(f"no manifest rows under {run}")
    man = pd.concat(frames, ignore_index=True)
    judge_path = run / "yolo_counts.jsonl"
    counts: dict[str, int] = {}
    for line in judge_path.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        try:
            counts[str(rec.get("image"))] = audit.pred_at_conf(rec["pred"], conf)
        except (KeyError, TypeError):
            continue
    man["image"] = man["image"].astype(str)
    man["pred"] = man["image"].map(counts)
    man = man.loc[man["pred"].notna()].copy()
    man["n"] = man["n"].astype(int)
    man["pred"] = man["pred"].astype(int)
    man["model"] = man["model"].astype(str)
    for col, want in MAIN_FILTER.items():
        if col in man.columns:
            man = man.loc[man[col].astype(str) == want]
    man["prompt_id"] = man["prompt_id"].astype(str) + "@" + man["model"]
    man["exact"] = man["pred"] == man["n"]
    return man.reset_index(drop=True)


def _fallback_reliability(run: Path, conf: float, n_boot: int, seed: int) -> dict:
    """Direct manifest + YOLO computation, used when analyze_reliability is unavailable."""
    df = _load_main_arm(run, conf)
    models: dict[str, dict] = {}
    rng = np.random.default_rng(seed)
    for model, g in df.groupby("model"):
        g = g.reset_index(drop=True)
        per_prompt = g.groupby("prompt_id").agg(
            n=("n", "first"),
            pred=("pred", "mean"),
            exact_sum=("exact", "sum"),
            images=("exact", "size"),
        )
        x = per_prompt["n"].to_numpy(float)
        y = per_prompt["pred"].to_numpy(float)
        slope = float(np.polyfit(x, y, 1)[0]) if len(np.unique(x)) >= 2 else float("nan")
        ids = np.arange(len(per_prompt))
        boots = []
        for _ in range(max(int(n_boot), 0)):
            take = rng.integers(0, len(ids), len(ids))
            if len(np.unique(x[take])) >= 2:
                boots.append(float(np.polyfit(x[take], y[take], 1)[0]))
        if boots:
            lo, hi = np.percentile(boots, [2.5, 97.5])
        else:
            lo = hi = float("nan")
        rows = []
        for n, cell in g.groupby("n", sort=True):
            pp = cell.groupby("prompt_id")["exact"].agg(["sum", "size"])
            c = pp["sum"].to_numpy(int)
            m = pp["size"].to_numpy(int)
            reachable = c > 0
            rlo, rhi = _wilson_ci(int(reachable.sum()), len(reachable))
            ulo, uhi = _wilson_ci(int((~reachable).sum()), len(reachable))
            row = {
                "n": int(n),
                "prompts": int(len(pp)),
                "seeds": int(np.median(m)) if len(m) else 0,
                "mean_count": float(cell["pred"].mean()),
                "exact_rate": float(cell["exact"].mean()),
                "reachable_rate": float(reachable.mean()),
                "reachable_rate_ci": [rlo, rhi],
                "unreachable_rate": float((~reachable).mean()),
                "unreachable_rate_ci": [ulo, uhi],
                "success@4": float(np.mean([_success_at_k(ci, mi, 4) for ci, mi in zip(c, m)])),
                "success@8": float(np.mean([_success_at_k(ci, mi, 8) for ci, mi in zip(c, m)])),
            }
            for k in (4, 8):
                vals = np.array([_success_at_k(ci, mi, k) for ci, mi in zip(c, m)], dtype=float)
                if len(vals):
                    bio = rng.integers(0, len(vals), (max(int(n_boot), 1), len(vals)))
                    draws = vals[bio].mean(axis=1)
                    row[f"success@{k}_ci"] = [
                        float(np.percentile(draws, 2.5)),
                        float(np.percentile(draws, 97.5)),
                    ]
                else:
                    row[f"success@{k}_ci"] = [float("nan"), float("nan")]
            rows.append(row)
        prompt_reach = g.groupby("prompt_id")["exact"].max().to_numpy(bool)
        reach_overall = float(prompt_reach.mean()) if len(prompt_reach) else float("nan")
        olo, ohi = _wilson_ci(int(prompt_reach.sum()), len(prompt_reach))
        models[model] = {
            "slope": {"slope": slope, "lo": float(lo), "hi": float(hi)},
            "reachable_overall": {
                "prompts": int(len(prompt_reach)),
                "seeds_per_prompt": int(round(np.median(g.groupby("prompt_id").size())))
                if len(prompt_reach)
                else 0,
                "reachable_rate": reach_overall,
                "reachable_rate_ci": [olo, ohi],
                "unreachable_rate": 1.0 - reach_overall if np.isfinite(reach_overall) else float("nan"),
                "unreachable_rate_ci": _wilson_ci(
                    int((~prompt_reach).sum()), len(prompt_reach)
                ),
            },
            "by_n": rows,
        }
    return {
        "source": "manifest+yolo direct fallback",
        "models": models,
    }


def reliability_block(run: Path, conf: float, n_boot: int, seed: int) -> dict:
    """Reliability slopes and reachability at one threshold.

    Prefers the public functions of ``countprobe.analyze_reliability`` (which is
    developed concurrently); if the module, a function or a signature is not in the
    expected shape, falls back to the direct manifest + YOLO computation so the
    threshold appendix can still be produced.
    """
    try:
        from countprobe import analyze_reliability as ar

        if not all(hasattr(ar, name) for name in ("load", "main_arm", "slope_with_ci")):
            raise AttributeError("analyze_reliability is missing load/main_arm/slope_with_ci")
        df = ar.main_arm(ar.load(run, conf))
        if df.empty:
            raise ValueError("main arm is empty")
        slopes = {
            str(model): ar.slope_with_ci(g, n_boot=n_boot, seed=seed)
            for model, g in df.groupby("model")
        }
        reach = None
        if hasattr(ar, "reachability"):
            try:
                reach = ar.reachability(df, n_boot=n_boot, seed=seed)
            except TypeError:
                reach = ar.reachability(df)
        overall = {}
        if hasattr(ar, "reachability_overall"):
            try:
                overall = ar.reachability_overall(df)
            except Exception:
                overall = {}
        models_out: dict[str, dict] = {}
        for model in sorted(df["model"].unique()):
            rows = []
            if isinstance(reach, pd.DataFrame) and len(reach):
                sub = reach.loc[reach["model"].astype(str) == str(model)].sort_values("n")
                for _, row in sub.iterrows():
                    record = {
                        "n": int(row["n"]),
                        "prompts": int(row.get("prompts", 0)),
                        "seeds": int(row.get("seeds", 0)),
                        "mean_count": float(row.get("mean_count", float("nan"))),
                        "exact_rate": float(row.get("exact_rate", float("nan"))),
                        "reachable_rate": float(row.get("reachable_rate", float("nan"))),
                        "unreachable_rate": float(row.get("unreachable_rate", float("nan"))),
                    }
                    if "reachable_rate_ci_lo" in row and "reachable_rate_ci_hi" in row:
                        record["reachable_rate_ci"] = [
                            float(row["reachable_rate_ci_lo"]),
                            float(row["reachable_rate_ci_hi"]),
                        ]
                    if "unreachable_rate_ci_lo" in row and "unreachable_rate_ci_hi" in row:
                        record["unreachable_rate_ci"] = [
                            float(row["unreachable_rate_ci_lo"]),
                            float(row["unreachable_rate_ci_hi"]),
                        ]
                    curve = row.get("success@k")
                    for k in (4, 8):
                        if curve is not None and len(list(curve)) >= k:
                            record[f"success@{k}"] = float(list(curve)[k - 1])
                        if f"success@{k}_ci_lo" in row and f"success@{k}_ci_hi" in row:
                            record[f"success@{k}_ci"] = [
                                float(row[f"success@{k}_ci_lo"]),
                                float(row[f"success@{k}_ci_hi"]),
                            ]
                    rows.append(record)
            if not rows:
                # reachability() unavailable: derive per-N exact/reachable rates directly.
                for n, cell in df.loc[df["model"].astype(str) == str(model)].groupby("n", sort=True):
                    pp = cell.groupby("prompt_id")["exact"].agg(["sum", "size"])
                    reachable = pp["sum"].to_numpy(int) > 0
                    rlo, rhi = _wilson_ci(int(reachable.sum()), len(reachable))
                    rows.append(
                        {
                            "n": int(n),
                            "prompts": int(len(pp)),
                            "seeds": int(round(float(pp["size"].median()))),
                            "mean_count": float(cell["pred"].mean()),
                            "exact_rate": float(cell["exact"].mean()),
                            "reachable_rate": float(reachable.mean()),
                            "reachable_rate_ci": [rlo, rhi],
                            "unreachable_rate": float((~reachable).mean()),
                            "unreachable_rate_ci": _wilson_ci(
                                int((~reachable).sum()), len(reachable)
                            ),
                        }
                    )
            o = overall.get(str(model), overall.get(model)) if overall else None
            if o is None:
                prompt_reach = (
                    df.loc[df["model"].astype(str) == str(model)]
                    .groupby("prompt_id")["exact"]
                    .max()
                    .to_numpy(bool)
                )
                o = {
                    "prompts": int(len(prompt_reach)),
                    "reachable_rate": float(prompt_reach.mean()) if len(prompt_reach) else float("nan"),
                    "reachable_rate_ci": list(
                        _wilson_ci(int(prompt_reach.sum()), len(prompt_reach))
                    ),
                }
            models_out[str(model)] = {
                "slope": slopes[str(model)],
                "reachable_overall": o,
                "by_n": rows,
            }
        return {"source": "countprobe.analyze_reliability", "models": models_out}
    except (Exception, SystemExit) as exc:
        result = _fallback_reliability(run, conf, n_boot, seed)
        result["fallback_reason"] = f"{type(exc).__name__}: {exc}"
        return result


# ---------------------------------------------------------------- audit


def audit_block(run: Path, labels_path: Path, conf: float, n_boot: int, seed: int) -> dict:
    """Audit judge/reference accuracy slopes, overall agreement and response curve."""
    labels = audit.load_labels(labels_path)
    labels_agg = audit.aggregate_labels(labels)
    judge = audit.load_judge([run / "yolo_counts.jsonl"], conf)
    matched = audit.join_verified(labels_agg, judge)
    by_n = pd.DataFrame(
        [audit.stratum_row(sub, int(n), n_boot, seed) for n, sub in matched.groupby("n")]
    ).sort_values("n", ignore_index=True)
    overall = audit.stratum_row(matched, "all", n_boot, seed)
    overall.pop("n", None)
    sens = audit.sensitivity(matched, by_n, n_boot, seed, audit.DEFAULT_FLAT_TOL)
    rc = audit.response_curve(matched, n_boot, seed)
    keep = [
        "n",
        "n_images",
        "agree_exact",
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
        "kappa",
        "wkappa",
    ]
    return {
        "source": "countprobe.audit",
        "labels_are": "human reference labels (one annotator, blind to N)",
        "matched_images": int(len(matched)),
        "overall": overall,
        "sensitivity": sens,
        "response_curve": rc,
        "by_n": [
            {key: row[key] for key in keep if key in row}
            for _, row in by_n.iterrows()
        ],
    }


# ---------------------------------------------------------------- interventions


def interventions_block(run: Path, conf: float, n_boot: int, seed: int) -> dict:
    """All pooled and per-N intervention contrasts plus tested/untested decision rows."""
    # SDXL has no prompt-side intervention cells, so summarize_by_arm / paired_contrasts
    # deliberately print warnings for it on every threshold; keep the console summary
    # concise and carry the tested/untested coverage in the JSON instead.
    with contextlib.redirect_stdout(io.StringIO()):
        df = interventions.load_joined(run, conf)
        summary = interventions.summarize_by_arm(df)
        contrasts = interventions.paired_contrasts(df, summary, n_boot=n_boot, seed=seed)
        decisions = interventions.decision_rows(summary)
    families_out: dict[str, dict] = {}
    for family, block in contrasts["families"].items():
        models_out = {}
        for model, model_block in block.get("models", {}).items():
            levels_out = {}
            for level, c in model_block.get("levels", {}).items():
                levels_out[level] = {
                    "units": c["units"],
                    "units_by_n": c["units_by_n"],
                    "exact_rate": c["exact_rate"],
                    "mean_count": c["mean_count"],
                    "images_per_success": c["images_per_success"],
                    "effective": c["effective"],
                    "effective_by_n": c["effective_by_n"],
                    "direction": c["direction"],
                    "per_n": {
                        str(n): {
                            "units": cell["units"],
                            "exact_rate": cell["exact_rate"],
                            "mean_count": cell["mean_count"],
                            "effective": cell["effective"],
                        }
                        for n, cell in c["per_n"].items()
                    },
                }
            models_out[model] = {
                "levels": levels_out,
                "effective_levels": model_block.get("effective_levels", []),
            }
        families_out[family] = {"models": models_out}
    decision_rows_out = []
    for row in decisions:
        decision_rows_out.append(
            {
                "model": row["model"],
                "n": row["n"],
                "tested": row["tested"],
                "retry_exact_rate": row["retry_exact_rate"],
                "retry_images_per_success": row["retry_images_per_success"],
                "best_alternative": row["best_alternative"],
                "best_alternative_exact_rate": row["best_alternative_exact_rate"],
                "best_alternative_images_per_success": row["best_alternative_images_per_success"],
                "recommended": row["recommended"],
                "recommendation": row["recommendation"],
            }
        )
    return {
        "source": "countprobe.analyze_interventions",
        "reference": {
            str(model): interventions.reference_block(summary, model)
            for model in sorted(df["model"].unique())
        },
        "arm_levels": interventions.discover_arm_levels(df),
        "families": families_out,
        "tested_cells": [
            {"model": row["model"], "n": row["n"]} for row in decisions if row["tested"]
        ],
        "decisions": decision_rows_out,
        "notes": [
            "contrasts are exploratory; no multiplicity correction is applied",
            "prompt-side remedies were only run on the tested_cells; elsewhere retry is the "
            "untested reference",
            "the effectiveness rule and 2x decision factor are heuristics set before the "
            "intervention results were analysed; neither is written in the original proposal",
        ],
    }


# ---------------------------------------------------------------- printing


def _print_conf(conf: float, block: dict) -> None:
    print(f"\nconf = {conf:g}")
    rel = block.get("reliability", {})
    if "error" in rel:
        print(f"  reliability: ERROR {rel['error']}")
    else:
        for model, m in sorted(rel.get("models", {}).items()):
            slope = m.get("slope", {})
            reach = m.get("reachable_overall", {})
            print(
                f"  reliability {model}: slope {_fmt(slope.get('slope'))} "
                f"[{_fmt(slope.get('lo'))}, {_fmt(slope.get('hi'))}] · "
                f"reachable {_fmt(reach.get('reachable_rate'))}"
            )
    aud = block.get("audit", {})
    if "error" in aud:
        print(f"  audit: ERROR {aud['error']}")
    else:
        sens = aud.get("sensitivity", {})
        ov = aud.get("overall", {})
        print(
            "  audit: judge slope "
            f"{_fmt(sens.get('slope_judge', {}).get('slope'), 4, True)} "
            f"[{_fmt(sens.get('slope_judge', {}).get('lo'), 4, True)}, "
            f"{_fmt(sens.get('slope_judge', {}).get('hi'), 4, True)}] · "
            "reference slope "
            f"{_fmt(sens.get('slope_human', {}).get('slope'), 4, True)} "
            f"[{_fmt(sens.get('slope_human', {}).get('lo'), 4, True)}, "
            f"{_fmt(sens.get('slope_human', {}).get('hi'), 4, True)}] · "
            f"slope diff {_fmt(sens.get('slope_difference', {}).get('value'), 4, True)} "
            f"[{_fmt(sens.get('slope_difference', {}).get('lo'), 4, True)}, "
            f"{_fmt(sens.get('slope_difference', {}).get('hi'), 4, True)}] · "
            f"overall agree {_fmt(ov.get('agree_exact'))} · "
            f"paired diff {_fmt(ov.get('paired_diff'), 3, True)}"
        )
    ints = block.get("interventions", {})
    if "error" in ints:
        print(f"  interventions: ERROR {ints['error']}")
        return
    for family, family_block in ints.get("families", {}).items():
        for model, model_block in family_block.get("models", {}).items():
            for level, c in model_block.get("levels", {}).items():
                print(
                    f"  intervention {family:8s} {model:5s} {level:10s} "
                    f"exact {_ci_text(c['exact_rate'], 3, True)} · "
                    f"count {_ci_text(c['mean_count'], 3, True)}"
                )


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Re-run reliability, audit and intervention analyses at several YOLO confidences."
    )
    ap.add_argument("--run", default="results/study")
    ap.add_argument("--labels", default="results/labels/labels_human.csv")
    ap.add_argument("--confs", default="0.15,0.25,0.5",
                    help="comma-separated confidence thresholds")
    ap.add_argument("--out", default="results/study/threshold_sensitivity.json")
    ap.add_argument("--boot", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run = Path(args.run)
    labels_path = Path(args.labels)
    out = Path(args.out)
    confs = [float(x.strip()) for x in str(args.confs).split(",") if x.strip()]

    report = {
        "run": str(run),
        "labels": str(labels_path),
        "confs": confs,
        "bootstrap": {
            "n_boot": int(args.boot),
            "seed": int(args.seed),
            "interval": "95% percentile (prompt-cluster where the analysis resamples prompts)",
        },
        "notes": [
            "the audit labels are 400 counts by one human annotator, blind to N "
            "(results/labels/labels_human.csv)",
            "reliability uses countprobe.analyze_reliability public functions when available "
            "and otherwise falls back to manifest + YOLO JSON directly",
            "all intervention contrasts are exploratory; no multiplicity correction is applied",
            "the effectiveness rule and 2x decision factor are heuristics set before the "
            "intervention results were analysed; neither is written in the original proposal",
        ],
        "by_conf": {},
    }

    print(f"Threshold sensitivity · confs {', '.join(f'{c:g}' for c in confs)} · "
          f"bootstrap {args.boot} · run {run}")
    for conf in confs:
        block: dict = {}
        try:
            block["reliability"] = reliability_block(
                run, conf, n_boot=args.boot, seed=args.seed
            )
        except (Exception, SystemExit) as exc:
            block["reliability"] = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            block["audit"] = audit_block(
                run, labels_path, conf, n_boot=args.boot, seed=args.seed
            )
        except Exception as exc:
            block["audit"] = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            block["interventions"] = interventions_block(
                run, conf, n_boot=args.boot, seed=args.seed
            )
        except Exception as exc:
            block["interventions"] = {"error": f"{type(exc).__name__}: {exc}"}
        report["by_conf"][str(conf)] = block
        _print_conf(conf, block)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_jsonable(report), indent=2) + "\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
