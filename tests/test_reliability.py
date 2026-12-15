"""Unit tests for countprobe.analyze_reliability."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from countprobe.analyze_reliability import (  # noqa: E402
    clopper_pearson_upper_zero,
    heldout_success,
    icc_oneway,
    icc_with_ci,
    matched_reachability,
    prompt_bootstrap_ci,
    reachability,
    success_at_k,
    wilson_ci,
)


def prompt_rows(model: str, n: int, prompt_id: str, flags: list[bool],
                seed_start: int = 0) -> list[dict]:
    """Build manifest-like rows for one prompt's seed outcomes."""
    return [
        {
            "model": model,
            "n": n,
            "prompt_id": prompt_id,
            "seed": seed_start + i,
            "exact": bool(flag),
            "pred": int(bool(flag)),
        }
        for i, flag in enumerate(flags)
    ]


class TestHeldoutSuccess(unittest.TestCase):
    def test_train_fail_test_succeed_scores_test_half(self) -> None:
        # First 8 seeds all fail; untouched last 8 seeds all succeed.  The old
        # Laplace-smoothed p_hat from the train half would give ~0.056 at k=1.
        rows = prompt_rows("sd15", 4, "p@sd15", [False] * 8 + [True] * 8)
        held = heldout_success(pd.DataFrame(rows), split=8, n_boot=50)
        self.assertEqual(len(held), 1)
        row = held.iloc[0]
        self.assertEqual(row["prompts"], 1)
        self.assertAlmostEqual(row["mean_p_hat"], 0.0)
        for k in range(1, 9):
            self.assertAlmostEqual(row[f"heldout_success@{k}"], 1.0)
        self.assertGreater(row["heldout_success@1"], 0.0)

    def test_train_succeed_test_fail_scores_zero(self) -> None:
        # Reverse direction: the estimation half is perfect but the held-out half
        # never succeeds.  A p_hat extrapolation would report a value near 1.
        rows = prompt_rows("sd15", 4, "p@sd15", [True] * 8 + [False] * 8)
        held = heldout_success(pd.DataFrame(rows), split=8, n_boot=50)
        row = held.iloc[0]
        self.assertAlmostEqual(row["mean_p_hat"], 1.0)
        for k in range(1, 9):
            self.assertAlmostEqual(row[f"heldout_success@{k}"], 0.0)

    def test_averages_hypergeometric_over_prompts(self) -> None:
        # Prompt 1 succeeds throughout the test half, prompt 2 fails throughout it.
        # The held-out curve is the average of per-prompt hypergeometric values
        # (0.5 at every k), not an average of p_hat extrapolations.
        rows = (
            prompt_rows("sd15", 10, "a@sd15", [False] * 8 + [True] * 8)
            + prompt_rows("sd15", 10, "b@sd15", [True] * 8 + [False] * 8)
        )
        held = heldout_success(pd.DataFrame(rows), split=8, n_boot=50)
        row = held.iloc[0]
        self.assertEqual(row["prompts"], 2)
        self.assertAlmostEqual(row["mean_p_hat"], 0.5)
        for k in range(1, 9):
            self.assertAlmostEqual(row[f"heldout_success@{k}"], 0.5)

    def test_sorts_by_seed_and_skips_short_prompts(self) -> None:
        long_rows = prompt_rows("sd15", 4, "long@sd15", [False] * 8 + [True] * 8)
        short_rows = prompt_rows("sd15", 4, "short@sd15", [True] * 8)
        # Shuffled input must still split the first 8 seeds from the last 8 seeds.
        df = pd.DataFrame(list(reversed(long_rows)) + short_rows)
        held = heldout_success(df, split=8, n_boot=50)
        self.assertEqual(len(held), 1)
        row = held.iloc[0]
        self.assertEqual(row["prompts"], 1)
        self.assertAlmostEqual(row["heldout_success@1"], 1.0)
        self.assertAlmostEqual(row["mean_p_hat"], 0.0)

    def test_sdxl_with_eight_seeds_is_absent(self) -> None:
        sdxl_rows = prompt_rows("sdxl", 4, "p@sdxl", [True] * 8)
        held = heldout_success(pd.DataFrame(sdxl_rows), split=8, n_boot=50)
        self.assertEqual(len(held), 0)

        mixed = pd.DataFrame(
            sdxl_rows
            + prompt_rows("sd15", 4, "p@sd15", [False] * 8 + [True] * 8)
        )
        held = heldout_success(mixed, split=8, n_boot=50)
        self.assertEqual(set(held["model"]), {"sd15"})


class TestSuccessAtK(unittest.TestCase):
    def test_hypergeometric_values(self) -> None:
        self.assertAlmostEqual(success_at_k(1, 8, 1), 1.0 / 8.0)
        self.assertAlmostEqual(success_at_k(2, 8, 2), 13.0 / 28.0)
        self.assertAlmostEqual(success_at_k(3, 10, 4), 5.0 / 6.0)
        self.assertAlmostEqual(success_at_k(2, 8, 1), 2.0 / 8.0)
        self.assertEqual(success_at_k(0, 16, 8), 0.0)
        self.assertEqual(success_at_k(16, 16, 8), 1.0)
        self.assertEqual(success_at_k(3, 10, 10), 1.0)
        self.assertEqual(success_at_k(0, 10, 10), 0.0)

    def test_edge_cases(self) -> None:
        self.assertEqual(success_at_k(1, 8, 9), 1.0)
        self.assertEqual(success_at_k(0, 8, 9), 0.0)
        self.assertTrue(math.isnan(success_at_k(1, 0, 1)))

    def test_monotone_in_k(self) -> None:
        vals = [success_at_k(3, 10, k) for k in range(1, 11)]
        self.assertTrue(all(b >= a for a, b in zip(vals, vals[1:])))


class TestICC(unittest.TestCase):
    def test_known_simple_dataset(self) -> None:
        # Groups [0, 2] and [4, 6]: SSB=16, SSW=4, k=2, N=4, MSB=16, MSW=2,
        # n0=2, ICC=(16-2)/(16+2)=7/9.
        df = pd.DataFrame({"prompt_id": ["a", "a", "b", "b"], "pred": [0, 2, 4, 6]})
        self.assertAlmostEqual(icc_oneway(df), 7.0 / 9.0, places=12)

    def test_perfect_between_prompt_separation(self) -> None:
        df = pd.DataFrame({"prompt_id": ["a", "a", "b", "b"], "pred": [1, 1, 3, 3]})
        self.assertAlmostEqual(icc_oneway(df), 1.0, places=12)

    def test_requires_two_prompts(self) -> None:
        df = pd.DataFrame({"prompt_id": ["a", "a"], "pred": [0, 2]})
        self.assertTrue(math.isnan(icc_oneway(df)))

    def test_bootstrap_ci_contains_point_and_resamples_prompts(self) -> None:
        rows = []
        for p in range(12):
            base = float((p * 5) % 7)
            for delta in (0, 0, 1, 1):
                rows.append({"prompt_id": f"p{p}", "pred": base + delta})
        df = pd.DataFrame(rows)
        res = icc_with_ci(df, n_boot=300, seed=0)
        point = icc_oneway(df)
        self.assertAlmostEqual(res["icc"], point)
        self.assertTrue(math.isfinite(res["ci_lo"]))
        self.assertTrue(math.isfinite(res["ci_hi"]))
        self.assertLessEqual(res["ci_lo"], point + 1e-12)
        self.assertGreaterEqual(res["ci_hi"], point - 1e-12)
        # Same seed => reproducible bootstrap interval.
        res2 = icc_with_ci(df, n_boot=300, seed=0)
        self.assertEqual(res["ci_lo"], res2["ci_lo"])
        self.assertEqual(res["ci_hi"], res2["ci_hi"])


class TestExactBinomialBound(unittest.TestCase):
    def test_clopper_pearson_zero_success_bounds(self) -> None:
        b16 = clopper_pearson_upper_zero(16)
        b8 = clopper_pearson_upper_zero(8)
        self.assertAlmostEqual(b16, 1.0 - 0.05 ** (1.0 / 16.0), places=15)
        self.assertAlmostEqual(b8, 1.0 - 0.05 ** (1.0 / 8.0), places=15)
        self.assertAlmostEqual(b16, 0.17074972298248092, places=12)
        self.assertAlmostEqual(b8, 0.31234397806636793, places=12)
        self.assertEqual(round(b16 * 100.0, 1), 17.1)
        self.assertEqual(round(b8 * 100.0, 1), 31.2)
        # Exact bound differs from the old 19% rule-of-three constant.
        self.assertLess(b16, 0.19)
        self.assertGreater(b8, b16)
        self.assertLess(clopper_pearson_upper_zero(100), b16)

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            clopper_pearson_upper_zero(0)
        with self.assertRaises(ValueError):
            clopper_pearson_upper_zero(-4)
        with self.assertRaises(ValueError):
            clopper_pearson_upper_zero(8, alpha=0.0)


class TestReachabilityHelpers(unittest.TestCase):
    def test_matched_k8_equalizes_seed_budget(self) -> None:
        # SD1.5 prompts: first 8 seeds reach one prompt only, last 8 seeds make the
        # other prompt reachable; SDXL has exactly those first 8 seeds.
        sd15_rows = (
            prompt_rows("sd15", 4, "a@sd15",
                        [True] + [False] * 7 + [True] * 8)
            + prompt_rows("sd15", 4, "b@sd15",
                          [False] * 8 + [True] * 8)
        )
        sdxl_rows = (
            prompt_rows("sdxl", 4, "a@sdxl",
                        [True] + [False] * 7)
            + prompt_rows("sdxl", 4, "b@sdxl", [False] * 8)
        )
        df = pd.DataFrame(sd15_rows + sdxl_rows)
        matched = matched_reachability(df, k=8, n_boot=100)
        by_n = matched[matched["scope"] == "by_n"].set_index("model")
        overall = matched[matched["scope"] == "overall"].set_index("model")
        self.assertEqual(set(matched["scope"]), {"by_n", "overall"})
        # Matched k=8 reachability is identical for both models (1 of 2 prompts).
        self.assertAlmostEqual(by_n.loc["sd15", "reachable_first_k"], 0.5)
        self.assertAlmostEqual(by_n.loc["sdxl", "reachable_first_k"], 0.5)
        self.assertAlmostEqual(overall.loc["sd15", "reachable_first_k"], 0.5)
        self.assertAlmostEqual(overall.loc["sdxl", "reachable_first_k"], 0.5)
        # Averaging over all 8-subsets of SD1.5's 16 seeds sees the last-8 successes.
        self.assertGreater(overall.loc["sd15", "reachable_subset_avg"], 0.9)
        self.assertAlmostEqual(overall.loc["sdxl", "reachable_subset_avg"], 0.5)

    def test_reachability_summary_ci_columns(self) -> None:
        rows = (
            prompt_rows("sd15", 4, "a@sd15", [True] + [False] * 15)
            + prompt_rows("sd15", 4, "b@sd15", [True] * 2 + [False] * 14)
        )
        summary = reachability(pd.DataFrame(rows), n_boot=100)
        self.assertEqual(len(summary), 1)
        row = summary.iloc[0]
        self.assertEqual(row["prompts"], 2)
        self.assertAlmostEqual(row["reachable_rate"], 1.0)
        self.assertAlmostEqual(row["unreachable_rate"], 0.0)
        self.assertLessEqual(row["reachable_rate_ci_lo"], row["reachable_rate"])
        self.assertGreaterEqual(row["reachable_rate_ci_hi"], row["reachable_rate"])
        self.assertIn("success@4_ci_lo", summary.columns)
        self.assertIn("success@8_ci_hi", summary.columns)
        self.assertGreaterEqual(row["success@4_ci_hi"], row["success@4_ci_lo"])
        # success@k curve still uses the hypergeometric average over prompts.
        expected4 = (
            success_at_k(1, 16, 4) + success_at_k(2, 16, 4)
        ) / 2.0
        self.assertAlmostEqual(row["success@k"][3], expected4)

    def test_wilson_and_prompt_bootstrap(self) -> None:
        lo, hi = wilson_ci(64, 70)
        self.assertLess(lo, 64.0 / 70.0)
        self.assertGreater(hi, 64.0 / 70.0)
        self.assertTrue(0.0 <= lo < hi <= 1.0)
        lo0, hi0 = wilson_ci(0, 10)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.0)
        lo1, hi1 = wilson_ci(10, 10)
        self.assertEqual(hi1, 1.0)
        self.assertLess(lo1, 1.0)

        point, blo, bhi = prompt_bootstrap_ci([0, 0, 1, 1], n_boot=500, seed=7)
        self.assertAlmostEqual(point, 0.5)
        self.assertLessEqual(blo, point)
        self.assertGreaterEqual(bhi, point)


if __name__ == "__main__":
    unittest.main()
