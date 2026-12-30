"""Unit tests for countprobe.audit and countprobe.analyze_interventions."""

from __future__ import annotations

import contextlib
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from countprobe import analyze_interventions as ai  # noqa: E402
from countprobe import audit  # noqa: E402


class ClusterBootstrapTests(unittest.TestCase):
    def test_cluster_bootstrap_keeps_prompts_whole_and_widens_interval(self):
        # Two prompts of ten images each: prompt A is all correct, prompt B is all wrong.
        # A prompt-cluster bootstrap can only draw 0, 0.5 or 1 agreement, so the 95%
        # percentile interval spans [0, 1]; an image-level bootstrap mixes the 20 images
        # and stays near 0.5.
        pred = np.array([1] * 10 + [0] * 10, dtype=float)
        human = np.array([1] * 10 + [2] * 10, dtype=float)
        n = np.array([1] * 20, dtype=float)
        clusters = ["m1|promptA"] * 10 + ["m1|promptB"] * 10
        strata = ["m1|1"] * 20

        clustered = audit.bootstrap_ci(
            pred, human, n, n_boot=1000, seed=7, clusters=clusters, strata=strata
        )
        image_level = audit.bootstrap_ci(pred, human, n, n_boot=1000, seed=7)

        self.assertAlmostEqual(clustered["agree_exact_lo"], 0.0, places=12)
        self.assertAlmostEqual(clustered["agree_exact_hi"], 1.0, places=12)
        # The image-level interval is much narrower and does not reach the endpoints.
        self.assertGreater(image_level["agree_exact_lo"], 0.0)
        self.assertLess(image_level["agree_exact_hi"], 1.0)
        self.assertGreater(
            clustered["agree_exact_hi"] - clustered["agree_exact_lo"],
            2.0 * (image_level["agree_exact_hi"] - image_level["agree_exact_lo"]),
        )

    def test_cluster_bootstrap_matches_manual_prompt_resampling(self):
        # Small ragged prompt dataset: 2 strata, 3 prompts each, 1-3 images per prompt.
        clusters = (
            ["m1|a"] * 2 + ["m1|b"] * 3 + ["m1|c"] * 1
            + ["m2|a"] * 3 + ["m2|b"] * 1 + ["m2|c"] * 2
        )
        strata = ["m1|4"] * 6 + ["m2|4"] * 6
        pred = np.array([4, 4, 3, 4, 5, 4, 4, 4, 6, 4, 3, 4], dtype=float)
        human = np.array([4, 3, 4, 4, 4, 5, 4, 3, 4, 4, 4, 6], dtype=float)
        n = np.full(len(pred), 4.0)
        n_boot = 200
        seed = 11

        groups = audit.cluster_groups(clusters, strata)
        self.assertEqual(len(groups), 2)
        self.assertEqual([len(g) for g in groups], [3, 3])
        for group in groups:
            for positions in group:
                self.assertEqual(len(positions), len(set(positions.tolist())))
                stratum_set = {strata[i] for i in positions}
                self.assertEqual(len(stratum_set), 1)
        covered = sorted(int(i) for group in groups for positions in group for i in positions)
        self.assertEqual(covered, list(range(len(clusters))))

        # Reproduce the bootstrap with the same generator from the cluster groups.
        rng = np.random.default_rng(seed)
        samples = {key: [] for key in audit.METRIC_KEYS}
        for _ in range(n_boot):
            idx = audit.resample_cluster_indices(groups, rng)
            point = audit._metrics(pred[idx], human[idx], n[idx])
            for key in audit.METRIC_KEYS:
                samples[key].append(point[key])
        expected_lo, expected_hi = audit._ci(samples["agree_exact"])
        got = audit.bootstrap_ci(
            pred, human, n, n_boot=n_boot, seed=seed, clusters=clusters, strata=strata
        )
        self.assertAlmostEqual(got["agree_exact_lo"], expected_lo, places=12)
        self.assertAlmostEqual(got["agree_exact_hi"], expected_hi, places=12)

        # Bootstrap is invariant to row order (clusters/strata sorted deterministically).
        perm = np.array([7, 0, 11, 4, 2, 9, 1, 6, 3, 10, 5, 8])
        got_perm = audit.bootstrap_ci(
            pred[perm],
            human[perm],
            n[perm],
            n_boot=n_boot,
            seed=seed,
            clusters=[clusters[i] for i in perm],
            strata=[strata[i] for i in perm],
        )
        for key in ("agree_exact", "bias", "mae", "paired_diff"):
            self.assertAlmostEqual(got[f"{key}_lo"], got_perm[f"{key}_lo"], places=9)
            self.assertAlmostEqual(got[f"{key}_hi"], got_perm[f"{key}_hi"], places=9)

    def test_stratum_row_uses_prompt_cluster_bootstrap(self):
        rows = []
        for model in ("sd15", "sdxl"):
            for n_val in (2, 4):
                for prompt in range(4):
                    for k in range(2):
                        rows.append(
                            {
                                "image": f"{model}_{n_val}_{prompt}_{k}",
                                "prompt_id": f"p_{n_val}_{prompt}",
                                "model": model,
                                "n": n_val,
                                "judge": n_val if (prompt + k) % 2 == 0 else n_val + 1,
                                "human": n_val if prompt % 2 == 0 else n_val - 1,
                            }
                        )
        sub = pd.DataFrame(rows)
        sub = sub[sub["n"] == 4].reset_index(drop=True)
        row = audit.stratum_row(sub, 4, n_boot=200, seed=3)

        clusters = audit._cluster_keys(sub)
        strata = audit._strata_keys(sub)
        direct = audit.bootstrap_ci(
            sub["judge"].to_numpy(float),
            sub["human"].to_numpy(float),
            sub["n"].to_numpy(float),
            n_boot=200,
            seed=3,
            clusters=clusters,
            strata=strata,
        )
        image_only = audit.bootstrap_ci(
            sub["judge"].to_numpy(float),
            sub["human"].to_numpy(float),
            sub["n"].to_numpy(float),
            n_boot=200,
            seed=3,
        )
        for key in ("agree_exact", "judge_exact", "human_exact", "paired_diff", "bias"):
            self.assertAlmostEqual(row[f"{key}_lo"], direct[f"{key}_lo"], places=12)
            self.assertAlmostEqual(row[f"{key}_hi"], direct[f"{key}_hi"], places=12)
        # Cluster resampling must change at least one interval relative to images.
        changed = any(
            abs(row[f"{key}_lo"] - image_only[f"{key}_lo"]) > 1e-12
            or abs(row[f"{key}_hi"] - image_only[f"{key}_hi"]) > 1e-12
            for key in ("agree_exact", "judge_exact", "human_exact", "paired_diff")
        )
        self.assertTrue(changed)

class ResponseCurveTests(unittest.TestCase):
    def _frame(self):
        rows = []
        specs = {
            "m1": {
                "n": [2, 4, 6, 10],
                "det": [2.0, 3.0, 4.0, 6.0],      # slope 0.5
                "lab": [3.0, 4.5, 6.0, 9.0],      # slope 0.75
            },
            "m2": {
                "n": [2, 4, 6, 10],
                "det": [1.0, 2.0, 3.0, 5.0],      # slope 0.5
                "lab": [1.0, 2.4, 3.8, 6.6],      # slope 0.7
            },
        }
        for model, spec in specs.items():
            for n_val, det_mean, lab_mean in zip(spec["n"], spec["det"], spec["lab"]):
                for p in range(2):
                    for k in range(2):
                        # Every prompt has the same within-prompt mean, so resampling
                        # prompts within N leaves the per-N mean unchanged (exact CI).
                        off = -0.5 if k == 0 else 0.5
                        rows.append(
                            {
                                "image": f"{model}_{n_val}_{p}_{k}",
                                "prompt_id": f"{model}_p{p}_{n_val}",
                                "model": model,
                                "n": n_val,
                                "judge": det_mean + off,
                                "human": lab_mean + off,
                            }
                        )
        return pd.DataFrame(rows)

    def test_response_curve_slopes_cis_and_by_n_shape(self):
        df = self._frame()
        rc = audit.response_curve(df, n_boot=200, seed=5)
        self.assertIn("models", rc)
        self.assertEqual(sorted(rc["models"]), ["m1", "m2"])
        self.assertIn("bootstrap", rc)

        m1 = rc["models"]["m1"]
        self.assertEqual(m1["n_values"], [2, 4, 6, 10])
        self.assertAlmostEqual(m1["detector_slope"]["slope"], 0.5, places=10)
        self.assertAlmostEqual(m1["label_slope"]["slope"], 0.75, places=10)
        self.assertAlmostEqual(m1["slope_difference"]["value"], 0.25, places=10)
        self.assertAlmostEqual(m1["slope_difference"]["label_minus_detector"], 0.25, places=10)
        self.assertTrue(m1["slope_difference"]["excludes_zero"])
        # Constant per-prompt means make every replicate equal to the point estimate.
        for key in ("detector_slope", "label_slope", "slope_difference"):
            point_key = "value" if key == "slope_difference" else "slope"
            self.assertAlmostEqual(m1[key]["lo"], m1[key][point_key], places=8)
            self.assertAlmostEqual(m1[key]["hi"], m1[key][point_key], places=8)
        self.assertEqual(
            sorted(m1["slope_difference"]),
            ["excludes_zero", "hi", "label_minus_detector", "lo", "value"],
        )

        self.assertEqual(len(m1["by_n"]), 4)
        self.assertEqual(
            [row["n"] for row in m1["by_n"]], [2, 4, 6, 10]
        )
        self.assertEqual(
            [row["detector_mean"] for row in m1["by_n"]], [2.0, 3.0, 4.0, 6.0]
        )
        self.assertEqual(
            [row["label_mean"] for row in m1["by_n"]], [3.0, 4.5, 6.0, 9.0]
        )
        self.assertEqual(
            [row["mean"] for row in m1["label_mean_by_n"]], [3.0, 4.5, 6.0, 9.0]
        )
        self.assertEqual(
            [row["mean"] for row in m1["detector_mean_by_n"]], [2.0, 3.0, 4.0, 6.0]
        )
        self.assertAlmostEqual(m1["n10_means"]["detector"], 6.0, places=10)
        self.assertAlmostEqual(m1["n10_means"]["label"], 9.0, places=10)
        self.assertAlmostEqual(m1["n10_means"]["difference"], 3.0, places=10)

        m2 = rc["models"]["m2"]
        self.assertAlmostEqual(m2["detector_slope"]["slope"], 0.5, places=10)
        self.assertAlmostEqual(m2["label_slope"]["slope"], 0.7, places=10)
        self.assertAlmostEqual(m2["slope_difference"]["value"], 0.2, places=10)


class DecisionRuleTests(unittest.TestCase):
    def _summary(self):
        rows = []

        def add(model, arm, level, n, exact, seeds=16, images=None, prompts=10, mean=None):
            rows.append(
                {
                    "model": model,
                    "arm": arm,
                    "level": level,
                    "n": n,
                    "images": images if images is not None else int(prompts * seeds),
                    "prompts": prompts,
                    "seeds_per_prompt": seeds,
                    "mean_count": mean if mean is not None else float(n),
                    "exact_rate": exact,
                    "over_rate": 0.0,
                    "under_rate": 0.0,
                    "sd_between_prompts": 0.0,
                    "mean_within_prompt_sd": 0.0,
                    "images_per_success": (1.0 / exact) if exact > 0 else float("nan"),
                    "success@4": exact,
                    "success@8": exact,
                }
            )

        # SD1.5: remedies exist only at N=4 and N=8.
        add("sd15", "main", "numeral", 2, 0.60)
        add("sd15", "main", "numeral", 4, 0.30, images=160)
        add("sd15", "main", "numeral", 8, 0.09375, images=160)
        add("sd15", "main", "numeral", 10, 0.09, images=160)
        for level, exact in (("word", 0.29), ("explicit", 0.28), ("collection", 0.31), ("casual", 0.20)):
            add("sd15", "phrasing", level, 4, exact, seeds=8, images=80)
        add("sd15", "phrasing", "word", 8, 0.125, seeds=8, images=80)
        add("sd15", "phrasing", "explicit", 8, 0.10, seeds=8, images=80)
        add("sd15", "phrasing", "collection", 8, 0.05, seeds=8, images=80)
        add("sd15", "phrasing", "casual", 8, 0.03, seeds=8, images=80)
        add("sd15", "scene", "cluttered", 4, 0.3125, seeds=8, images=80)
        add("sd15", "scene", "realistic", 4, 0.25, seeds=8, images=80)
        add("sd15", "scene", "cluttered", 8, 0.05, seeds=8, images=80)
        add("sd15", "scene", "realistic", 8, 0.12, seeds=8, images=80)
        add("sd15", "layout", "row", 4, 0.28, seeds=8, images=80)
        add("sd15", "layout", "row", 8, 0.01, seeds=8, images=80)
        # SDXL: no prompt-side remedies at all.
        add("sdxl", "main", "numeral", 4, 0.36, seeds=8, images=80)
        add("sdxl", "main", "numeral", 8, 0.14, seeds=8, images=80)
        # A synthetic tested cell whose alternative clears the 2x gate.
        add("demo", "main", "numeral", 4, 0.10)
        add("demo", "phrasing", "word", 4, 0.30, seeds=8, images=80)
        return pd.DataFrame(rows)

    def test_decision_rows_distinguish_tested_and_untested_cells(self):
        summary = self._summary()
        rows = ai.decision_rows(summary)
        by_key = {(r["model"], r["n"]): r for r in rows}

        # Untested: never claim retry beat alternatives.
        for key in (("sd15", 2), ("sd15", 10), ("sdxl", 4), ("sdxl", 8)):
            row = by_key[key]
            self.assertFalse(row["tested"])
            self.assertEqual(row["tested_remedies"], [])
            self.assertIn(
                "not tested for prompt-side remedies; retry is the reference",
                row["recommendation"],
            )
            self.assertNotIn("highest", row["recommendation"].lower())
            self.assertNotIn("below 2x", row["recommendation"])
            self.assertIsNone(row["best_alternative"])
            self.assertTrue(math.isnan(row["best_alternative_exact_rate"]))
            self.assertTrue(math.isnan(row["best_alternative_images_per_success"]))
            self.assertAlmostEqual(row["retry_exact_rate"], row["reference_prob"])
            self.assertAlmostEqual(
                row["retry_images_per_success"], 1.0 / row["reference_prob"]
            )
            self.assertEqual(row["recommended"], "retry")
            # Backward-compatible keys stay present.
            for key_name in (
                "model", "n", "remedies", "reference_prob", "cheapest",
                "cheapest_prob", "recommended", "recommendation",
            ):
                self.assertIn(key_name, row)

        # Tested N=4: alt is slightly cheaper in images/success (3.2 vs 3.3) but < 2x.
        row4 = by_key[("sd15", 4)]
        self.assertTrue(row4["tested"])
        self.assertEqual(set(row4["tested_remedies"]), {"rephrase", "change scene", "layout"})
        self.assertEqual(row4["best_alternative"], "change scene")
        self.assertEqual(row4["best_alternative_level"], "cluttered")
        self.assertAlmostEqual(row4["best_alternative_exact_rate"], 0.3125)
        self.assertAlmostEqual(row4["retry_images_per_success"], 1.0 / 0.30, places=9)
        self.assertAlmostEqual(row4["best_alternative_images_per_success"], 1.0 / 0.3125, places=9)
        self.assertEqual(row4["recommended"], "retry")
        self.assertIn("under the 2x policy heuristic", row4["recommendation"])
        self.assertIn("below 2x", row4["recommendation"])
        self.assertIn("cheaper in images/success (3.2 vs 3.3)", row4["recommendation"])
        self.assertNotIn("highest", row4["recommendation"].lower())
        # Separate cost fields exist alongside the legacy cheapest fields.
        self.assertIn("retry_images_per_success", row4)
        self.assertIn("best_alternative_images_per_success", row4)
        self.assertEqual(row4["cheapest"], "change scene")

        # Tested N=8: alt is 8.0 images/success vs retry 10.7, still below 2x.
        row8 = by_key[("sd15", 8)]
        self.assertTrue(row8["tested"])
        self.assertEqual(row8["best_alternative"], "rephrase")
        self.assertEqual(row8["best_alternative_level"], "word")
        self.assertAlmostEqual(row8["retry_images_per_success"], 1.0 / 0.09375, places=9)
        self.assertAlmostEqual(row8["best_alternative_images_per_success"], 8.0, places=9)
        self.assertIn("8.0 vs 10.7", row8["recommendation"])
        self.assertIn("under the 2x policy heuristic, keep retry", row8["recommendation"])
        self.assertIn("below 2x", row8["recommendation"])
        self.assertEqual(row8["recommended"], "retry")

        # A tested alternative that clears the 2x gate is recommended, with the heuristic named.
        demo = by_key[("demo", 4)]
        self.assertTrue(demo["tested"])
        self.assertEqual(demo["recommended"], "rephrase")
        self.assertEqual(demo["best_alternative"], "rephrase")
        self.assertIn("use rephrase (word) under the 2x policy heuristic", demo["recommendation"])
        self.assertAlmostEqual(demo["retry_images_per_success"], 10.0, places=9)
        self.assertAlmostEqual(demo["best_alternative_images_per_success"], 1.0 / 0.30, places=9)

        # remedy_probs marks untested alternatives explicitly.
        probs = ai.remedy_probs(summary, "sd15", 2)
        self.assertTrue(probs["retry"]["tested"])
        self.assertFalse(probs["rephrase"]["tested"])
        self.assertFalse(probs["change scene"]["tested"])
        self.assertFalse(probs["layout"]["tested"])

    def test_decision_markdown_and_report_wording(self):
        summary = self._summary()
        rows = ai.decision_rows(summary)
        with tempfile.TemporaryDirectory() as tmp:
            path = ai.write_decision_md(rows, Path(tmp), 0.25, Path("results/study"), 100, 0)
            text = path.read_text()
        lowered = text.lower()
        self.assertIn("not tested for prompt-side remedies; retry is the reference", text)
        self.assertIn("tested? = no", text)
        self.assertIn("bounded from above", text)
        self.assertNotIn("bounded from below", lowered)
        self.assertNotIn("pre-registered", lowered)
        self.assertNotIn("highest success probability", lowered)
        self.assertIn("set before the intervention results were analysed", lowered)
        self.assertIn("not written in the original proposal", lowered)
        self.assertIn("2x", text)
        self.assertIn("retry images/success", text)
        self.assertIn("best-alt images/success", text)
        self.assertIn("change scene (cluttered)", text)
        self.assertIn("10.7", text)
        self.assertIn("8.0", text)
        self.assertIn("sd15 (SD1.5) at N = 4, 8", text)
        self.assertIn("sdxl (SDXL): N = 4, 8", text)

        # JSON rule strings name when the heuristics were set and carry tested vs untested cells.
        dummy_df = pd.DataFrame(
            {
                "model": ["sd15", "sdxl"],
                "prompt_id": ["p1", "p2"],
                "n": [4, 4],
                "phrasing": ["numeral", "numeral"],
                "scene": ["plain", "plain"],
                "layout": ["none", "none"],
            }
        )
        report = ai.build_report(
            dummy_df, summary, {"families": {}}, rows, 0.25, Path("results/study"), 100, 0
        )
        self.assertIn("set before the intervention results", report["effectiveness_rule"].lower())
        self.assertIn("set before the intervention results", report["decision_rule"]["rule"].lower())
        self.assertNotIn("pre-registered", report["effectiveness_rule"].lower())
        self.assertNotIn("pre-registered", report["decision_rule"]["rule"].lower())
        self.assertTrue(report["decision_rule"]["set_before_results"])
        self.assertFalse(report["decision_rule"]["in_original_proposal"])
        tested = {(c["model"], c["n"]) for c in report["decision_rule"]["tested_cells"]}
        self.assertEqual(tested, {("sd15", 4), ("sd15", 8), ("demo", 4)})
        untested = {(c["model"], c["n"]) for c in report["decision_rule"]["untested_cells"]}
        self.assertIn(("sd15", 2), untested)
        self.assertIn(("sdxl", 4), untested)
        self.assertTrue(any("exploratory" in n for n in report["notes"]))
        self.assertTrue(any("multiplicity" in n for n in report["notes"]))

    def test_drop_excluded_removes_only_car_realistic(self):
        df = pd.DataFrame({
            "category": ["car", "car", "apple"],
            "scene": ["realistic", "plain", "realistic"],
        })
        with contextlib.redirect_stdout(io.StringIO()):
            kept = ai.drop_excluded(df)
        self.assertEqual(list(zip(kept["category"], kept["scene"])),
                         [("car", "plain"), ("apple", "realistic")])

    def test_source_files_avoid_preregistered_and_use_reference_label_wording(self):
        ai_source = (ROOT / "countprobe" / "analyze_interventions.py").read_text().lower()
        self.assertNotIn("pre-registered", ai_source)
        self.assertNotIn("preregistered", ai_source)
        audit_source = (ROOT / "countprobe" / "audit.py").read_text().lower()
        self.assertNotIn("human labels", audit_source)
        self.assertNotIn("hand-labelled", audit_source)
        self.assertNotIn("hand counts", audit_source)
        self.assertNotIn("hand-labelled", audit_source)
        self.assertIn("human reference labels", audit_source)
        # The user-facing audit figure labels are the human reference labels.
        self.assertIn("human reference labels", (ROOT / "countprobe" / "audit.py").read_text())


if __name__ == "__main__":
    unittest.main()
