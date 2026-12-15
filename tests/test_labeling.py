"""Tests for the blind labeling tool and label assembly (no GPU, no network).

Run with the project venv:
  python -m unittest discover -s tests -v
  python tests/test_labeling.py
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from countprobe import label_tool  # noqa: E402

LABELS_DIR = ROOT / "results" / "labels"


def write_sample_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=label_tool.SAMPLE_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in label_tool.SAMPLE_COLUMNS})


def make_png(path: Path, color: tuple[int, int, int]) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color).save(path)


def run_main(argv: list[str]) -> tuple[int, str]:
    """Run label_tool.main(argv), capturing stderr and argparse exits."""
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            label_tool.main(argv)
    except SystemExit as exc:
        return int(exc.code or 0), err.getvalue()
    return 0, err.getvalue()


class LabelToolBlindSheetTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.images = self.root / "images"
        self.first_name = "dog_n2_numeral_plain_s987654321.png"
        self.second_name = "cat_n10_explicit_cluttered_lrow_s123456789.png"
        self.first = self.images / self.first_name
        self.second = self.images / self.second_name
        make_png(self.first, (255, 0, 0))
        make_png(self.second, (0, 0, 255))
        self.rows = [
            {
                "image_id": "0",
                "image": str(self.first),
                "prompt_id": "dog_n2_numeral_plain",
                "model": "sd15",
                "n": "2",
                "category": "dog",
                "seed": "987654321",
                "phrasing": "numeral",
                "scene": "plain",
                "layout": "none",
            },
            {
                "image_id": "1",
                "image": str(self.second),
                "prompt_id": "cat_n10_explicit_cluttered_lrow",
                "model": "sdxl",
                "n": "10",
                "category": "cat",
                "seed": "123456789",
                "phrasing": "explicit",
                "scene": "cluttered",
                "layout": "row",
            },
        ]
        self.sample = self.root / "sample_secret_sd15.csv"
        write_sample_csv(self.sample, self.rows)

    def test_blind_sheet_hides_metadata_and_uses_opaque_aliases(self) -> None:
        sample_before = self.sample.read_bytes()
        out = self.root / "labels" / "sheet.html"
        code, err = run_main(
            ["--blind", "--sample", str(self.sample), "--out", str(out), "--per-page", "1"]
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(self.sample.read_bytes(), sample_before)

        html = out.read_text(encoding="utf-8")

        # Visible metadata and the requested count are absent from the whole
        # document (markup, attributes, CSS and JS), not just from the text nodes.
        forbidden = [
            "N = 2",
            "dog_n2_numeral_plain",
            "cat_n10_explicit_cluttered_lrow",
            "sd15",
            "sdxl",
            "numeral",
            "explicit",
            "plain",
            "cluttered",
            "987654321",
            "123456789",
            self.first_name,
            self.second_name,
            str(self.images),
            "sample_secret",
            "data-n=",
            "data-model=",
            "data-seed=",
            "data-phrasing=",
            "data-scene=",
            "data-prompt-id=",
            "data-image=",
            "data-category=",
        ]
        for needle in forbidden:
            self.assertNotIn(needle, html, f"blind sheet leaked {needle!r}")
        self.assertNotRegex(html, r"N\s*=\s*\d")
        for word in ("seed", "model", "prompt", "phrasing", "scene", "layout"):
            self.assertNotIn(word, html.lower(), f"blind sheet mentions {word!r}")

        # What the annotator does see: opaque id, category, opaque alias src.
        self.assertIn('data-image-id="0"', html)
        self.assertIn('data-image-id="1"', html)
        self.assertIn("<b>dog</b>", html)
        self.assertIn("<b>cat</b>", html)
        self.assertIn("ID <b>0</b>", html)
        self.assertIn("blind_images/img_0.png", html)
        self.assertIn("blind_images/img_1.png", html)
        self.assertIn("blind", html.lower())
        self.assertIn('var COLS = ["image_id", "annotator", "human_count"];', html)

        # Aliases are opaque copies keyed by image_id, not links to original paths.
        blind_dir = out.parent / "blind_images"
        aliases = sorted(p.name for p in blind_dir.iterdir())
        self.assertEqual(aliases, ["img_0.png", "img_1.png"])
        self.assertFalse((blind_dir / "img_0.png").is_symlink())
        self.assertEqual((blind_dir / "img_0.png").read_bytes(), self.first.read_bytes())
        self.assertEqual((blind_dir / "img_1.png").read_bytes(), self.second.read_bytes())

    def test_sample_mode_requires_image_id_mapping(self) -> None:
        legacy = self.root / "legacy_sample.csv"
        legacy.write_text(
            "image,prompt_id,model,n,category,seed,phrasing,scene,layout\n"
            f"{self.first},dog_n2_numeral_plain,sd15,2,dog,987654321,numeral,plain,none\n",
            encoding="utf-8",
        )
        code, err = run_main(
            ["--sample", str(legacy), "--out", str(self.root / "labels" / "sheet.html")]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("image_id", err)

    def test_duplicate_image_ids_are_rejected(self) -> None:
        dup = self.root / "dup_sample.csv"
        rows = [dict(self.rows[0]), dict(self.rows[1])]
        rows[1]["image_id"] = "0"
        write_sample_csv(dup, rows)
        code, err = run_main(
            ["--sample", str(dup), "--out", str(self.root / "labels" / "sheet.html")]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("duplicate image_id", err)

    def test_out_cannot_overwrite_the_sample_mapping(self) -> None:
        before = self.sample.read_bytes()
        code, err = run_main(
            ["--sample", str(self.sample), "--out", str(self.sample)]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("must not be the --sample mapping", err)
        self.assertEqual(self.sample.read_bytes(), before)


class LabelToolFromRunTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.run_dir = self.root / "run"
        img_dir = self.run_dir / "images" / "sd15"
        self.specs = [
            # prompt_id, n, category, seed, phrasing, scene, layout, judge
            ("dog_n2_numeral_plain", 2, "dog", 987654321, "numeral", "plain", "none", 2),
            ("cat_n4_numeral_plain", 4, "cat", 123456789, "numeral", "plain", "none", 3),
            ("apple_n4_numeral_plain", 4, "apple", 246813579, "numeral", "plain", "none", 4),
            ("dog_n2_word_plain", 2, "dog", 135792468, "word", "plain", "none", 2),
        ]
        manifest_lines, judge_lines = [], []
        for prompt_id, n, category, seed, phrasing, scene, layout, judge in self.specs:
            image = img_dir / f"{prompt_id}_s{seed}.png"
            make_png(image, (10, 20, 30))
            base = {
                "prompt_id": prompt_id,
                "prompt": f"A photo of {n} {category}s.",
                "n": n,
                "category": category,
                "phrasing": phrasing,
                "scene": scene,
                "layout": layout,
                "designs": ["main" if phrasing == "numeral" else "phrasing"],
                "model": "sd15",
                "seed": seed,
                "size": 512,
                "steps": 24,
                "guidance": 7.0,
                "prompt_seeds": 2,
                "image": str(image),
                "seconds": 0.1,
            }
            manifest_lines.append(json.dumps(base))
            judge_lines.append(
                json.dumps(
                    {
                        "prompt_id": prompt_id,
                        "image": str(image),
                        "model": "sd15",
                        "category": category,
                        "n": n,
                        "seed": seed,
                        "phrasing": phrasing,
                        "scene": scene,
                        "layout": layout,
                        "pred": {"0.15": judge, "0.25": judge, "0.5": judge},
                    }
                )
            )
        (self.run_dir / "manifest_sd15.jsonl").write_text(
            "\n".join(manifest_lines) + "\n", encoding="utf-8"
        )
        (self.run_dir / "yolo_counts.jsonl").write_text(
            "\n".join(judge_lines) + "\n", encoding="utf-8"
        )

    def test_from_run_requires_explicit_sample_out(self) -> None:
        out = self.root / "labels" / "sheet.html"
        code, err = run_main(
            ["--from-run", str(self.run_dir), "--out", str(out), "--total", "2"]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("--sample-out", err)
        self.assertFalse(out.exists())

    def test_from_run_protects_existing_sample_and_samples_main_arm_only(self) -> None:
        out = self.root / "labels" / "sheet.html"
        sample_out = self.root / "labels" / "sample_new.csv"

        # An existing file is never overwritten implicitly.
        existing = self.root / "protected.csv"
        existing.write_text("do not touch\n", encoding="utf-8")
        code, err = run_main(
            ["--from-run", str(self.run_dir), "--sample-out", str(existing),
             "--out", str(out), "--total", "2"]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("already exists", err)
        self.assertEqual(existing.read_text(encoding="utf-8"), "do not touch\n")
        self.assertFalse(out.exists())

        # With an explicit new path the sample and sheet are written.
        code, err = run_main(
            ["--from-run", str(self.run_dir), "--sample-out", str(sample_out),
             "--out", str(out), "--total", "2", "--conf", "0.25", "--seed", "0"]
        )
        self.assertEqual(code, 0, err)
        sample_bytes = sample_out.read_bytes()
        with sample_out.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            self.assertEqual(reader.fieldnames, label_tool.SAMPLE_COLUMNS)
            rows = list(reader)
        self.assertEqual(len(rows), 2)
        self.assertEqual(sorted(r["image_id"] for r in rows), ["0", "1"])
        self.assertTrue(all(r["phrasing"] == "numeral" for r in rows))
        self.assertTrue(all(r["scene"] == "plain" for r in rows))
        self.assertTrue(all(r["layout"] == "none" for r in rows))
        self.assertNotIn("dog_n2_word_plain", {r["prompt_id"] for r in rows})

        html = out.read_text(encoding="utf-8")
        self.assertNotRegex(html, r"N\s*=\s*\d")
        # Seeds, prompt ids, metadata and the sample filename stay out of the sheet;
        # they live only in the mapping CSV and opaque aliases.
        for needle in ("numeral", "sd15", "987654321", "123456789", "246813579",
                       "dog_n2_numeral_plain", "cat_n4_numeral_plain",
                       "sample_new.csv"):
            self.assertNotIn(needle, html)
        self.assertIn("ID <b>0</b>", html)
        self.assertEqual(
            sorted(p.name for p in (out.parent / "blind_images").iterdir()),
            ["img_0.png", "img_1.png"],
        )

        # Re-running over the same sample mapping still refuses without --force.
        code, err = run_main(
            ["--from-run", str(self.run_dir), "--sample-out", str(sample_out),
             "--out", str(out), "--total", "2"]
        )
        self.assertNotEqual(code, 0)
        self.assertIn("already exists", err)
        self.assertEqual(sample_out.read_bytes(), sample_bytes)

        code, err = run_main(
            ["--from-run", str(self.run_dir), "--sample-out", str(sample_out),
             "--out", str(out), "--total", "2", "--force"]
        )
        self.assertEqual(code, 0, err)
        self.assertEqual(sample_out.read_bytes(), sample_bytes)


class AssembleLabelsTest(unittest.TestCase):
    def test_two_model_pairs_reproduce_committed_labels_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "labels.csv"
            cmd = [
                sys.executable, "-m", "scripts.assemble_labels",
                "--raw", str(LABELS_DIR / "raw_A.csv"),
                "--sample", str(LABELS_DIR / "sample_sd15.csv"),
                "--raw", str(LABELS_DIR / "raw_B.csv"),
                "--sample", str(LABELS_DIR / "sample_sdxl.csv"),
                "--annotator", "A",
                "--out", str(out),
            ]
            res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertEqual(
                out.read_bytes(),
                (LABELS_DIR / "labels.csv").read_bytes(),
                "assembled labels differ from the committed results/labels/labels.csv",
            )

            # --append keeps other annotators and is idempotent for annotator A.
            cmd_append = cmd[:-1] + [str(out), "--append"]
            res = subprocess.run(cmd_append, cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            self.assertEqual(out.read_bytes(), (LABELS_DIR / "labels.csv").read_bytes())

    def test_mismatched_pair_count_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "labels.csv"
            cmd = [
                sys.executable, "-m", "scripts.assemble_labels",
                "--raw", str(LABELS_DIR / "raw_A.csv"),
                "--raw", str(LABELS_DIR / "raw_B.csv"),
                "--sample", str(LABELS_DIR / "sample_sd15.csv"),
                "--out", str(out),
            ]
            res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("paired 1:1", res.stderr)
            self.assertFalse(out.exists())

    def test_duplicate_image_id_and_unknown_id_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sample = root / "sample.csv"
            sample.write_text(
                "image_id,image,prompt_id,model,n,category,seed,phrasing,scene,layout\n"
                "0,a.png,dog_n2_numeral_plain,sd15,2,dog,1,numeral,plain,none\n"
                "1,b.png,cat_n2_numeral_plain,sd15,2,cat,2,numeral,plain,none\n",
                encoding="utf-8",
            )
            dup_raw = root / "dup_raw.csv"
            dup_raw.write_text("image_id,human_count\n0,2\n0,3\n", encoding="utf-8")
            out = root / "labels.csv"
            res = subprocess.run(
                [sys.executable, "-m", "scripts.assemble_labels",
                 "--raw", str(dup_raw), "--sample", str(sample), "--out", str(out)],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("duplicate image_id", res.stderr)
            self.assertFalse(out.exists())

            unknown_raw = root / "unknown_raw.csv"
            unknown_raw.write_text("image_id,human_count\n0,2\n9,3\n", encoding="utf-8")
            res = subprocess.run(
                [sys.executable, "-m", "scripts.assemble_labels",
                 "--raw", str(unknown_raw), "--sample", str(sample), "--out", str(out)],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("not in", res.stderr)
            self.assertFalse(out.exists())

    def test_downloaded_csv_with_annotator_column_joins(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sample = root / "sample.csv"
            sample.write_text(
                "image_id,image,prompt_id,model,n,category,seed,phrasing,scene,layout\n"
                "0,a.png,dog_n2_numeral_plain,sd15,2,dog,1,numeral,plain,none\n"
                "1,b.png,cat_n4_numeral_plain,sd15,4,cat,2,numeral,plain,none\n",
                encoding="utf-8",
            )
            raw = root / "labels_B.csv"
            raw.write_text(
                "image_id,annotator,human_count\n0,B,5\n1,,7\n", encoding="utf-8"
            )
            out = root / "labels.csv"
            res = subprocess.run(
                [sys.executable, "-m", "scripts.assemble_labels",
                 "--raw", str(raw), "--sample", str(sample),
                 "--annotator", "A", "--out", str(out)],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            with out.open(newline="", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(
                list(rows[0].keys()),
                ["image", "prompt_id", "model", "n", "category", "seed",
                 "phrasing", "scene", "layout", "annotator", "human_count"],
            )
            by_image = {r["image"]: r for r in rows}
            self.assertEqual(by_image["a.png"]["annotator"], "B")
            self.assertEqual(by_image["a.png"]["human_count"], "5")
            self.assertEqual(by_image["b.png"]["annotator"], "A")
            self.assertEqual(by_image["b.png"]["human_count"], "7")


if __name__ == "__main__":
    unittest.main()
