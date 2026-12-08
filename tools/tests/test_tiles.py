"""tools/tiles.py and tools/tile_report.py: tile geometry, the answer rules, the report counts."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tile_report  # noqa: E402
import tiles  # noqa: E402
from tiles import BAND_HIGH, BAND_LOW, BAND_UNCERTAIN, band, rule_high, rule_lift, tile_boxes  # noqa: E402

PARAMS = {"mean_d": 0.42378, "std_d": 3.73688, "mean_c": -1.48263, "std_c": 6.01668,
          "photo": [3.69439, 0.32211], "weight_cf": 0.6}


class TileBoxesTest(unittest.TestCase):
    def check(self, width, height, grid=3, frac=0.5):
        boxes = tile_boxes(width, height, grid, frac)
        self.assertGreaterEqual(len(boxes), grid * grid)
        side = boxes[0][2] - boxes[0][0]
        self.assertEqual(side, max(1, round(frac * min(width, height))))
        covered = [[False] * width for _ in range(height)]
        for left, top, right, bottom in boxes:
            self.assertEqual(right - left, side)
            self.assertEqual(bottom - top, side)
            self.assertGreaterEqual(left, 0)
            self.assertGreaterEqual(top, 0)
            self.assertLessEqual(right, width)
            self.assertLessEqual(bottom, height)
            for y in range(top, bottom):
                for x in range(left, right):
                    covered[y][x] = True
        self.assertTrue(all(all(row) for row in covered), f"{width}x{height}: a pixel is in no tile")
        return boxes

    def test_landscape_portrait_square_and_tiny_images_are_covered_by_square_tiles(self):
        for width, height in ((64, 48), (48, 64), (50, 50), (3, 2), (1, 1), (97, 31)):
            with self.subTest(size=(width, height)):
                self.check(width, height)

    def test_tiles_start_at_the_edge_and_end_at_the_far_edge(self):
        boxes = self.check(400, 300)
        self.assertEqual(boxes[0][:2], (0, 0))
        self.assertEqual(boxes[-1][2:], (400, 300))
        self.assertEqual(boxes[4], (125, 75, 275, 225))  # the centre tile

    def test_common_photo_shapes_get_3x3_or_3x4(self):
        self.assertEqual(len(tile_boxes(2048, 1536)), 9)    # 4:3
        self.assertEqual(len(tile_boxes(1536, 2048)), 9)
        self.assertEqual(len(tile_boxes(2048, 1152)), 12)   # 16:9
        self.assertEqual(len(tile_boxes(1080, 1080)), 9)

    def test_one_whole_tile_for_a_square_image(self):
        self.assertEqual(tile_boxes(60, 60, grid=1, frac=1.0), [(0, 0, 60, 60)])

    def test_other_grids(self):
        self.check(120, 80, grid=2, frac=2 / 3)
        self.check(120, 80, grid=4, frac=0.4)

    def test_rejects_empty_images_and_bad_settings(self):
        with self.assertRaises(ValueError):
            tile_boxes(0, 10)
        with self.assertRaises(ValueError):
            tile_boxes(10, 10, grid=0)
        with self.assertRaises(ValueError):
            tile_boxes(10, 10, frac=1.5)


class RulesTest(unittest.TestCase):
    def test_bands_match_the_app_cut_offs(self):
        self.assertEqual(band(0.149), BAND_LOW)
        self.assertEqual(band(0.15), BAND_UNCERTAIN)
        self.assertEqual(band(0.899), BAND_UNCERTAIN)
        self.assertEqual(band(0.90), BAND_HIGH)
        self.assertEqual(band(float("nan")), BAND_UNCERTAIN)

    def test_lift_only_turns_likely_not_into_uncertain(self):
        self.assertEqual(rule_lift(0.05, [0.1, 0.6], 0.5), BAND_UNCERTAIN)
        self.assertEqual(rule_lift(0.05, [0.1, 0.4], 0.5), BAND_LOW)
        self.assertEqual(rule_lift(0.05, [], 0.5), BAND_LOW)
        # A tile can be certain, but rule L never makes a "Likely AI" answer...
        self.assertEqual(rule_lift(0.05, [0.999], 0.5), BAND_UNCERTAIN)
        # ...and never touches a whole-photo Uncertain or HIGH.
        for whole in (0.5, 0.95):
            for tile_ps in ([0.0], [0.99], []):
                self.assertEqual(rule_lift(whole, tile_ps, 0.3), band(whole))

    def test_high_needs_enough_confident_tiles_and_starts_from_uncertain(self):
        self.assertEqual(rule_high(0.5, [0.99, 0.98, 0.1], 0.95), BAND_HIGH)
        self.assertEqual(rule_high(0.5, [0.99, 0.5, 0.1], 0.95), BAND_UNCERTAIN)
        self.assertEqual(rule_high(0.5, [0.99, 0.5], 0.95, count=1), BAND_HIGH)
        self.assertEqual(rule_high(0.05, [0.99, 0.99], 0.95), BAND_LOW)
        self.assertEqual(rule_high(0.95, [0.0, 0.0], 0.95), BAND_HIGH)

    def test_ensemble_tile_probability_is_the_app_photo_score(self):
        # Both models at their photo means: s = 0, so P = sigmoid(intercept).
        p = tiles.tile_probability(PARAMS["mean_d"], PARAMS["mean_c"], PARAMS, "ensemble")
        self.assertAlmostEqual(p, tiles.sigmoid(PARAMS["photo"][1]), places=12)
        # One sigma on Community Forensics alone moves s by WEIGHT_CF in the ensemble, by 1 alone.
        gap, cf = PARAMS["mean_d"], PARAMS["mean_c"] + PARAMS["std_c"]
        slope, intercept = PARAMS["photo"]
        self.assertAlmostEqual(tiles.tile_probability(gap, cf, PARAMS, "ensemble"),
                               tiles.sigmoid(slope * 0.6 + intercept), places=12)
        self.assertAlmostEqual(tiles.tile_probability(gap, cf, PARAMS, "commfor"),
                               tiles.sigmoid(slope + intercept), places=12)
        self.assertAlmostEqual(tiles.tile_probability(gap, cf, PARAMS, "bundled"),
                               tiles.sigmoid(intercept), places=12)
        with self.assertRaises(ValueError):
            tiles.tile_probability(0.0, 0.0, PARAMS, "other")

    def test_matches_evaluate_ensemble_when_onnxruntime_is_installed(self):
        try:
            import evaluate
        except ImportError:
            self.skipTest("onnxruntime not installed")
        for gap, cf in ((0.0, 0.0), (5.0, -3.0), (-2.5, 9.0)):
            s = evaluate.ensemble_score(gap, cf, evaluate.APP_ENSEMBLE)
            slope, intercept = evaluate.APP_ENSEMBLE["photo"]
            self.assertAlmostEqual(tiles.tile_probability(gap, cf, evaluate.APP_ENSEMBLE, "ensemble"),
                                   evaluate.calibrated_probability(s, slope, intercept), places=9)


def logit_for(p: float) -> float:
    """A Community Forensics logit that, with the bundled model at its mean, gives ensemble P = p."""
    import math
    slope, intercept = PARAMS["photo"]
    s = (math.log(p / (1 - p)) - intercept) / slope
    return PARAMS["mean_c"] + PARAMS["std_c"] * s / PARAMS["weight_cf"]


class ReportTest(unittest.TestCase):
    def write(self, folder: Path, dataset: str, rows: list[tuple[int, float, list[float]]], condition="original"):
        with (folder / f"tiles-{dataset}-{condition}.jsonl").open("w") as f:
            f.write(json.dumps({"params": PARAMS, "grid": 3, "frac": 0.5, "dataset": dataset}) + "\n")
            for i, (label, whole, tile_ps) in enumerate(rows):
                f.write(json.dumps({"dataset": dataset, "file": f"{i}.png", "label": label, "generator": "x",
                                    "condition": condition, "whole_gap": 0.0, "whole_cf": 0.0, "whole_p": whole,
                                    "tiles": [[PARAMS["mean_d"], logit_for(p)] for p in tile_ps],
                                    "ms_whole": 10.0, "ms_tiles": 40.0}) + "\n")

    def test_counts_and_pre_set_rule(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            # 100 AI edits all shown LOW today; 80 have a tile at 0.7, 20 only at 0.2.
            edits = [(1, 0.05, [0.7, 0.1])] * 80 + [(1, 0.05, [0.2, 0.1])] * 20
            # 100 real phone photos: 60 LOW, 40 Uncertain; 3 of the LOW ones have a tile at 0.65.
            phones = [(0, 0.05, [0.65])] * 3 + [(0, 0.05, [0.1])] * 57 + [(0, 0.5, [0.1])] * 40
            self.write(folder, "magicbrush", edits)
            self.write(folder, "phone-photos", phones)
            rows, _ = tile_report.load(folder)
            groups = tile_report.group_rows(rows)

            ai, _ = tile_report.split(groups[("magicbrush", "original")])
            self.assertEqual(tile_report.share(tile_report.answers(ai), {BAND_LOW}), (100, 100))
            self.assertEqual(tile_report.share(tile_report.answers(ai, "lift", "ensemble", 0.6), {BAND_LOW}), (20, 100))
            self.assertEqual(tile_report.share(tile_report.answers(ai, "lift", "ensemble", 0.8), {BAND_LOW}), (100, 100))
            _, real = tile_report.split(groups[("phone-photos", "original")])
            answered = {BAND_LOW, BAND_HIGH}
            self.assertEqual(tile_report.share(tile_report.answers(real), answered), (60, 100))
            self.assertEqual(tile_report.share(tile_report.answers(real, "lift", "ensemble", 0.6), answered), (57, 100))
            self.assertEqual(tile_report.share(tile_report.answers(real, "lift", "ensemble", 0.3), answered), (57, 100))

            _, verdicts = tile_report.preset_rule(groups)
            by_t = {v["t"]: v["pass"] for v in verdicts if v["variant"] == "ensemble"}
            # t <= 0.6 lifts 80 of 100 edits (well beyond the interval) and costs phones 3 points.
            self.assertTrue(by_t[0.6])
            self.assertTrue(by_t[0.3])
            # t >= 0.8 lifts nothing.
            self.assertFalse(by_t[0.8])

    def test_phone_cost_above_five_points_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.write(folder, "magicbrush", [(1, 0.05, [0.7])] * 100)
            self.write(folder, "phone-photos", [(0, 0.05, [0.7])] * 10 + [(0, 0.05, [0.1])] * 90)
            groups = tile_report.group_rows(tile_report.load(folder)[0])
            _, verdicts = tile_report.preset_rule(groups)
            self.assertFalse(next(v for v in verdicts if v["variant"] == "ensemble" and v["t"] == 0.6)["pass"])

    def test_faces_join_groups_csv_paths_by_file_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.write(folder, "fairface", [(0, 0.05, [0.7]), (0, 0.05, [0.1])])
            (folder / "groups-fairface.csv").write_text(
                "file,ethnicity,gender,age\nreal/0.png,A,Female,3-9\nreal/1.png,B,Male,20-29\n")
            groups = tile_report.group_rows(tile_report.load(folder)[0])
            text = tile_report.faces_table(groups, folder / "groups-fairface.csv")
            self.assertIn("| age: 3-9 | 1 | 0.0% | 100.0%", text)
            self.assertIn("| age: 20-29 | 1 | 0.0% | 0.0%", text)

    def test_full_report_prints(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.write(folder, "magicbrush", [(1, 0.05, [0.7]), (0, 0.05, [0.1])] * 10)
            self.write(folder, "phone-photos", [(0, 0.05, [0.1])] * 10, condition="social")
            out = io.StringIO()
            argv = sys.argv
            try:
                sys.argv = ["tile_report.py", str(folder), "--json", str(folder / "v.json")]
                with contextlib.redirect_stdout(out):
                    tile_report.main()
            finally:
                sys.argv = argv
            text = out.getvalue()
            for heading in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7."):
                self.assertIn(heading, text)
            self.assertTrue(json.loads((folder / "v.json").read_text()))


if __name__ == "__main__":
    unittest.main()
