#!/usr/bin/env python3
"""Scores each photo whole and in overlapping tiles with the app's photo models (round 8).

For every image and condition it writes one JSON line holding numbers only (no pixels):

    {"dataset", "file", "label" (1 = AI, 0 = real), "generator", "condition",
     "whole_gap", "whole_cf", "whole_p", "tiles": [[gap, cf], ...], "ms_whole", "ms_tiles"}

- whole_*: exactly the app's photo check (tools/evaluate.py evaluate_all, "app ensemble"):
  the bundled model's two views averaged, Community Forensics on its own view, combined and
  calibrated with APP_ENSEMBLE (or --ensemble-params);
- tiles: tools/tiles.py tile_boxes on the same app-normalized image. A tile is square, so
  the bundled model's two views are the same picture and one inference covers both.

The first line of each file is {"params": ...}, the constants used, so tools/tile_report.py
rebuilds every tile score with the same numbers.

    python tools/tile_eval.py --model app/src/main/assets/models/ai-image-detector.onnx \\
        --commfor-onnx app/src/main/assets/models/commfor-224.onnx \\
        --dataset eval-data/magicbrush --dataset-name magicbrush \\
        --conditions original,social --out results/tiles-magicbrush.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate as ev  # noqa: E402
from tiles import tile_boxes  # noqa: E402


def score_image(session, commfor: "ev.CommforOnnx", degraded, params: dict, grid: int, frac: float) -> dict:
    """The whole-photo score (as evaluate_all computes it) and every tile's two logits."""
    t0 = time.perf_counter()
    gap = (ev.run_inference(session, ev.to_tensor(ev.to_model_input(degraded, "squash")))
           + ev.run_inference(session, ev.to_tensor(ev.to_model_input(degraded, "center_crop")))) / 2.0
    cf = commfor.gap(degraded)
    slope, intercept = params["photo"]
    p = ev.calibrated_probability(ev.ensemble_score(gap, cf, params), slope, intercept)
    t1 = time.perf_counter()
    tiles = []
    for box in tile_boxes(degraded.width, degraded.height, grid, frac):
        tile = degraded.crop(box)
        tile_gap = ev.run_inference(session, ev.to_tensor(ev.to_model_input(tile, "squash")))
        tiles.append([round(tile_gap, 6), round(commfor.gap(tile), 6)])
    t2 = time.perf_counter()
    return {"whole_gap": round(gap, 6), "whole_cf": round(cf, 6), "whole_p": p, "tiles": tiles,
            "ms_whole": round(1000 * (t1 - t0), 1), "ms_tiles": round(1000 * (t2 - t1), 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--commfor-onnx", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True, help="folder with ai/ and real/")
    parser.add_argument("--dataset-name", default=None)
    parser.add_argument("--conditions", default="original,social")
    parser.add_argument("--ensemble-params", type=Path, default=None,
                        help="ensemble-params.json of a candidate set (default: the app's APP_ENSEMBLE)")
    parser.add_argument("--grid", type=int, default=3)
    parser.add_argument("--frac", type=float, default=0.5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    params = ev.load_ensemble_params(args.ensemble_params) if args.ensemble_params else dict(ev.APP_ENSEMBLE)
    name = args.dataset_name or args.dataset.name
    conditions = [c for c in args.conditions.split(",") if c]
    session = ev.ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    commfor = ev.CommforOnnx(args.commfor_onnx)

    ai_dir = args.dataset / "ai"
    labeled = [(p, 1, ev.generator_of(p, ai_dir)) for p in ev.collect_images(ai_dir)]
    labeled += [(p, 0, "real") for p in ev.collect_images(args.dataset / "real")]
    if not labeled:
        sys.exit(f"No images under {args.dataset}/ai or /real")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ms_whole, ms_tiles, written, skipped = [], [], 0, 0
    with args.out.open("w") as out:
        out.write(json.dumps({"params": {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()},
                              "grid": args.grid, "frac": args.frac, "dataset": name}) + "\n")
        for index, (path, label, generator) in enumerate(labeled, start=1):
            try:
                image = ev.open_image(path)
            except Exception as e:  # noqa: BLE001 - one unreadable file must not abort the run
                print(f"Skipping unreadable image {path}: {e}", file=sys.stderr)
                skipped += 1
                continue
            for condition in conditions:
                degraded = ev.app_normalize(ev.degrade(image, condition, ev.condition_seed(path, condition)))
                row = score_image(session, commfor, degraded, params, args.grid, args.frac)
                ms_whole.append(row["ms_whole"])
                ms_tiles.append(row["ms_tiles"])
                out.write(json.dumps({"dataset": name, "file": path.name, "label": label, "generator": generator,
                                      "condition": condition, **row}) + "\n")
                written += 1
            if index % 50 == 0:
                print(f"  {index}/{len(labeled)} images", file=sys.stderr)

    def median(values):
        values = sorted(values)
        return values[len(values) // 2] if values else float("nan")

    print(f"{name}: {written} rows ({len(labeled) - skipped} images x {len(conditions)} conditions), "
          f"{skipped} skipped; {args.grid}x{args.grid} tiles at {args.frac:.2f} of the short edge; "
          f"median time per image: whole {median(ms_whole):.0f} ms, tiles {median(ms_tiles):.0f} ms "
          f"(CI runner CPU, relative only)")


if __name__ == "__main__":
    main()
