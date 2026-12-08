#!/usr/bin/env python3
"""Report for the tile measurement (accuracy round 8, partial AI edits).

Reads the tiles-*.jsonl files tools/tile_eval.py wrote (numbers only) and, for every dataset
and condition, compares the app's answer today (the whole photo) with the tile rules in
tools/tiles.py:

1. the whole photo alone, which must reproduce the app's published v0.6.0 rows;
2. rule L ("Likely not" -> "Uncertain" when a tile reaches t), per tile-score variant;
3. the pre-set rule, fixed before measuring:
   - MagicBrush AI-edited photos shown "Likely not" must fall beyond the interval (the new
     upper bound below today's lower bound), unedited and after a social re-save;
   - real phone photos (phone-photos) may lose at most 5 points of definite answers;
   - Unsplash phone photos and FairFace faces are reported next to it;
4. rule H ("Uncertain" -> "Likely AI" when 2 tiles reach h), reported only;
5. AUC of the highest tile score, and real faces shown "Uncertain" by group;
6. time per photo on the runner (relative only).

    python tools/tile_report.py results [--groups results/groups-fairface.csv]
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import fast_auc, wilson  # noqa: E402
from tiles import (BAND_HIGH, BAND_LOW, BAND_UNCERTAIN, VARIANTS, band, rule_high, rule_lift,  # noqa: E402
                   tile_probability)

LIFT_THRESHOLDS = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
HIGH_THRESHOLDS = (0.95, 0.99)
EDITED_SET = "magicbrush"
PHONE_SET = "phone-photos"
MAX_ANSWERED_DROP = 0.05
CONDITIONS_ORDER = ("original", "jpeg75", "social")


def load(results: Path) -> tuple[list[dict], dict]:
    """Every row of every tiles-*.jsonl, each with its tile P(AI) per variant precomputed."""
    rows, params = [], None
    for path in sorted(results.glob("tiles-*.jsonl")):
        with path.open() as f:
            header = json.loads(f.readline())
            p = header["params"]
            p["photo"] = tuple(p["photo"])
            params = params or p
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                row["tile_p"] = {v: [tile_probability(g, c, p, v) for g, c in row["tiles"]] for v in VARIANTS}
                rows.append(row)
    if not rows:
        sys.exit(f"No tiles-*.jsonl rows under {results}")
    return rows, params


def order_key(key: tuple[str, str]) -> tuple:
    dataset, condition = key
    rank = CONDITIONS_ORDER.index(condition) if condition in CONDITIONS_ORDER else len(CONDITIONS_ORDER)
    return dataset, rank, condition


def group_rows(rows: list[dict]) -> dict[tuple[str, str], list[dict]]:
    groups = defaultdict(list)
    for row in rows:
        groups[(row["dataset"], row["condition"])].append(row)
    return dict(sorted(groups.items(), key=lambda kv: order_key(kv[0])))


def answers(rows: list[dict], rule: str = "whole", variant: str = "ensemble", threshold: float = 0.0) -> list[str]:
    if rule == "whole":
        return [band(r["whole_p"]) for r in rows]
    if rule == "lift":
        return [rule_lift(r["whole_p"], r["tile_p"][variant], threshold) for r in rows]
    if rule == "high":
        return [rule_high(r["whole_p"], r["tile_p"][variant], threshold) for r in rows]
    raise ValueError(rule)


def share(values: list[str], wanted: set[str]) -> tuple[int, int]:
    return sum(v in wanted for v in values), len(values)


def pct(k: int, n: int, ci: bool = True) -> str:
    if n == 0:
        return "–"
    if not ci:
        return f"{100 * k / n:.1f}%"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f}% [{100 * lo:.0f}–{100 * hi:.0f}]"


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    return [r for r in rows if r["label"] == 1], [r for r in rows if r["label"] == 0]


def whole_table(groups) -> str:
    out = ["## 1. The whole photo alone (today's app)", "",
           "Must reproduce the app-ensemble rows of the v0.6.0 robustness evals on the same images.", "",
           "| Dataset | Condition | n AI / real | AI: LOW / Uncertain / HIGH | Real: LOW / Uncertain / HIGH | Real answered |",
           "|---|---|---|---|---|---|"]
    for (dataset, condition), rows in groups.items():
        ai, real = split(rows)
        a, r = answers(ai), answers(real)

        def bands(x):
            return " / ".join(pct(*share(x, {b}), ci=False) for b in (BAND_LOW, BAND_UNCERTAIN, BAND_HIGH)) if x else "–"
        out.append(f"| {dataset} | {condition} | {len(ai)} / {len(real)} | {bands(a)} | {bands(r)} | "
                   f"{pct(*share(r, {BAND_LOW, BAND_HIGH}))} |")
    return "\n".join(out)


def lift_tables(groups) -> str:
    out = ["## 2. Rule L: \"Likely not\" becomes \"Uncertain\" when the highest tile reaches t", "",
           "AI rows: AI images shown \"Likely not AI-generated\" (lower is better). Real rows: real images given a "
           "definite answer (higher is better; rule L never adds a \"Likely AI\" answer). Whole = today."]
    for variant in VARIANTS:
        out += ["", f"### Tile score: {variant}", "",
                "| Dataset | Condition | Measure | Whole | " + " | ".join(f"t={t:.2f}" for t in LIFT_THRESHOLDS) + " |",
                "|---|---|---|---|" + "---|" * len(LIFT_THRESHOLDS)]
        for (dataset, condition), rows in groups.items():
            ai, real = split(rows)
            if ai:
                cells = [pct(*share(answers(ai, "lift", variant, t), {BAND_LOW}), ci=False) for t in LIFT_THRESHOLDS]
                out.append(f"| {dataset} | {condition} | AI shown LOW | {pct(*share(answers(ai), {BAND_LOW}), ci=False)} | "
                           + " | ".join(cells) + " |")
            if real:
                cells = [pct(*share(answers(real, "lift", variant, t), {BAND_LOW, BAND_HIGH}), ci=False)
                         for t in LIFT_THRESHOLDS]
                out.append(f"| {dataset} | {condition} | Real answered | "
                           f"{pct(*share(answers(real), {BAND_LOW, BAND_HIGH}), ci=False)} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def preset_rule(groups) -> tuple[str, list[dict]]:
    """Pass/fail of every variant x threshold against the rule fixed before measuring."""
    conditions = sorted({c for (_, c) in groups}, key=lambda c: order_key(("", c)))
    verdicts = []
    out = ["## 3. The pre-set rule", "",
           f"Pass = MagicBrush AI shown LOW falls beyond its interval (new upper bound below today's lower bound) "
           f"in every condition, and {PHONE_SET} loses at most {100 * MAX_ANSWERED_DROP:.0f} points of definite "
           f"answers in every condition. Unsplash and FairFace are shown for information.", "",
           "| Tile score | t | " + " | ".join(f"MagicBrush LOW ({c})" for c in conditions)
           + " | " + " | ".join(f"{PHONE_SET} answered ({c})" for c in conditions)
           + " | unsplash-phone answered (original) | fairface answered (original) | Pass |",
           "|---|---|" + "---|" * (2 * len(conditions) + 3)]
    base = {}
    for key, rows in groups.items():
        ai, real = split(rows)
        base[key] = (share(answers(ai), {BAND_LOW}), share(answers(real), {BAND_LOW, BAND_HIGH}))
    out.append("| (today) | – | " + " | ".join(pct(*base[(EDITED_SET, c)][0]) if (EDITED_SET, c) in base else "–"
                                              for c in conditions)
               + " | " + " | ".join(pct(*base[(PHONE_SET, c)][1]) if (PHONE_SET, c) in base else "–" for c in conditions)
               + " | " + (pct(*base[("unsplash-phone", "original")][1]) if ("unsplash-phone", "original") in base else "–")
               + " | " + (pct(*base[("fairface", "original")][1]) if ("fairface", "original") in base else "–")
               + " | – |")
    for variant in VARIANTS:
        for t in LIFT_THRESHOLDS:
            ok, mb_cells, ph_cells = True, [], []
            for c in conditions:
                if (EDITED_SET, c) in groups:
                    ai, _ = split(groups[(EDITED_SET, c)])
                    k, n = share(answers(ai, "lift", variant, t), {BAND_LOW})
                    hi_new = wilson(k, n)[1]
                    lo_base = wilson(*base[(EDITED_SET, c)][0])[0]
                    good = hi_new < lo_base
                    ok &= good
                    mb_cells.append(pct(k, n) + ("" if good else " ✗"))
                else:
                    ok = False
                    mb_cells.append("–")
                if (PHONE_SET, c) in groups:
                    _, real = split(groups[(PHONE_SET, c)])
                    k, n = share(answers(real, "lift", variant, t), {BAND_LOW, BAND_HIGH})
                    kb, nb = base[(PHONE_SET, c)][1]
                    good = k / n >= kb / nb - MAX_ANSWERED_DROP - 1e-12
                    ok &= good
                    ph_cells.append(pct(k, n) + ("" if good else " ✗"))
                else:
                    ok = False
                    ph_cells.append("–")
            info = []
            for dataset in ("unsplash-phone", "fairface"):
                if (dataset, "original") in groups:
                    _, real = split(groups[(dataset, "original")])
                    info.append(pct(*share(answers(real, "lift", variant, t), {BAND_LOW, BAND_HIGH})))
                else:
                    info.append("–")
            verdicts.append({"variant": variant, "t": t, "pass": ok})
            out.append(f"| {variant} | {t:.2f} | " + " | ".join(mb_cells) + " | " + " | ".join(ph_cells)
                       + " | " + " | ".join(info) + f" | {'**yes**' if ok else 'no'} |")
    passing = [v for v in verdicts if v["pass"]]
    out.append("")
    if passing:
        best = min(passing, key=lambda v: _mb_low(groups, v["variant"], v["t"]))
        out.append(f"**{len(passing)} of {len(verdicts)} pass.** Lowest MagicBrush \"Likely not\" among them: "
                   f"tile score `{best['variant']}`, t = {best['t']:.2f}.")
    else:
        out.append(f"**None of the {len(verdicts)} pass.**")
    return "\n".join(out), verdicts


def _mb_low(groups, variant: str, t: float) -> float:
    rates = []
    for (dataset, _), rows in groups.items():
        if dataset == EDITED_SET:
            ai, _ = split(rows)
            k, n = share(answers(ai, "lift", variant, t), {BAND_LOW})
            rates.append(k / n if n else 1.0)
    return float(np.mean(rates)) if rates else 1.0


def high_table(groups) -> str:
    out = ["## 4. Rule H (reported only): \"Uncertain\" becomes \"Likely AI\" when 2 tiles reach h", "",
           "Real rows: real images shown \"Likely AI-generated\" (lower is better). AI rows: AI images shown "
           "\"Likely AI-generated\" (higher is better). Ensemble tile score.", "",
           "| Dataset | Condition | Measure | Whole | " + " | ".join(f"h={h:.2f}" for h in HIGH_THRESHOLDS) + " |",
           "|---|---|---|---|" + "---|" * len(HIGH_THRESHOLDS)]
    for (dataset, condition), rows in groups.items():
        ai, real = split(rows)
        if real:
            out.append(f"| {dataset} | {condition} | Real shown HIGH | {pct(*share(answers(real), {BAND_HIGH}))} | "
                       + " | ".join(pct(*share(answers(real, "high", "ensemble", h), {BAND_HIGH})) for h in HIGH_THRESHOLDS)
                       + " |")
        if ai:
            out.append(f"| {dataset} | {condition} | AI shown HIGH | {pct(*share(answers(ai), {BAND_HIGH}), ci=False)} | "
                       + " | ".join(pct(*share(answers(ai, "high", "ensemble", h), {BAND_HIGH}), ci=False)
                                    for h in HIGH_THRESHOLDS) + " |")
    return "\n".join(out)


def auc_table(groups) -> str:
    out = ["## 5. AUC of the highest tile score (sets with both classes)", "",
           "| Dataset | Condition | Whole photo | " + " | ".join(f"Max tile ({v})" for v in VARIANTS) + " |",
           "|---|---|---|" + "---|" * len(VARIANTS)]
    for (dataset, condition), rows in groups.items():
        labels = np.array([r["label"] for r in rows])
        if labels.min() == labels.max():
            continue
        whole = fast_auc(labels, np.array([r["whole_p"] for r in rows]))
        tiles = [fast_auc(labels, np.array([max(r["tile_p"][v]) for r in rows])) for v in VARIANTS]
        out.append(f"| {dataset} | {condition} | {whole:.3f} | " + " | ".join(f"{a:.3f}" for a in tiles) + " |")
    return "\n".join(out)


def faces_table(groups, groups_csv: Path | None) -> str:
    if groups_csv is None or not groups_csv.exists() or ("fairface", "original") not in groups:
        return "## 6. Real faces by group\n\n(no FairFace labels in this run)"
    with groups_csv.open() as f:
        # groups.csv names files by their path in the dataset ("real/xyz.jpg"); tiles rows by name.
        labels = {Path(row["file"]).name: row for row in csv.DictReader(f)}
    rows = [r for r in groups[("fairface", "original")] if r["label"] == 0]
    out = ["## 6. Real faces (FairFace, unedited) shown \"Uncertain\", by group", "",
           "Rule L never adds a \"Likely AI\" answer, so the false-alarm flags can't change; this shows who would "
           "get more \"Uncertain\" answers. Ensemble tile score.", "",
           "| Group | n | Whole | " + " | ".join(f"t={t:.2f}" for t in LIFT_THRESHOLDS) + " |",
           "|---|---|---|" + "---|" * len(LIFT_THRESHOLDS)]
    for field in ("age", "ethnicity", "gender"):
        values = sorted({labels[r["file"]][field] for r in rows if r["file"] in labels})
        for value in values:
            subset = [r for r in rows if r["file"] in labels and labels[r["file"]][field] == value]
            cells = [pct(*share(answers(subset, "lift", "ensemble", t), {BAND_UNCERTAIN}), ci=False)
                     for t in LIFT_THRESHOLDS]
            out.append(f"| {field}: {value} | {len(subset)} | {pct(*share(answers(subset), {BAND_UNCERTAIN}), ci=False)} | "
                       + " | ".join(cells) + " |")
    return "\n".join(out)


def timing(rows: list[dict]) -> str:
    whole = np.median([r["ms_whole"] for r in rows])
    tiles = np.median([r["ms_tiles"] for r in rows])
    n_tiles = int(np.median([len(r["tiles"]) for r in rows]))
    return ("## 7. Cost per photo\n\n"
            f"{n_tiles} tiles = {2 * n_tiles} more model runs per photo (the whole photo takes 3). Median on the CI "
            f"runner: whole photo {whole:.0f} ms, tiles {tiles:.0f} ms ({tiles / whole:.1f}x). Relative only; the "
            "phone measures its own in the device benchmark.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("--groups", type=Path, default=None, help="FairFace groups.csv (default: results/groups-fairface.csv)")
    parser.add_argument("--json", type=Path, default=None, help="write the pass/fail verdicts here")
    args = parser.parse_args()
    rows, _ = load(args.results)
    groups = group_rows(rows)
    print("# Tile scoring for partial AI edits (accuracy round 8)\n")
    print(whole_table(groups), end="\n\n")
    print(lift_tables(groups), end="\n\n")
    text, verdicts = preset_rule(groups)
    print(text, end="\n\n")
    print(high_table(groups), end="\n\n")
    print(auc_table(groups), end="\n\n")
    print(faces_table(groups, args.groups or args.results / "groups-fairface.csv"), end="\n\n")
    print(timing(rows))
    if args.json:
        args.json.write_text(json.dumps(verdicts, indent=1))


if __name__ == "__main__":
    main()
