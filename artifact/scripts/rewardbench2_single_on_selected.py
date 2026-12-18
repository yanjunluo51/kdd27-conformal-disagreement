#!/usr/bin/env python3
"""Single-model accuracy on the CRC and unique-majority selected pairs.

Reproduces the Extended Appendix C comparison on the eight-model RewardBench 2
pool. Each member's accuracy is evaluated on the test pairs CRC selects and on
the test pairs with a unique majority. The best member is chosen after observing
test accuracy, so it is an optimistic descriptive comparator.

Needs the eight pinned upstream score files:
    python3 scripts/rewardbench2_single_on_selected.py --input-dir /tmp/rewardbench2 --download
"""
import argparse
import json
from pathlib import Path

import rewardbench2_gold as G


def accuracy(models, name, rows):
    correct = 0
    for row in rows:
        scores = models[name][row["source_row"]]["scores"]
        negative = int(row["pair_id"].split(":")[1])
        correct += scores[0] > scores[negative]
    return correct / len(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path,
                        default=G.ROOT / "outputs" / "rewardbench2_single_on_selected.json")
    args = parser.parse_args()
    G.ensure_inputs(args.input_dir, args.download, G.MODEL_FILES_8)
    models = G.load_models(args.input_dir, G.MODEL_FILES_8)
    pairs, _, _ = G.build_pairs(models, G.MODEL_FILES_8)
    calibration = [r for r in pairs if r["split"] == "calibration"]
    test = [r for r in pairs if r["split"] == "test"]
    threshold, _ = G.prompt_crc_threshold(
        calibration, candidates=G.binary_lomo_support(len(G.MODEL_FILES_8)))
    sets = {
        "crc": [r for r in test if r["instability"] <= threshold],
        "unique_majority": [r for r in test if 2 * sum(r["votes"]) != len(r["votes"])],
    }
    names = [spec["model"] for spec in G.MODEL_FILES_8]
    out = {"test_pairs": len(test), "crc_threshold": threshold}
    for key, rows in sets.items():
        member = {name: round(accuracy(models, name, rows), 4) for name in names}
        best = max(member, key=member.get)
        out[key] = {
            "selected_pairs": len(rows),
            "coverage": round(len(rows) / len(test), 4),
            "ensemble_accuracy": round(
                sum(r["prediction"] == r["gold_label"] for r in rows) / len(rows), 4),
            "best_member": best,
            "best_member_accuracy": member[best],
            "member_accuracy": member,
        }
        print(f"{key}: n={len(rows)} coverage={out[key]['coverage']} "
              f"ensemble={out[key]['ensemble_accuracy']} best={best} {member[best]}")
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
