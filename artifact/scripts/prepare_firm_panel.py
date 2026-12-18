#!/usr/bin/env python3
"""Document and verify the frozen 636-to-75 firm sampling design.

The licensed 636-firm source pool is not distributed.  This script (i) checks
the released panel against the published standardization constants and (ii)
reconstructs the selection when a licensed user supplies a compatible pool.
It performs no network or model-API calls.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DESIGN_PATH = ROOT / "data" / "sampling_design.json"
PANEL_PATH = ROOT / "data" / "firm_panel.csv"


def load_design(path=DESIGN_PATH):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def proxy_value(row, design):
    moments = design["proxy"]["moments"]
    weight = float(row.get("industry_weight", row.get("emissions_weight")))
    assets = float(row["assets_yuan"])
    roa = float(row.get("return_on_assets", row.get("roa")))
    leverage = float(row["leverage"])
    z_assets = (
        math.log(assets) - moments["log_assets_yuan"]["mean"]
    ) / moments["log_assets_yuan"]["population_sd"]
    z_roa = (
        roa - moments["return_on_assets"]["mean"]
    ) / moments["return_on_assets"]["population_sd"]
    z_leverage = (
        leverage - moments["leverage"]["mean"]
    ) / moments["leverage"]["population_sd"]
    return z_assets + weight + z_roa - z_leverage


def verify_released_panel(path=PANEL_PATH, tolerance=0.004):
    design = load_design()
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != design["released_panel"]["rows"]:
        raise ValueError(f"expected 75 released rows, found {len(rows)}")
    errors = []
    for row in rows:
        observed = float(row["selection_proxy"])
        expected = proxy_value(row, design)
        errors.append(abs(observed - expected))
    maximum = max(errors)
    if maximum > tolerance:
        raise ValueError(
            f"released proxy mismatch: max error {maximum:.6f} > {tolerance}"
        )
    return {"rows": len(rows), "maximum_rounding_error": maximum}


def reconstruct(pool_path, output_path):
    """Reconstruct the panel from a licensed derived pool CSV.

    Required columns are item_id, industry_code, assets_yuan,
    return_on_assets, and leverage.  The full-precision inputs should be used.
    """

    design = load_design()
    weights = design["proxy"]["industry_weights"]
    with Path(pool_path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != design["source"]["derived_pool_size"]:
        raise ValueError(f"expected 636 eligible rows, found {len(rows)}")
    for index, row in enumerate(rows):
        prefix = row["industry_code"][:3]
        if prefix not in weights:
            raise ValueError(f"unsupported industry prefix: {prefix}")
        row["industry_weight"] = weights[prefix]
        row["selection_proxy"] = proxy_value(row, design)
        row["_source_order"] = index
    ranked = sorted(
        rows, key=lambda row: (-row["selection_proxy"], row["_source_order"])
    )
    high = ranked[:25]
    low = ranked[-25:]
    middle = ranked[25:-25]
    spread, start = min(
        (middle[i]["selection_proxy"] - middle[i + 24]["selection_proxy"], i)
        for i in range(len(middle) - 24)
    )
    close = middle[start : start + 25]
    for stratum, group in (
        ("high_proxy", high), ("close_call", close), ("low_proxy", low)
    ):
        for row in group:
            row["sampling_stratum"] = stratum
    selected = high + close + low
    fieldnames = [
        "item_id", "industry_code", "sampling_stratum", "assets_yuan",
        "leverage", "return_on_assets", "industry_weight", "selection_proxy",
    ]
    with Path(output_path).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fieldnames} for row in selected)
    return {"rows": len(selected), "close_call_spread": spread, "start": start}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-released", action="store_true")
    parser.add_argument("--pool-csv")
    parser.add_argument("--output")
    parser.add_argument("--print-pool-sha256", action="store_true")
    args = parser.parse_args()
    if args.verify_released or not args.pool_csv:
        print(json.dumps(verify_released_panel(), indent=2))
    if args.pool_csv:
        if not args.output:
            parser.error("--output is required with --pool-csv")
        print(json.dumps(reconstruct(args.pool_csv, args.output), indent=2))
        if args.print_pool_sha256:
            print(sha256(args.pool_csv))


if __name__ == "__main__":
    main()
