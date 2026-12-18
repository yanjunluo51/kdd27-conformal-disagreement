#!/usr/bin/env python3
"""External gold-label audit on RewardBench 2.

The audit uses only publicly released per-candidate scores from a frozen
four- or eight-model panel. Non-Ties prompts have one gold response followed
by three rejected responses. Each prompt is expanded into three binary comparisons;
the left/right orientation is deterministically randomized so the gold label
is not constant.  Calibration/test splitting and CRC calibration are performed
at the prompt level before expansion.  All non-Ties prompts are ordered by
official source row, shuffled once with a pre-specified seed, and cut once;
neither subset nor gold enters the permutation key.  This prevents pair-level
leakage and treats the prompt---not its correlated pairs---as the exchangeable
unit.

The benchmark's gold structure defines the gold-vs-rejected pairs.  Once those
pairs are constructed, the CRC threshold is calibrated from cross-model
instability only; gold outcomes are not used to choose the threshold.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import math
import os
import random
import statistics as st
import urllib.request
from collections import defaultdict
from pathlib import Path


DATASET = "allenai/reward-bench-2-results"
DATASET_REVISION = "b19c7033e964187d12e74a43a07f2d727a3d37e5"
ALPHA = 0.10
ORIENTATION_SALT = "rewardbench2-gold-orientation-v1"
BOOTSTRAP_SEED = 20260710
ROOT = Path(__file__).resolve().parents[1]
SPLIT_PROTOCOL_PATH = ROOT / "data" / "rewardbench2_split_protocol.json"
SPLIT_PROTOCOL_VERSION = "rewardbench2-global-uniform-v1"
SPLIT_SEED_INTEGER = 873826021084676092
SPLIT_TOTAL_PROMPTS = 1763
SPLIT_CALIBRATION_PROMPTS = 881
SPLIT_TEST_PROMPTS = 882
SPLIT_RULE = (
    "Sort the 1763 non-Ties prompts by official source_row, apply "
    "random.Random(seed_integer).shuffle once, assign the first 881 prompts "
    "to calibration and the remaining 882 to test, then expand prompts into pairs."
)
SPLIT_ASSIGNMENT_DIGEST_FORMAT = (
    "SHA-256 of source_row,split\\n records sorted by integer source_row"
)
EXPECTED_SPLIT_PROTOCOL = {
    "protocol_version": SPLIT_PROTOCOL_VERSION,
    "frozen_at_utc": "2026-07-13T13:56:38Z",
    "seed_hex": "0c207422ee3ebffc",
    "seed_integer": SPLIT_SEED_INTEGER,
    "seed_source": (
        "One 64-bit value generated once with OpenSSL RAND_bytes before the "
        "revised split was evaluated."
    ),
    "assignment": SPLIT_RULE,
    "exclusions": (
        "The permutation key and assignment use neither subset nor gold outcomes."
    ),
    "commitment": (
        "This first frozen assignment is retained regardless of the resulting "
        "coverage or accuracy; no alternative seed is screened."
    ),
}

MODEL_FILES_4 = (
    {
        "model": "allenai/Llama-3.1-Tulu-3-8B-RM",
        "filename": "allenai_Llama-3.1-Tulu-3-8B-RM.json",
        "remote_path": "eval-set-scores/allenai/Llama-3.1-Tulu-3-8B-RM.json",
        "sha256": "06bde459f30a0855558a927ea1dcbf32905971a4bc0716a7625e1d09c0b937e6",
    },
    {
        "model": "nicolinho/QRM-Gemma-2-27B",
        "filename": "nicolinho_QRM-Gemma-2-27B.json",
        "remote_path": "eval-set-scores/nicolinho/QRM-Gemma-2-27B.json",
        "sha256": "0ce323e60d891e0086e0095865b3a8f7a09b508040a64e50524ec09aa205cf7b",
    },
    {
        "model": "Qwen/WorldPM-72B",
        "filename": "qwen_WorldPM-72B.json",
        "remote_path": "eval-set-scores/Qwen/WorldPM-72B.json",
        "sha256": "38e513df9eacd89074653cba25e792ab2dcd38dd5251ee2f0ce80873f2d3dd48",
    },
    {
        "model": "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
        "filename": "skywork_Skywork-Reward-V2-Llama-3.1-8B.json",
        "remote_path": "eval-set-scores/Skywork/Skywork-Reward-V2-Llama-3.1-8B.json",
        "sha256": "c93e6d7d064c47d2236f474d2f7733dac2716485d64c19f193b2d2b0fdd5e14a",
    },
)

MODEL_FILES_8 = MODEL_FILES_4 + (
    {
        "model": "OpenAssistant/reward-model-deberta-v3-large-v2",
        "filename": "openassistant_reward-model-deberta-v3-large-v2.json",
        "remote_path": "eval-set-scores/OpenAssistant/reward-model-deberta-v3-large-v2.json",
        "sha256": "62f0bb8ad34b4065044a1c278b1f47ef00b803a84c05205eeb99aa5b306f297f",
    },
    {
        "model": "internlm/internlm2-20b-reward",
        "filename": "internlm_internlm2-20b-reward.json",
        "remote_path": "eval-set-scores/internlm/internlm2-20b-reward.json",
        "sha256": "029511a5f0d4b2477b4741d92a637469953f989000f207d5c139c6411a90aeba",
    },
    {
        "model": "Nexusflow/Starling-RM-34B",
        "filename": "nexusflow_Starling-RM-34B.json",
        "remote_path": "eval-set-scores/Nexusflow/Starling-RM-34B.json",
        "sha256": "b5ee0ea9a3fdc47c999bb1e090418eeca8b2fbacb6d95856ac1552d58f39a98c",
    },
    {
        "model": "openbmb/UltraRM-13b",
        "filename": "openbmb_UltraRM-13b.json",
        "remote_path": "eval-set-scores/openbmb/UltraRM-13b.json",
        "sha256": "ccb754d744fe465ee3a7fcfeb33d4ec48b2c1f9cd6adfa55e292770fd950f8b6",
    },
)

PANELS = {"four": MODEL_FILES_4, "eight": MODEL_FILES_8}
# Backward-compatible alias for the original four-model regression tests.
MODEL_FILES = MODEL_FILES_4


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_url(remote_path: str) -> str:
    return (
        f"https://huggingface.co/datasets/{DATASET}/resolve/"
        f"{DATASET_REVISION}/{remote_path}?download=true"
    )


def ensure_inputs(input_dir: Path, download: bool, model_files=MODEL_FILES_4) -> None:
    input_dir.mkdir(parents=True, exist_ok=True)
    for spec in model_files:
        path = input_dir / spec["filename"]
        if not path.exists():
            if not download:
                raise FileNotFoundError(
                    f"missing {path}; rerun with --download or place the pinned file there"
                )
            temporary = path.with_suffix(path.suffix + ".part")
            urllib.request.urlretrieve(_download_url(spec["remote_path"]), temporary)
            os.replace(temporary, path)
        observed = _sha256(path)
        if observed != spec["sha256"]:
            raise ValueError(
                f"SHA-256 mismatch for {path.name}: {observed} != {spec['sha256']}"
            )


def _scalar(raw):
    while isinstance(raw, list):
        if len(raw) != 1:
            raise ValueError(f"expected a scalar or singleton list, got {raw!r}")
        raw = raw[0]
    if not isinstance(raw, (int, float)) or not math.isfinite(float(raw)):
        raise ValueError(f"invalid finite score: {raw!r}")
    return float(raw)


def load_models(input_dir: Path, model_files=MODEL_FILES_4):
    loaded = {}
    common_length = None
    for spec in model_files:
        path = input_dir / spec["filename"]
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        if payload.get("model") != spec["model"]:
            raise ValueError(
                f"model mismatch in {path.name}: {payload.get('model')!r}"
            )
        lengths = {
            len(payload[field])
            for field in ("id", "subset", "num_correct", "scores")
        }
        if len(lengths) != 1:
            raise ValueError(f"column length mismatch in {path.name}: {lengths}")
        records = []
        for index, item_id in enumerate(payload["id"]):
            records.append(
                {
                    "source_id": str(item_id),
                    "subset": payload["subset"][index],
                    "num_correct": int(payload["num_correct"][index]),
                    "scores": tuple(
                        _scalar(score) for score in payload["scores"][index]
                    ),
                }
            )
        if common_length is None:
            common_length = len(records)
        elif len(records) != common_length:
            raise ValueError(
                f"row-count mismatch for {path.name}: {len(records)} != {common_length}"
            )
        loaded[spec["model"]] = records
    return loaded


def load_split_protocol(path=SPLIT_PROTOCOL_PATH):
    """Read and fail closed on any drift from the frozen split commitment."""

    with Path(path).open(encoding="utf-8") as handle:
        protocol = json.load(handle)
    mismatches = {
        key: (protocol.get(key), expected)
        for key, expected in EXPECTED_SPLIT_PROTOCOL.items()
        if protocol.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"RewardBench split protocol mismatch: {mismatches}")
    if int(protocol["seed_hex"], 16) != protocol["seed_integer"]:
        raise ValueError("RewardBench split protocol seed_hex does not match seed_integer")
    return protocol


def prompt_splits(source_rows, require_frozen_universe=False):
    """Apply the frozen PRNG implementation of the ideal uniform global cut."""

    protocol = load_split_protocol()
    source_rows = [int(source_row) for source_row in source_rows]
    if len(source_rows) != len(set(source_rows)):
        raise ValueError("source_row values must be unique before prompt splitting")
    ordered = sorted(source_rows)
    if require_frozen_universe and len(ordered) != SPLIT_TOTAL_PROMPTS:
        raise ValueError(
            f"frozen split requires {SPLIT_TOTAL_PROMPTS} prompts; got {len(ordered)}"
        )
    rng = random.Random(protocol["seed_integer"])
    rng.shuffle(ordered)
    cut = SPLIT_CALIBRATION_PROMPTS if require_frozen_universe else len(ordered) // 2
    return {
        str(source_row): (
            "calibration" if index < cut else "test"
        )
        for index, source_row in enumerate(ordered)
    }


def split_assignment_digest(split_map):
    """Hash a canonical source-row-only assignment record."""

    canonical = "".join(
        f"{source_row},{split_map[str(source_row)]}\n"
        for source_row in sorted(int(key) for key in split_map)
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def validate_pair_splits(rows, require_frozen_universe=True):
    """Fail closed unless derived rows carry the locked global assignment."""

    prompt_rows = {str(row["source_row"]) for row in rows}
    expected = prompt_splits(
        prompt_rows, require_frozen_universe=require_frozen_universe
    )
    observed = {}
    observed_subsets = {}
    for row in rows:
        key = str(row["source_row"])
        label = row.get("split")
        if key in observed and observed[key] != label:
            raise ValueError(f"inconsistent split labels within prompt {key!r}")
        if key in observed_subsets and observed_subsets[key] != row["subset"]:
            raise ValueError(f"inconsistent subset labels within prompt {key!r}")
        observed[key] = label
        observed_subsets[key] = row["subset"]
    mismatches = [
        key for key in prompt_rows if observed.get(key) != expected[key]
    ]
    if mismatches:
        example = sorted(mismatches)[:3]
        raise ValueError(
            "derived input does not match the locked global prompt split; "
            f"example mismatches: {example}"
        )
    return split_assignment_digest(expected)


def _orientation(item_id: str, negative_index: int) -> bool:
    digest = hashlib.sha256(
        f"{ORIENTATION_SALT}|{item_id}|{negative_index}".encode()
    ).digest()
    return bool(digest[0] & 1)


def _lomo_binary_instability(votes):
    if len(votes) < 4 or len(votes) % 2 or any(vote not in (0, 1) for vote in votes):
        raise ValueError("an even panel of at least four binary votes is required")
    deviations = 0
    for index, vote in enumerate(votes):
        others = votes[:index] + votes[index + 1 :]
        consensus = int(st.median(others))
        deviations += vote != consensus
    instability = deviations / len(votes)
    if instability == 1.0:
        prediction = None
    else:
        prediction = int(sum(votes) > len(votes) / 2)
    return instability, prediction


def binary_lomo_support(model_count):
    """Return the fixed instability support for an even binary-vote panel."""

    if model_count < 4 or model_count % 2:
        raise ValueError("model_count must be even and at least four")
    return tuple(
        sorted(
            {
                _lomo_binary_instability(tuple(votes))[0]
                for votes in itertools.product((0, 1), repeat=model_count)
            }
        )
    )


def build_pairs(models, model_files=MODEL_FILES_4, require_frozen_split=True):
    model_names = tuple(spec["model"] for spec in model_files)
    first = models[model_names[0]]
    prompt_keys = [
        (str(index), record["subset"])
        for index, record in enumerate(first)
        if record["subset"] != "Ties"
    ]
    split_map = prompt_splits(
        (row_index for row_index, _ in prompt_keys),
        require_frozen_universe=require_frozen_split,
    )
    pairs = []
    excluded_ties = 0
    source_id_mismatches = 0
    for row_index_text, subset in sorted(
        prompt_keys, key=lambda value: (value[1], int(value[0]))
    ):
        row_index = int(row_index_text)
        records = [models[model][row_index] for model in model_names]
        source_ids = {record["source_id"] for record in records}
        source_id_mismatch = len(source_ids) != 1
        if source_id_mismatch:
            source_id_mismatches += 1
        shapes = {
            (record["subset"], record["num_correct"], len(record["scores"]))
            for record in records
        }
        if len(shapes) != 1:
            raise ValueError(
                f"row-structure mismatch for prompt {(row_index_text, subset)}: "
                f"{shapes}"
            )
        observed_subset, num_correct, candidate_count = shapes.pop()
        if observed_subset != subset or num_correct != 1 or candidate_count != 4:
            raise ValueError(
                f"non-Ties prompt {(row_index_text, subset)} must have one gold "
                "and four candidates; "
                f"observed {(observed_subset, num_correct, candidate_count)}"
            )
        for negative_index in range(1, candidate_count):
            gold_on_left = _orientation(row_index_text, negative_index)
            votes = []
            tied = False
            for record in records:
                gold_score = record["scores"][0]
                negative_score = record["scores"][negative_index]
                if gold_score == negative_score:
                    tied = True
                    break
                model_prefers_gold = gold_score > negative_score
                votes.append(int(model_prefers_gold == gold_on_left))
            if tied:
                excluded_ties += 1
                continue
            instability, prediction = _lomo_binary_instability(tuple(votes))
            pairs.append(
                {
                    "pair_id": f"{row_index_text}:{negative_index}",
                    "prompt_id": f"rb2:{row_index_text}",
                    "source_row": row_index,
                    "subset": subset,
                    "split": split_map[row_index_text],
                    "gold_label": int(gold_on_left),
                    "votes": votes,
                    "instability": instability,
                    "prediction": prediction,
                    "source_id_mismatch": source_id_mismatch,
                }
            )
    return pairs, excluded_ties, source_id_mismatches


def crc_threshold(instabilities, alpha=ALPHA, candidates=None):
    if not instabilities:
        raise ValueError("calibration instabilities must be nonempty")
    sample_size = len(instabilities)
    threshold = None
    candidates = (
        sorted({value for value in instabilities if value < 1.0} | {0.0})
        if candidates is None
        else sorted(value for value in candidates if value < 1.0)
    )
    for candidate in candidates:
        mass = sum(value for value in instabilities if value <= candidate) / sample_size
        corrected = sample_size / (sample_size + 1) * mass + 1 / (sample_size + 1)
        if corrected <= alpha:
            threshold = candidate
    return threshold


def _group_by_prompt(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["prompt_id"]].append(row)
    return grouped


def prompt_crc_threshold(rows, alpha=ALPHA, candidates=None):
    """Calibrate CRC from one bounded aggregate loss per prompt."""

    grouped = _group_by_prompt(rows)
    if not grouped:
        raise ValueError("calibration prompts must be nonempty")
    sample_size = len(grouped)
    candidates = (
        sorted(
            {
                row["instability"]
                for prompt_rows in grouped.values()
                for row in prompt_rows
                if row["instability"] < 1.0
            }
            | {0.0}
        )
        if candidates is None
        else sorted(value for value in candidates if value < 1.0)
    )
    threshold = None
    diagnostics = {}
    for candidate in candidates:
        prompt_losses = [
            st.mean(
                row["instability"]
                if row["instability"] <= candidate
                else 0.0
                for row in prompt_rows
            )
            for prompt_rows in grouped.values()
        ]
        mass = st.mean(prompt_losses)
        corrected = sample_size / (sample_size + 1) * mass + 1 / (
            sample_size + 1
        )
        diagnostics[str(candidate)] = {
            "prompt_mass": mass,
            "corrected_prompt_mass": corrected,
        }
        if corrected <= alpha:
            threshold = candidate
    return threshold, diagnostics


def _metrics(rows, threshold):
    selected = [
        row
        for row in rows
        if threshold is not None and row["instability"] <= threshold
    ]
    correct = sum(row["prediction"] == row["gold_label"] for row in selected)
    prompt_rows = _group_by_prompt(rows)
    prompt_mass = (
        st.mean(
            st.mean(
                row["instability"]
                if threshold is not None and row["instability"] <= threshold
                else 0.0
                for row in grouped_rows
            )
            for grouped_rows in prompt_rows.values()
        )
        if prompt_rows
        else 0.0
    )
    return {
        "pairs": len(rows),
        "prompts": len(prompt_rows),
        "selected_pairs": len(selected),
        "coverage": len(selected) / len(rows) if rows else 0.0,
        "gold_accuracy": correct / len(selected) if selected else None,
        "gold_error": 1 - correct / len(selected) if selected else None,
        "instability_mass": (
            sum(row["instability"] for row in selected) / len(rows) if rows else 0.0
        ),
        "prompt_instability_mass": prompt_mass,
        "selected_instability_rate": (
            st.mean(row["instability"] for row in selected) if selected else 0.0
        ),
    }


def _quantile(values, probability):
    ordered = sorted(values)
    if not ordered:
        return None
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def cluster_bootstrap(calibration_rows, test_rows, candidates, repetitions=2000):
    """Prompt-cluster bootstrap that re-calibrates the complete pipeline."""

    calibration_grouped = _group_by_prompt(calibration_rows)
    test_grouped = _group_by_prompt(test_rows)
    calibration_prompts = sorted(calibration_grouped)
    test_prompts = sorted(test_grouped)
    rng = random.Random(BOOTSTRAP_SEED)
    coverages, accuracies = [], []
    threshold_labels = []
    for _ in range(repetitions):
        sampled_calibration = [
            rng.choice(calibration_prompts) for _ in calibration_prompts
        ]
        sampled_test = [rng.choice(test_prompts) for _ in test_prompts]
        calibration_replicate = [
            {**row, "prompt_id": f"bootstrap-cal-{index}"}
            for index, prompt in enumerate(sampled_calibration)
            for row in calibration_grouped[prompt]
        ]
        threshold, _ = prompt_crc_threshold(
            calibration_replicate, candidates=candidates
        )
        threshold_labels.append("none" if threshold is None else str(threshold))
        test_replicate = [
            row for prompt in sampled_test for row in test_grouped[prompt]
        ]
        metrics = _metrics(test_replicate, threshold)
        coverages.append(metrics["coverage"])
        if metrics["gold_accuracy"] is not None:
            accuracies.append(metrics["gold_accuracy"])
    return {
        "repetitions": repetitions,
        "seed": BOOTSTRAP_SEED,
        "recalibrates_threshold": True,
        "threshold_frequency": {
            label: threshold_labels.count(label) / len(threshold_labels)
            for label in sorted(set(threshold_labels))
        },
        "coverage_95ci": [_quantile(coverages, 0.025), _quantile(coverages, 0.975)],
        "gold_accuracy_95ci": [
            _quantile(accuracies, 0.025),
            _quantile(accuracies, 0.975),
        ],
    }


def audit(
    pairs,
    excluded_score_ties,
    source_id_mismatches,
    model_files,
    bootstrap_repetitions=2000,
):
    protocol = load_split_protocol()
    assignment_digest = validate_pair_splits(pairs)
    support = binary_lomo_support(len(model_files))
    candidates = tuple(value for value in support if value < 1.0)
    calibration = [row for row in pairs if row["split"] == "calibration"]
    test = [row for row in pairs if row["split"] == "test"]
    threshold, calibration_diagnostics = prompt_crc_threshold(
        calibration, candidates=candidates
    )
    unique_majority = _metrics(test, max(candidates))
    selected = _metrics(test, threshold)
    by_instability = {}
    for value in support:
        rows = [row for row in test if row["instability"] == value]
        decided = [row for row in rows if row["prediction"] is not None]
        by_instability[str(value)] = {
            "pairs": len(rows),
            "gold_accuracy": (
                sum(row["prediction"] == row["gold_label"] for row in decided)
                / len(decided)
                if decided
                else None
            ),
        }
    by_subset = {}
    for subset in sorted({row["subset"] for row in test}):
        by_subset[subset] = _metrics(
            [row for row in test if row["subset"] == subset], threshold
        )
    model_accuracy = {
        spec["model"]: sum(
            row["votes"][model_index] == row["gold_label"] for row in test
        )
        / len(test)
        for model_index, spec in enumerate(model_files)
    }
    mismatch_calibration = [
        row for row in calibration if not row.get("source_id_mismatch", False)
    ]
    mismatch_test = [
        row for row in test if not row.get("source_id_mismatch", False)
    ]
    mismatch_threshold, mismatch_diagnostics = prompt_crc_threshold(
        mismatch_calibration, candidates=candidates
    )
    mismatch_sensitivity = {
        "crc_threshold": mismatch_threshold,
        "calibration_prompts": len(_group_by_prompt(mismatch_calibration)),
        "calibration_prompt_diagnostics": mismatch_diagnostics,
        **_metrics(mismatch_test, mismatch_threshold),
    }
    return {
        "dataset": DATASET,
        "dataset_revision": DATASET_REVISION,
        "models": [spec["model"] for spec in model_files],
        "alpha": ALPHA,
        "tie_rule": (
            "exact per-model score ties excluded; even-panel tied majorities "
            "forced to abstain"
        ),
        "fixed_instability_support": list(support),
        "split_protocol_version": protocol["protocol_version"],
        "split_seed_integer": protocol["seed_integer"],
        "split_rule": SPLIT_RULE,
        "split_assignment_sha256": assignment_digest,
        "split_assignment_digest_format": SPLIT_ASSIGNMENT_DIGEST_FORMAT,
        "calibration_unit": "prompt mean of selected pairwise disagreement",
        "orientation_rule": "SHA-256 deterministic left/right randomization",
        "calibration_prompts": len({row["prompt_id"] for row in calibration}),
        "test_prompts": len({row["prompt_id"] for row in test}),
        "calibration_pairs": len(calibration),
        "test_pairs": len(test),
        "excluded_exact_score_ties": excluded_score_ties,
        "source_id_mismatch_rows": source_id_mismatches,
        "crc_threshold": threshold,
        "calibration_prompt_diagnostics": calibration_diagnostics,
        "test_unique_majority": unique_majority,
        "test_crc_selected": selected,
        "crc_equals_unique_majority_on_test": selected == unique_majority,
        "single_model_gold_accuracy": model_accuracy,
        "test_excluding_source_id_mismatches": mismatch_sensitivity,
        "test_by_instability": by_instability,
        "test_by_subset": by_subset,
        "cluster_bootstrap": cluster_bootstrap(
            calibration,
            test,
            candidates=candidates,
            repetitions=bootstrap_repetitions,
        ),
        "source_files": [
            {
                "model": spec["model"],
                "remote_path": spec["remote_path"],
                "sha256": spec["sha256"],
            }
            for spec in model_files
        ],
    }


def verify_expected(result, expected_path: Path):
    if not expected_path.exists():
        raise FileNotFoundError(f"missing locked RewardBench expectations: {expected_path}")
    with expected_path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    failures = []
    for check in payload["checks"]:
        value = result
        try:
            for key in check["path"]:
                value = value[int(key)] if isinstance(value, list) else value[key]
        except (KeyError, IndexError, TypeError):
            failures.append(f"{'.'.join(check['path'])}: path missing")
            continue
        expected = check["expected"]
        tolerance = check.get("tolerance", 0)
        if isinstance(expected, (int, float)) and not isinstance(expected, bool):
            matches = math.isclose(
                float(value), float(expected), rel_tol=0, abs_tol=float(tolerance)
            )
        else:
            matches = value == expected
        if not matches:
            failures.append(
                f"{'.'.join(check['path'])}: {value!r} != {expected!r} "
                f"(tol={tolerance})"
            )
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input-dir", type=Path)
    source.add_argument("--derived-input", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--panel", choices=sorted(PANELS), default="eight")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--derived-output", type=Path)
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument(
        "--expected",
        type=Path,
        default=None,
    )
    args = parser.parse_args()
    model_files = PANELS[args.panel]
    expected_path = args.expected or (
        ROOT
        / (
            "expected_rewardbench2_results.json"
            if args.panel == "four"
            else "expected_rewardbench2_panel8_results.json"
        )
    )

    if args.derived_input:
        protocol = load_split_protocol()
        opener = gzip.open if args.derived_input.suffix == ".gz" else open
        with opener(args.derived_input, "rt", encoding="utf-8") as handle:
            derived = json.load(handle)
        expected_models = [spec["model"] for spec in model_files]
        if (
            derived.get("dataset") != DATASET
            or derived.get("dataset_revision") != DATASET_REVISION
            or derived.get("models") != expected_models
            or derived.get("split_protocol_version")
            != protocol["protocol_version"]
            or derived.get("split_seed_integer") != protocol["seed_integer"]
            or derived.get("split_rule") != SPLIT_RULE
            or derived.get("split_assignment_digest_format")
            != SPLIT_ASSIGNMENT_DIGEST_FORMAT
        ):
            raise ValueError("derived-input provenance does not match the locked audit")
        pairs = derived["pairs"]
        observed_digest = validate_pair_splits(pairs)
        if derived.get("split_assignment_sha256") != observed_digest:
            raise ValueError("derived-input split assignment digest does not match")
        excluded = int(derived["excluded_exact_score_ties"])
        source_id_mismatches = int(derived["source_id_mismatch_rows"])
    else:
        ensure_inputs(args.input_dir, args.download, model_files)
        models = load_models(args.input_dir, model_files)
        pairs, excluded, source_id_mismatches = build_pairs(models, model_files)
    result = audit(
        pairs,
        excluded,
        source_id_mismatches,
        model_files,
        args.bootstrap_repetitions,
    )
    failures = verify_expected(result, expected_path)
    if failures:
        raise ValueError("RewardBench locked-value audit failed:\n" + "\n".join(failures))

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if args.derived_output:
        args.derived_output.parent.mkdir(parents=True, exist_ok=True)
        protocol = load_split_protocol()
        assignment_digest = validate_pair_splits(pairs)
        derived = {
            "dataset": DATASET,
            "dataset_revision": DATASET_REVISION,
            "models": [spec["model"] for spec in model_files],
            "split_protocol_version": protocol["protocol_version"],
            "split_seed_integer": protocol["seed_integer"],
            "split_rule": SPLIT_RULE,
            "split_assignment_sha256": assignment_digest,
            "split_assignment_digest_format": SPLIT_ASSIGNMENT_DIGEST_FORMAT,
            "excluded_exact_score_ties": excluded,
            "source_id_mismatch_rows": source_id_mismatches,
            "pairs": pairs,
        }
        opener = gzip.open if args.derived_output.suffix == ".gz" else open
        with opener(args.derived_output, "wt", encoding="utf-8") as handle:
            json.dump(derived, handle, separators=(",", ":"))
            handle.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
