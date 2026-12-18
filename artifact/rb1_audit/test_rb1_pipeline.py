#!/usr/bin/env python3
"""Tests for the RewardBench v1 cross-version audit (paper appendix `app:rb1`).

Design: the regression test re-derives EVERY archived number in
rb1_results.json from the shipped derived-votes CSV and the frozen seed,
using an INDEPENDENT re-implementation of the LOMO/CRC logic (it does not
import rb1_pipeline.py). It therefore runs from the artifact contents alone;
the 30MB upstream score files are not required. When data/ is present, an
additional test checks the upstream files against SOURCE_SHA256.txt.

Run: python3 -m pytest test_rb1_pipeline.py  (or python3 test_rb1_pipeline.py)
"""
import csv
import hashlib
import itertools
import json
import statistics
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).parent
ALPHA = 0.10
SEED = 5165537749458718088
MODELS = ["QRM-Gemma-2-27B", "deberta-v3-large-v2", "internlm2-20b-reward",
          "Starling-RM-34B", "UltraRM-13b"]


# ---------- independent reference implementations (do NOT import the pipeline) ----------

def ref_lomo_u(votes):
    """LOMO instability from first principles: u = (1/M) * sum_m 1[tau_m != median(others)]."""
    m = len(votes)
    disagree = 0
    for i in range(m):
        others = sorted(votes[:i] + votes[i + 1:])
        med = others[len(others) // 2]  # odd-length list -> unique ordinal median
        if votes[i] != med:
            disagree += 1
    return disagree / m


def ref_crc_threshold(u_cal, n):
    """Eq. (3): largest lambda in {0, 1/4} with (n/(n+1))*Rhat(lam) + 1/(n+1) <= alpha."""
    lam_hat = None
    for lam in (0.0, 0.25):
        rhat = statistics.mean(u * (1.0 if u <= lam else 0.0) for u in u_cal) if n else 0.0
        if (n / (n + 1)) * rhat + 1.0 / (n + 1) <= ALPHA:
            lam_hat = lam
    return lam_hat


# ---------- unit tests: LOMO truth table and CRC edge cases ----------

def test_lomo_truth_table_m4_binary():
    assert ref_lomo_u([1, 1, 1, 1]) == 0.0
    assert ref_lomo_u([0, 0, 0, 0]) == 0.0
    for deviant in range(4):
        v = [1, 1, 1, 1]; v[deviant] = 0
        assert ref_lomo_u(v) == 0.25
        w = [0, 0, 0, 0]; w[deviant] = 1
        assert ref_lomo_u(w) == 0.25
    assert ref_lomo_u([1, 1, 0, 0]) == 1.0
    assert ref_lomo_u([1, 0, 1, 0]) == 1.0


def test_crc_infeasible_when_alpha_below_correction():
    # 1/(n+1) > alpha  =>  no feasible threshold even with zero empirical risk
    assert ref_crc_threshold([0.0] * 5, 5) is None      # 1/6 > 0.10
    assert ref_crc_threshold([0.0] * 9, 9) == 0.25      # 1/10 <= 0.10
    # heavy mass at 0.25 forces lambda down to 0
    assert ref_crc_threshold([0.25] * 100, 100) == 0.0


# ---------- fixtures from shipped artifact files ----------

@pytest.fixture(scope="module")
def votes_table():
    path = HERE / "rb1_derived_votes.csv"
    rows = list(csv.DictReader(open(path)))
    assert len(rows) == 2985
    return rows


@pytest.fixture(scope="module")
def results():
    return json.load(open(HERE / "rb1_results.json"))


# ---------- end-to-end regression: re-derive rb1_results.json from the CSV ----------

def test_full_regression_from_derived_votes(votes_table, results):
    tied = [r for r in votes_table if any(r[m] == "T" for m in MODELS)]
    keep = [r for r in votes_table if not any(r[m] == "T" for m in MODELS)]
    assert len(tied) == results["n_tied_excluded"] == 25
    assert len(keep) == results["n_retained"] == 2960

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(keep))
    n_cal = len(keep) // 2
    cal_pos = set(perm[:n_cal].tolist())
    cal = [keep[j] for j in range(len(keep)) if j in cal_pos]
    te = [keep[j] for j in range(len(keep)) if j not in cal_pos]
    assert len(cal) == results["n_cal"] == 1480
    assert len(te) == results["n_test"] == 1480

    for combo in itertools.combinations(MODELS, 4):
        held_out = [m for m in MODELS if m not in combo][0]
        entry = results["subensembles"][f"minus_{held_out}"]

        def u_of(row):
            return ref_lomo_u([int(row[m]) for m in combo])

        def maj_of(row):
            s = sum(int(row[m]) for m in combo)
            return 1 if s >= 3 else (0 if s <= 1 else None)

        u_cal = [u_of(r) for r in cal]
        lam_hat = ref_crc_threshold(u_cal, len(cal))
        assert lam_hat == entry["lambda_hat"] == 0.25

        cal_mass_raw = statistics.mean(u * (1.0 if u <= lam_hat else 0.0) for u in u_cal)
        n = len(cal)
        assert round(cal_mass_raw, 4) == entry["cal_mass_raw"]
        assert round((n / (n + 1)) * cal_mass_raw + 1.0 / (n + 1), 4) == entry["cal_mass_corrected"]

        u_te = [u_of(r) for r in te]
        sel = [r for r, u in zip(te, u_te) if u <= lam_hat]
        assert round(len(sel) / len(te), 4) == entry["test_coverage"]
        assert round(statistics.mean(u * (1.0 if u <= lam_hat else 0.0) for u in u_te), 4) == entry["test_mass"]
        assert round(statistics.mean(1 if maj_of(r) == 1 else 0 for r in sel), 4) == entry["selected_accuracy"]

        for level in (0.0, 0.25, 1.0):
            rows = [r for r, u in zip(te, u_te) if u == level]
            archived = entry["stratification"][str(level)]
            if not rows:
                assert archived is None
                continue
            assert round(len(rows) / len(te), 4) == archived["share"]
            accs = [1 if maj_of(r) == 1 else 0 for r in rows if maj_of(r) is not None]
            expected = round(statistics.mean(accs), 4) if accs else None
            assert expected == archived["gold_accuracy_of_majority"]


def test_stratification_direction(results):
    """Paper claim: accuracy at u=0 exceeds accuracy at u=1/4 in every subensemble."""
    for entry in results["subensembles"].values():
        s = entry["stratification"]
        assert s["0.0"]["gold_accuracy_of_majority"] > s["0.25"]["gold_accuracy_of_majority"]


# ---------- optional: upstream source integrity (only when data/ is present) ----------

@pytest.mark.skipif(not (HERE / "data").is_dir(), reason="upstream score files not shipped")
def test_source_file_hashes():
    expected = {}
    for line in open(HERE / "SOURCE_SHA256.txt"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, name = line.split(maxsplit=1)
        expected[name.strip()] = digest
    assert len(expected) == 5
    for name, digest in expected.items():
        h = hashlib.sha256((HERE / "data" / name).read_bytes()).hexdigest()
        assert h == digest, f"hash mismatch for {name}"


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v"]))
