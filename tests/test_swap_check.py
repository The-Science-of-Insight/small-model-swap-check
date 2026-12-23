"""Tests for swap_check.py: the tool's functions reproduce all four rounds of the case study exactly, a small
hand-checked example, the cost model against the radiology study's formula, and bad input is refused.
Run: python3 -m pytest -q -p no:cacheprovider test_swap_check.py"""
from conftest import load_study
import json
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
import small_model_swap_check as sc  # noqa: E402
inv = load_study()  # noqa: E402

SAVED = json.load(open(os.path.join(HERE, "results.json")))["results"]
SHARED = ("mcnemar_exact", "paired_diff", "cluster_boot_ci", "provisioned_cost", "break_even", "route")


def _rerun(rid):
    """Rerun one round of investigate.py with every shared function replaced by the tool's own."""
    saved = {k: getattr(inv, k) for k in SHARED}
    try:
        for k in SHARED:
            setattr(inv, k, getattr(sc, k))
        inv.SCALE = 1.0
        rng = np.random.default_rng([inv.SEED, int(rid[1:])])
        return inv.ROUNDS[rid](rng)
    finally:
        for k, v in saved.items():
            setattr(inv, k, v)


@pytest.mark.parametrize("rid", ["R1", "R2", "R3", "R4"])
def test_round_reproduced(rid):
    assert _rerun(rid) == SAVED[rid]


def test_key_numbers():
    r = SAVED
    assert r["R1"]["indist"]["gap5_s3_n100"] == 0.85
    assert r["R1"]["noninf"]["gap0_s3_n100"] == 0.1135
    assert r["R3"]["naive_be_std"] == 899.3
    assert r["R3"]["be_median"]["short_on"] == 2587473.6
    # owned GPU (added after independent review 1): list price over 3 years plus power for 8,760 hours
    assert r["R3"]["owned_floor_per_year"] == pytest.approx(8000 / 3 + 0.042 * 8760, abs=0.01)
    # an always-on break-even is close to the annual floor cost over the hosted price
    assert r["R3"]["be_median"]["short_owned"] == pytest.approx(r["R3"]["owned_floor_per_year"] / 0.0024, rel=0.01)
    assert r["R3"]["be_median"]["short_on"] == pytest.approx(r["R3"]["always_on_floor_per_year"] / 0.0024, rel=0.01)
    assert r["R4"]["noninf"]["s3_sd6_r10"] == 1.0


def test_hand_example():
    small = [1, 1, 1, 0, 0, 1, 1, 1, 1, 1]
    hosted = [1, 0, 0, 1, 0, 1, 1, 1, 1, 1]
    d, lo, hi, n10, n01 = sc.paired_diff(small, hosted)
    assert (n10, n01) == (2, 1) and d == pytest.approx(0.1)
    # var = ((3) - 1/10)/100 = 0.029
    assert hi - d == pytest.approx(sc.Z * np.sqrt(0.029))
    assert sc.mcnemar_exact(2, 1) == pytest.approx(1.0)
    assert sc.mcnemar_exact(0, 6) == pytest.approx(2 / 64)


def test_cost_matches_radiology_formula():
    # per-item formula with the radiology study's inputs gives about 900 items a year
    be = sc.break_even(6.05, 3, 0.0024, inv.HOUR_PRICE / 4500)
    assert round(be) == 899
    year = np.full(8760, 1e6 / 8760)
    out = sc.cost_compare(year, 4500, 0.94, 0.7, inv.HOUR_PRICE, 0.0024, one_time=6.05)
    assert out["instance_hours"] == 8760 and out["cheaper"] == "hosted"
    assert out["provisioned_break_even"] > 1e6
    assert any("always-on" in w for w in out["warnings"])


def test_check_end_to_end():
    rng = np.random.default_rng(1)
    s, h = inv.paired_outcomes(rng, 3000, 0.85, 0.85, 0.5)
    g = np.repeat(np.arange(1000), 3)
    out = sc.check(s, h, margin=0.03, groups=g, seen=(g % 10 == 0).astype(int), conf=s + rng.normal(0, 1, 3000),
                   route_share=0.1, boot=500)
    assert out["n"] == 3000 and out["n_groups"] == 1000
    assert out["verdict"] == "keeps accuracy within the margin"
    assert out["overlap"]["n_seen"] == 300
    assert out["routed"]["acc"] >= out["acc_small"]
    small_out = sc.check(s[:100], h[:100])
    assert small_out["verdict"].startswith("inconclusive")
    assert any("not evidence of parity" in w for w in small_out["warnings"])


@pytest.mark.parametrize("kw", [
    dict(small=[1, 0, 1], hosted=[1, 0]),
    dict(small=[1, 2, 0], hosted=[1, 0, 0]),
    dict(small=[], hosted=[]),
    dict(small=[1, 0, float("nan")], hosted=[1, 0, 1]),
    dict(small=["a", "b"], hosted=[1, 0]),
    dict(small=[1, 0, 1], hosted=[1, 0, 1], margin=0),
    dict(small=[1, 0, 1], hosted=[1, 0, 1], margin=1.5),
    dict(small=[1, 0, 1], hosted=[1, 0, 1], boot=10),
    dict(small=[1, 0, 1], hosted=[1, 0, 1], groups=[1, 1]),
    dict(small=[1, 0, 1], hosted=[1, 0, 1], groups=[1, 1, 1]),
    dict(small=[1, 0, 1], hosted=[1, 0, 1], seen=[1, 0]),
    dict(small=[1, 0, 1], hosted=[1, 0, 1], conf=[0.1, 0.2, 0.3]),
    dict(small=[1, 0, 1], hosted=[1, 0, 1], conf=[0.1, 0.2, 0.3], route_share=1.0),
])
def test_bad_input_check(kw):
    with pytest.raises(ValueError):
        sc.check(**kw)


@pytest.mark.parametrize("kw", [
    dict(hourly_items=[-1, 5]),
    dict(hourly_items=[0, 0]),
    dict(hourly_items=[1, 2], sat_per_hour=0),
    dict(hourly_items=[1, 2], feasible_frac=1.5),
    dict(hourly_items=[1, 2], fallback_share=1.0),
    dict(hourly_items=[1, 2], min_inst=-1),
])
def test_bad_input_cost(kw):
    base = dict(hourly_items=[10, 20], sat_per_hour=4500, feasible_frac=0.9, headroom=0.7, hour_price=0.7,
                hosted_per_item=0.0024)
    base.update(kw)
    with pytest.raises(ValueError):
        sc.cost_compare(**base)


def test_cli():
    rng = np.random.default_rng(2)
    s, h = inv.paired_outcomes(rng, 600, 0.82, 0.85, 0.5)
    with tempfile.TemporaryDirectory() as t:
        good = os.path.join(t, "r.csv")
        with open(good, "w") as fh:
            fh.write("small,hosted,group,seen\n")
            for i, (a, b) in enumerate(zip(s, h)):
                fh.write(f"{a},{b},g{i // 2},{int(i % 3 == 0)}\n")
        cost = os.path.join(t, "c.json")
        json.dump({"hourly_items": [100.0] * 24, "sat_per_hour": 4500, "feasible_frac": 0.9, "headroom": 0.7,
                   "hour_price": 0.7, "hosted_per_item": 0.0024}, open(cost, "w"))
        r = subprocess.run([sys.executable, "-B", sc.__file__, good, "--boot", "300",
                            "--cost", cost], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        out = json.loads(r.stdout)
        assert out["n"] == 600 and "overlap" in out and "cost" in out
        bad = os.path.join(t, "b.csv")
        with open(bad, "w") as fh:
            fh.write("small,hosted\n1,\n")
        r = subprocess.run([sys.executable, "-B", sc.__file__, bad],
                           capture_output=True, text=True)
        assert r.returncode == 2 and "Traceback" not in r.stderr
