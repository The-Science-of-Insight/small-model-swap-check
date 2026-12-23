# small-model-swap-check

[![CI](https://github.com/The-Science-of-Insight/small-model-swap-check/actions/workflows/ci.yml/badge.svg)](https://github.com/The-Science-of-Insight/small-model-swap-check/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/soi-small-model-swap-check.svg)](https://pypi.org/project/soi-small-model-swap-check/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/The-Science-of-Insight/small-model-swap-check/blob/main/LICENSE)
![Status](https://img.shields.io/badge/status-prototype%2C%20simulation--tested-orange)

**In simulation, small tests, source overlap and idle GPUs could mislead swaps.**

swap_check is a Python tool. Given each model's right-or-wrong results on the same held-out items, and optionally source groups, training overlap and confidence, it returns the accuracy difference with intervals, a margin verdict, overlap warnings and a routed system's accuracy, plus an annual cost comparison with break-even volume. Use it before replacing a hosted model. Tested only in simulation.

In its case study, and in the docstring below, this tool is called `swap_check`. Import it as `small_model_swap_check`.

A product of [The Science of Insight](https://github.com/The-Science-of-Insight). It came out of a published
Small-model fine-tuning case study (2026-12-20): [overview](https://insight.agenticstandardmodel.ai/slm/2026-12-20/case/) · [paper](https://insight.agenticstandardmodel.ai/slm/2026-12-20/case/paper/) ·
[software](https://insight.agenticstandardmodel.ai/slm/2026-12-20/case/software/) · [knowledge graph](https://insight.agenticstandardmodel.ai/slm/2026-12-20/case/graph/).

## Install

```bash
pip install soi-small-model-swap-check
```

numpy is the only dependency (pandas optional). Python 3.10 or newer.

## Use

```python
import small_model_swap_check
```

```bash
small-model-swap-check --help          # or: python -m small_model_swap_check --help
```

| Function |
|---|
| `mcnemar_exact(b, c)` |
| `paired_diff(small, hosted, z=Z)` |
| `cluster_boot_ci(small, hosted, groups, boot, rng, z_level=0.95)` |
| `route(small, hosted, conf, share)` |
| `provisioned_cost(hourly_items, sat_per_hour, feasible_frac, headroom, hour_price, min_inst=1, max_inst=None)` |
| `break_even(one_time, horizon_years, hosted_per_item, local_per_item)` |
| `check(small, hosted, margin=0.03, groups=None, seen=None, conf=None, route_share=None, boot=2000, seed=0)` |
| `cost_compare(hourly_items, sat_per_hour, feasible_frac, headroom, hour_price, hosted_per_item, one_time=0.0, horizon_years=3.0, fallback_share=0.0, min_inst=1, max_inst=None)` |

## Worked example

[docs/examples/walkthrough.ipynb](examples/walkthrough.ipynb) applies the tool to data outside its case study, step by step, with outputs.

## When to trust it

Every result from this tool is scoped to the case study's simulation. The docstring below, copied verbatim from the reviewed code, says when to trust it and when not to.

```text
swap_check 0.1.0 (prototype): should we swap the hosted model for our own tuned small model on this job?

A check for teams thinking of replacing a paid hosted model with a small model they tuned themselves, on a
narrow job with one right answer per item (a label, a field, a category). Give it, for the same held-out
items, whether each model was right, and optionally each item's source group (the document, customer or review
the item came from) and whether that source also fed the small model's training. Give it, optionally, your
serving numbers. It returns:

  * the accuracy difference (small minus hosted) with a paired 95% interval and an exact McNemar p-value,
    and with a 95% interval that resamples whole source groups when groups are given;
  * a non-inferiority verdict: the swap keeps accuracy within `margin` only if the interval's lower end is
    above minus the margin. "No significant difference" is reported but never used as the verdict;
  * the difference on items whose source fed training and on the rest, separately, with warnings;
  * the accuracy of a routed system that sends the small model's least confident items to the hosted model;
  * an annual cost comparison with capacity provisioned hour by hour at a latency-feasible throughput, an
    always-on minimum, one-time build costs and fallback calls, and the break-even annual volume, next to the
    simple per-item formula.

When to trust it. In the case study's simulations (SLM Fine-Tuning, 2026-12-20) the paired interval held about
95% coverage from 100 to 2,000 items, the non-inferiority verdict passed a model 5 points worse in under 1% of
checks, and the simple per-item formula reproduced the radiology study's break-even of about 900 items a year
(the provisioned model then shows what a dedicated GPU's hours add).

When not to trust it. (1) A small test set: with 100 items a truly equal model passed a 3-point margin in only
11% to 23% of checks, so expect "inconclusive" and collect more items. (2) Test items whose sources also fed
training: a memorisation boost turned a 3-point deficit into an apparent lead, and the remaining clean items
were too few to judge, so build a source-separated test set instead. The seen-versus-unseen comparison
flagged a real boost in only about a quarter to a half of checks. (3) The cost model is only as good as your
throughput figure: measure items per hour at a load that meets your latency target, not at saturation; when
one always-on instance serves a modest volume the hourly price, not the per-item price, decides the answer.
(4) Routing results depend on how well the small model's confidence separates its right and wrong answers, and
on setting the routing threshold on data other than the test items. Nothing here was tested on real models,
real traffic or real invoices.

Usage
    import swap_check as sc
    out = sc.check(small, hosted, margin=0.03, groups=source_ids, seen=source_in_training)
    print(out["verdict"], out["diff"], out["interval"], out["warnings"])

    cost = sc.cost_compare(hourly_items, sat_per_hour=4500, feasible_frac=0.9, headroom=0.7,
                           hour_price=0.71, hosted_per_item=0.0024, one_time=6.05, horizon_years=3,
                           fallback_share=0.05, min_inst=1)

    # command line: CSV with columns small, hosted and optionally group, seen, conf
    python swap_check.py results.csv --margin 0.03 [--route 0.1] [--cost cost.json]
```

## Tests

The tests re-run the case study's simulation and check every number matches the published results exactly
(same seed, same code hash), check the tool's functions agree with the investigation's, and check bad input is
refused. CI builds the wheel, installs it and tests the installed package on Python 3.10 to 3.13.

```bash
pip install -e ".[test]"
pytest                 # everything
pytest -m "not slow"   # skip the full simulation re-run
```

## Benchmarks

```bash
python benchmarks/bench.py
```

## Documentation

[https://the-science-of-insight.github.io/small-model-swap-check/](https://the-science-of-insight.github.io/small-model-swap-check/) (built from `docs/` with `mkdocs serve`).

## Releases

Tag `vX.Y.Z` matching the version in `pyproject.toml`; the release workflow tests the wheel and publishes it
to PyPI with trusted publishing.

## License

Apache 2.0. Copyright The Science of Insight.
