"""swap_check 0.1.0 (prototype): should we swap the hosted model for our own tuned small model on this job?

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
"""
import csv
import json
import sys
from math import lgamma, log

import numpy as np

__version__ = "0.1.0"
Z = 1.959964

_MC = {}


# ---------- core statistics (identical to investigate.py) ----------
def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b and c (binomial, p = 1/2)."""
    b, c = int(b), int(c)
    if b < 0 or c < 0:
        raise ValueError("discordant counts must be non-negative")
    m = b + c
    if m == 0:
        return 1.0
    if m not in _MC:
        lp = np.array([lgamma(m + 1) - lgamma(k + 1) - lgamma(m - k + 1) - m * log(2) for k in range(m + 1)])
        _MC[m] = np.cumsum(np.exp(lp))
    k = min(b, c)
    return float(min(1.0, 2 * _MC[m][k]))


def paired_diff(small, hosted, z=Z):
    """Accuracy of the small model minus the hosted model on the same items, with a paired Wald interval.
    Returns (diff, lo, hi, n10, n01); n10 counts items only the small model got right, n01 the reverse."""
    small = np.asarray(small, dtype=np.int64)
    hosted = np.asarray(hosted, dtype=np.int64)
    n = small.size
    n10 = int(np.sum((small == 1) & (hosted == 0)))
    n01 = int(np.sum((small == 0) & (hosted == 1)))
    d = (n10 - n01) / n
    var = max(0.0, ((n10 + n01) - (n10 - n01) ** 2 / n)) / (n * n)
    h = z * np.sqrt(var)
    return d, d - h, d + h, n10, n01


def cluster_boot_ci(small, hosted, groups, boot, rng, z_level=0.95):
    """Percentile interval for the paired accuracy difference, resampling whole source groups."""
    small = np.asarray(small, dtype=float)
    hosted = np.asarray(hosted, dtype=float)
    groups = np.asarray(groups)
    _, g = np.unique(groups, return_inverse=True)
    G = g.max() + 1
    diff_sum = np.bincount(g, weights=small - hosted, minlength=G)
    cnt = np.bincount(g, minlength=G).astype(float)
    idx = rng.integers(0, G, size=(boot, G))
    est = diff_sum[idx].sum(axis=1) / cnt[idx].sum(axis=1)
    a = (1 - z_level) / 2
    return float(np.quantile(est, a)), float(np.quantile(est, 1 - a))


def route(small, hosted, conf, share):
    """System correctness when the `share` of items with the lowest small-model confidence go to the hosted
    model. Returns (system correctness, routed mask)."""
    small = np.asarray(small)
    hosted = np.asarray(hosted)
    conf = np.asarray(conf, dtype=float)
    k = int(round(share * small.size))
    routed = np.zeros(small.size, dtype=bool)
    if k > 0:
        routed[np.argsort(conf, kind="stable")[:k]] = True
    return np.where(routed, hosted, small), routed


def provisioned_cost(hourly_items, sat_per_hour, feasible_frac, headroom, hour_price, min_inst=1, max_inst=None):
    """Self-hosted serving cost for hourly item counts: each hour gets enough instances to serve its demand at
    `headroom` times the latency-feasible throughput (sat_per_hour * feasible_frac), rounded up and clamped to
    [min_inst, max_inst]. Returns (total cost, instance-hours, items above capacity)."""
    d = np.asarray(hourly_items, dtype=float)
    cap = sat_per_hour * feasible_frac * headroom
    inst = np.ceil(d / cap)
    inst = np.maximum(inst, min_inst)
    over = 0.0
    if max_inst is not None:
        over = float(np.maximum(0.0, d - np.minimum(inst, max_inst) * sat_per_hour * feasible_frac).sum())
        inst = np.minimum(inst, max_inst)
    return float(inst.sum() * hour_price), float(inst.sum()), over


def break_even(one_time, horizon_years, hosted_per_item, local_per_item):
    """Annual volume at which the one-time cost spread over the horizon equals the per-item saving (the simple
    per-item formula). None when local is not cheaper per item."""
    gap = hosted_per_item - local_per_item
    if gap <= 0:
        return None
    return one_time / horizon_years / gap


# ---------- validation ----------
def _binary(x, name):
    a = np.asarray(x)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty one-dimensional sequence")
    if a.dtype == bool:
        return a.astype(np.int64)
    try:
        f = a.astype(float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must hold 0/1 (or true/false) values")
    if not np.all(np.isfinite(f)) or not np.all((f == 0) | (f == 1)):
        raise ValueError(f"{name} must hold only 0 and 1")
    return f.astype(np.int64)


def _positive(v, name, allow_zero=False):
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number")
    if not np.isfinite(f) or f < 0 or (f == 0 and not allow_zero):
        raise ValueError(f"{name} must be {'non-negative' if allow_zero else 'positive'} and finite")
    return f


# ---------- the check ----------
def check(small, hosted, margin=0.03, groups=None, seen=None, conf=None, route_share=None, boot=2000, seed=0):
    """Paired accuracy check of a small model against a hosted model on the same items.

    small, hosted: 0/1 per item (1 = right). margin: the largest accuracy loss you accept (0.03 = 3 points).
    groups: source id per item (optional). seen: 1 if the item's source also fed training (optional).
    conf: the small model's confidence per item and route_share: share of items to send to the hosted model
    (both optional, together). Returns a dict with diff, interval, verdict, overlap, routed and warnings."""
    s = _binary(small, "small")
    h = _binary(hosted, "hosted")
    if s.size != h.size:
        raise ValueError("small and hosted must have one entry per item, same length")
    margin = _positive(margin, "margin")
    if margin >= 1:
        raise ValueError("margin is a share of items, below 1 (0.03 means 3 points)")
    if isinstance(boot, bool) or int(boot) != boot or boot < 200:
        raise ValueError("boot must be a whole number of at least 200")
    boot = int(boot)
    rng = np.random.default_rng(seed)
    n = s.size
    warnings = []
    d, lo, hi, n10, n01 = paired_diff(s, h)
    out = {"n": n, "acc_small": float(s.mean()), "acc_hosted": float(h.mean()), "diff": d,
           "paired_interval": [lo, hi], "only_small_right": n10, "only_hosted_right": n01,
           "mcnemar_p": mcnemar_exact(n10, n01), "margin": margin}
    interval = (lo, hi)
    g = None
    if groups is not None:
        g = np.asarray(groups)
        if g.ndim != 1 or g.size != n:
            raise ValueError("groups must have one entry per item")
        if np.unique(g).size < 2:
            raise ValueError("groups must name at least two source groups")
        interval = cluster_boot_ci(s, h, g, boot, rng)
        out["group_interval"] = list(interval)
        out["n_groups"] = int(np.unique(g).size)
    out["interval"] = list(interval)
    if interval[0] > -margin:
        out["verdict"] = "keeps accuracy within the margin"
    elif interval[1] < -margin:
        out["verdict"] = "loses more than the margin"
    else:
        out["verdict"] = "inconclusive: the interval straddles the margin; collect more items"
    if out["mcnemar_p"] > 0.05 and interval[0] <= -margin:
        warnings.append("no significant difference, but the interval does not rule out a loss larger than the "
                        "margin: this is not evidence of parity")
    if n < 500:
        warnings.append(f"only {n} items: in the case study a truly equal model passed a 3-point margin in at "
                        "most about a quarter of checks of 100 items")
    if seen is not None:
        k = _binary(seen, "seen").astype(bool)
        if k.size != n:
            raise ValueError("seen must have one entry per item")
        ov = {"seen_share": float(k.mean()), "n_seen": int(k.sum()), "n_unseen": int((~k).sum())}
        for lab, m in (("seen", k), ("unseen", ~k)):
            if m.sum() >= 10:
                dd = float(s[m].mean() - h[m].mean())
                ci = cluster_boot_ci(s[m], h[m], g[m], boot, rng) if g is not None else paired_diff(s[m], h[m])[1:3]
                ov[f"diff_{lab}"] = dd
                ov[f"interval_{lab}"] = [float(ci[0]), float(ci[1])]
        out["overlap"] = ov
        if ov["seen_share"] > 0.5:
            warnings.append(f"{ov['seen_share']:.0%} of test items come from sources that also fed training: the "
                            "overall difference can overstate the small model; build a test set from sources it "
                            "never saw")
        if ov["n_unseen"] < 500:
            warnings.append(f"only {ov['n_unseen']} items come from unseen sources: too few to judge the swap on "
                            "their own")
        if "interval_seen" in ov and "interval_unseen" in ov:
            warnings.append("a seen-versus-unseen gap that is not significant does not show the overlap is "
                            "harmless: in the case study this comparison missed about half or more of real memorisation "
                            "boosts")
    if conf is not None or route_share is not None:
        if conf is None or route_share is None:
            raise ValueError("routing needs both conf and route_share")
        c = np.asarray(conf, dtype=float)
        if c.ndim != 1 or c.size != n or not np.all(np.isfinite(c)):
            raise ValueError("conf must hold one finite number per item")
        r = _positive(route_share, "route_share", allow_zero=True)
        if r >= 1:
            raise ValueError("route_share must be below 1")
        sysc, routed = route(s, h, c, r)
        rd = paired_diff(sysc, h)
        rint = cluster_boot_ci(sysc, h, g, boot, rng) if g is not None else rd[1:3]
        out["routed"] = {"share": float(routed.mean()), "acc": float(sysc.mean()), "diff": rd[0],
                         "interval": [float(rint[0]), float(rint[1])], "keeps": bool(rint[0] > -margin)}
        warnings.append("the routed result sets its threshold on these same items; confirm it on fresh items")
    out["warnings"] = warnings
    return out


def cost_compare(hourly_items, sat_per_hour, feasible_frac, headroom, hour_price, hosted_per_item, one_time=0.0,
                 horizon_years=3.0, fallback_share=0.0, min_inst=1, max_inst=None):
    """Annual cost of the hosted route and of self-hosting for one year of hourly item counts (8,760 entries for
    a year; any length is scaled to a year). Returns costs, per-item costs, utilisation, the simple per-item
    break-even and the provisioned break-even volume (scaling the same hourly profile)."""
    d = np.asarray(hourly_items, dtype=float)
    if d.ndim != 1 or d.size == 0 or not np.all(np.isfinite(d)) or np.any(d < 0) or d.sum() <= 0:
        raise ValueError("hourly_items must be non-negative finite counts with a positive total")
    sat = _positive(sat_per_hour, "sat_per_hour")
    fe = _positive(feasible_frac, "feasible_frac")
    hr = _positive(headroom, "headroom")
    if fe > 1 or hr > 1:
        raise ValueError("feasible_frac and headroom are shares, at most 1")
    hp = _positive(hour_price, "hour_price")
    ho = _positive(hosted_per_item, "hosted_per_item")
    ot = _positive(one_time, "one_time", allow_zero=True)
    hz = _positive(horizon_years, "horizon_years")
    fb = _positive(fallback_share, "fallback_share", allow_zero=True)
    if fb >= 1:
        raise ValueError("fallback_share must be below 1")
    if isinstance(min_inst, bool) or int(min_inst) != min_inst or min_inst < 0:
        raise ValueError("min_inst must be a whole number, 0 or more")
    year = 8760.0 / d.size

    def local(scale):
        c, ih, over = provisioned_cost(d * scale, sat, fe, hr, hp, min_inst=min_inst, max_inst=max_inst)
        V = d.sum() * scale * year
        return c * year + ot / hz + fb * V * ho, ih * year, over * year, V

    lc, ih, over, V = local(1.0)
    hc = ho * V
    out = {"annual_items": V, "hosted_annual": hc, "local_annual": lc, "hosted_per_item": ho,
           "local_per_item": lc / V, "instance_hours": ih, "utilisation": V / (ih * sat) if ih else 0.0,
           "items_over_capacity": over, "cheaper": "local" if lc < hc else "hosted",
           "simple_break_even": break_even(ot, hz, ho, hp / sat)}
    f = lambda sc: local(sc)[0] - ho * local(sc)[3]
    lo, hi = 1e-6, 1e6
    if f(hi) > 0:
        out["provisioned_break_even"] = None
    else:
        for _ in range(80):
            mid = np.sqrt(lo * hi)
            if f(mid) > 0:
                lo = mid
            else:
                hi = mid
        out["provisioned_break_even"] = d.sum() * hi * year
    w = []
    if out["simple_break_even"] is not None and out["provisioned_break_even"] is not None and \
            out["provisioned_break_even"] > 3 * out["simple_break_even"]:
        w.append("the per-item formula assumes the GPU is paid only while it serves; with dedicated, always-on "
                 "capacity the break-even volume is far higher")
    if out["utilisation"] < 0.2:
        w.append(f"instances are busy {out['utilisation']:.0%} of their latency-feasible capacity; the hourly "
                 "price, not the per-item price, decides the cost")
    if over > 0:
        w.append("some hours exceed the largest allowed fleet; those items would miss the latency target")
    if fe == 1:
        w.append("feasible_frac 1 uses saturation throughput, where requests can miss the latency target; "
                 "measure throughput at a load that meets it")
    out["warnings"] = w
    return out


# ---------- command line ----------
def _read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError("the CSV has no rows")
    cols = rows[0].keys()
    for need in ("small", "hosted"):
        if need not in cols:
            raise ValueError(f"the CSV needs a '{need}' column")
    def col(name, conv):
        if name not in cols:
            return None
        vals = []
        for i, r in enumerate(rows, 2):
            v = (r.get(name) or "").strip()
            if v == "":
                raise ValueError(f"empty '{name}' value on line {i}")
            try:
                vals.append(conv(v))
            except ValueError:
                raise ValueError(f"bad '{name}' value on line {i}: {v!r}")
        return vals
    tf = lambda v: {"true": 1, "false": 0}.get(v.lower(), None) if v.lower() in ("true", "false") else float(v)
    return {"small": col("small", tf), "hosted": col("hosted", tf), "groups": col("group", str),
            "seen": col("seen", tf), "conf": col("conf", float)}


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description="Paired accuracy and cost check before swapping a hosted model "
                                            "for a tuned small model.")
    p.add_argument("csv")
    p.add_argument("--margin", type=float, default=0.03)
    p.add_argument("--route", type=float, default=None, help="share of least confident items to route")
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cost", default=None, help="JSON file with cost_compare arguments")
    a = p.parse_args(argv)
    try:
        d = _read_csv(a.csv)
        out = check(d["small"], d["hosted"], margin=a.margin, groups=d["groups"], seen=d["seen"],
                    conf=d["conf"] if a.route is not None else None, route_share=a.route, boot=a.boot,
                    seed=a.seed)
        if a.cost:
            with open(a.cost, encoding="utf-8") as fh:
                out["cost"] = cost_compare(**json.load(fh))
    except (ValueError, OSError, TypeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
