"""Active synthesis: our own investigation of one candidate, bounded at four rounds.

SLM Fine-Tuning, issue 32 (2026-12-20), theme "adapt-or-prompt" (on narrow fixed-format jobs, a small model
trained on cleaned real examples matches or beats a hosted model at a fraction of the per-item cost; open-ended
work stays with big models). Our own simulations, not peer reviewed, not evidence for the theme's grade.

Opening question: before a team swaps a hosted model for its own tuned small model on a narrow job, can one
check built from the theme's papers (a paired comparison of the two models on the same held-out items with an
equivalence margin, a split of the test items by whether their source also fed training, and a serving cost
model with a latency-feasible throughput, provisioned capacity and fallback calls) tell whether the swap keeps
accuracy and saves money, and when does each part mislead? We set no expected answer. Each round's question was
chosen after reading the previous round's result, and every round is reported.

Run everything:   python investigate.py
Run one round:    python investigate.py R2
Faster, rougher:  python investigate.py --scale 0.25      (numpy only; also runs in the browser)

paired_diff(), mcnemar_exact(), cluster_boot_ci(), provisioned_cost() and break_even() are the functions the
tool swap_check.py packages; the tests check that the tool reproduces them exactly.
"""
import json, sys, time, hashlib
from math import lgamma, exp, log
import numpy as np

SEED, SCALE = 20261220, 1.0
Z = 1.959964


def reps(n):
    return max(50, int(n * SCALE))


def wilson_ci(k, n, z=Z):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 6), round(min(1.0, c + h), 6)]


# ---------- the shared functions (packaged by the tool) ----------
_MC = {}


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b and c (binomial, p = 1/2)."""
    b, c = int(b), int(c)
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
    small, hosted: 0/1 arrays, one entry per item. Returns (diff, lo, hi, n10, n01) where n10 counts items only
    the small model got right and n01 items only the hosted model got right."""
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
    """Percentile interval for the paired accuracy difference, resampling whole source groups (clusters)."""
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


def provisioned_cost(hourly_items, sat_per_hour, feasible_frac, headroom, hour_price, min_inst=1, max_inst=None):
    """Self-hosted serving cost for a series of hourly item counts: each hour gets enough instances to serve its
    demand at `headroom` times the latency-feasible throughput (sat_per_hour * feasible_frac), rounded up,
    clamped to [min_inst, max_inst]. Returns (total cost, instance-hours, items that exceeded capacity)."""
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
    """Annual volume at which the one-time build cost, spread over the horizon, equals the per-item saving
    (the formula of the radiology study's cost model). None when local is not cheaper per item."""
    gap = hosted_per_item - local_per_item
    if gap <= 0:
        return None
    return one_time / horizon_years / gap


# ---------- simulation helpers ----------
def paired_outcomes(rng, n, p_small, p_hosted, share):
    """Per-item correctness of two models with the given accuracies. With probability `share` an item is a
    shared-difficulty item (both outcomes driven by one uniform draw), otherwise the outcomes are independent.
    Marginal accuracies are exact; `share` sets how often the models fail together."""
    u = rng.random(n)
    tied = rng.random(n) < share
    us = np.where(tied, u, rng.random(n))
    uh = np.where(tied, u, rng.random(n))
    return (us < p_small).astype(np.int64), (uh < p_hosted).astype(np.int64)


# ---------- round 1 ----------
def R1(rng):
    """Does 'no significant difference' on a held-out set mean the small model keeps accuracy?"""
    P_H, MARGIN = 0.85, 0.03
    R = reps(2000)
    out = {"reps": R, "p_hosted": P_H, "margin": MARGIN, "indist": {}, "noninf": {}, "cover": {},
           "cover_ci95": {}, "indist_ci95": {}, "noninf_ci95": {}, "mean_discordant": {}}
    for gap in (0.0, 0.02, 0.05):
        for share in (0.3, 0.7):
            for n in (100, 500, 2000):
                name = f"gap{int(round(gap * 100))}_s{int(share * 10)}_n{n}"
                ind = ni = cov = 0
                disc = 0
                for _ in range(R):
                    s, h = paired_outcomes(rng, n, P_H - gap, P_H, share)
                    d, lo, hi, n10, n01 = paired_diff(s, h)
                    p = mcnemar_exact(n10, n01)
                    ind += p > 0.05
                    ni += lo > -MARGIN
                    cov += lo <= -gap <= hi
                    disc += n10 + n01
                out["indist"][name] = round(ind / R, 6)
                out["noninf"][name] = round(ni / R, 6)
                out["cover"][name] = round(cov / R, 6)
                out["indist_ci95"][name] = wilson_ci(ind, R)
                out["noninf_ci95"][name] = wilson_ci(ni, R)
                out["cover_ci95"][name] = wilson_ci(cov, R)
                out["mean_discordant"][name] = round(disc / R, 3)
    return out


# ---------- round 2 ----------
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def grouped_items(rng, n_items, mean_size, overlap_share, boost, L_s, L_h, tau, tau_d):
    """Test items drawn from source groups (for example one review or one customer). Group sizes are 1 plus a
    Poisson draw. Each group has an effect shared by both models (tau) and one only the small model has
    (tau_d). A group is 'seen' (its source also fed training) with probability overlap_share; the small
    model gets `boost` on the logit scale on seen groups. Returns small, hosted, group id, seen flag."""
    sizes = []
    tot = 0
    while tot < n_items:
        s = 1 + rng.poisson(mean_size - 1)
        sizes.append(s)
        tot += s
    sizes = np.array(sizes)
    sizes[-1] -= tot - n_items
    sizes = sizes[sizes > 0]
    G = sizes.size
    g = np.repeat(np.arange(G), sizes)
    a = rng.normal(0, tau, G)[g]
    b = rng.normal(0, tau_d, G)[g]
    seen = (rng.random(G) < overlap_share)[g]
    ps = sigmoid(L_s + a + b + boost * seen)
    ph = sigmoid(L_h + a)
    small = (rng.random(n_items) < ps).astype(np.int64)
    hosted = (rng.random(n_items) < ph).astype(np.int64)
    return small, hosted, g, seen


def R2(rng):
    """Does a test set whose sources also fed training overstate the small model, and can a split by
    overlap or a source-separated test set recover the truth with an honest interval?"""
    L_H = 1.7346  # logit of 0.85
    L_S = L_H - 0.15
    TAU, TAU_D, N = 1.0, 0.6, 2000
    R, B = reps(400), 400
    # truth: accuracy difference on new sources (no overlap), from a large population
    s, h, _, _ = grouped_items(rng, max(200000, int(400000 * SCALE)), 2.2, 0.0, 0.0, L_S, L_H, TAU, TAU_D)
    truth = float(s.mean() - h.mean())
    out = {"reps": R, "boot": B, "n_items": N, "truth_new_sources": round(truth, 6),
           "acc_hosted_truth": round(float(h.mean()), 6), "bias": {}, "cover_wald": {}, "cover_cluster": {},
           "cover_wald_ci95": {}, "cover_cluster_ci95": {}, "clean_bias": {}, "clean_n": {}, "clean_width": {},
           "all_width": {}, "split_flag": {}, "mean_est": {}, "clean_cover_cluster": {}}
    for size in (2.2, 8.0):
        for ov in (0.946, 0.0):
            for boost in (0.0, 0.5, 1.0):
                if ov == 0.0 and boost > 0:
                    continue
                name = f"m{int(size)}_ov{int(round(ov * 100))}_b{int(boost * 10)}"
                est, cw, cc, cbias, cn, cwid, awid, flag, ccc = [], 0, 0, [], [], [], [], 0, 0
                for _ in range(R):
                    s, h, g, seen = grouped_items(rng, N, size, ov, boost, L_S, L_H, TAU, TAU_D)
                    d, lo, hi, _, _ = paired_diff(s, h)
                    est.append(d)
                    cw += lo <= truth <= hi
                    clo, chi = cluster_boot_ci(s, h, g, B, rng)
                    cc += clo <= truth <= chi
                    awid.append(chi - clo)
                    if ov > 0:
                        k = ~seen
                        cn.append(int(k.sum()))
                        if k.sum() >= 10 and (~k).sum() >= 10:
                            dc = s[k].mean() - h[k].mean()
                            cbias.append(dc - truth)
                            qlo, qhi = cluster_boot_ci(s[k], h[k], g[k], B, rng)
                            cwid.append(qhi - qlo)
                            ccc += qlo <= truth <= qhi
                            # flag: the seen-minus-clean gap's cluster interval excludes zero
                            ds = s[~k].astype(float) - h[~k]
                            dk = s[k].astype(float) - h[k]
                            gs, gk = g[~k], g[k]
                            _, gsi = np.unique(gs, return_inverse=True)
                            _, gki = np.unique(gk, return_inverse=True)
                            Ss = np.bincount(gsi, weights=ds); Cs = np.bincount(gsi).astype(float)
                            Sk = np.bincount(gki, weights=dk); Ck = np.bincount(gki).astype(float)
                            i1 = rng.integers(0, Ss.size, size=(B, Ss.size))
                            i2 = rng.integers(0, Sk.size, size=(B, Sk.size))
                            gap = Ss[i1].sum(1) / Cs[i1].sum(1) - Sk[i2].sum(1) / Ck[i2].sum(1)
                            flag += np.quantile(gap, 0.025) > 0 or np.quantile(gap, 0.975) < 0
                est = np.array(est)
                out["mean_est"][name] = round(float(est.mean()), 6)
                out["bias"][name] = round(float(est.mean() - truth), 6)
                out["cover_wald"][name] = round(cw / R, 6)
                out["cover_cluster"][name] = round(cc / R, 6)
                out["cover_wald_ci95"][name] = wilson_ci(cw, R)
                out["cover_cluster_ci95"][name] = wilson_ci(cc, R)
                out["all_width"][name] = round(float(np.mean(awid)), 6)
                if ov > 0:
                    out["clean_n"][name] = round(float(np.mean(cn)), 2)
                    out["clean_bias"][name] = round(float(np.mean(cbias)), 6)
                    out["clean_width"][name] = round(float(np.mean(cwid)), 6)
                    out["clean_cover_cluster"][name] = round(ccc / max(1, len(cbias)), 6)
                    out["split_flag"][name] = round(flag / max(1, len(cbias)), 6)
    return out


# ---------- round 3 ----------
HOSTED_STD, HOSTED_BATCH = 0.0024, 0.0012     # hosted price per item, standard and batch (radiology study)
LIST_PRICE, LIFE_YEARS = 8000.0, 3.0         # one GPU's list price and life (radiology study)
POWER_HOUR = 0.35 * 0.12                      # power per GPU-hour: 0.35 kW at $0.12 per kWh
# Rental-style rate: the radiology study amortises the list price over 3 years at 4,000 hours a year and adds
# power. Rounds 3 and 4 charge it for every instance-hour, so it acts as an hourly rental price.
HOUR_PRICE = LIST_PRICE / (LIFE_YEARS * 4000) + POWER_HOUR
SAT = 4500.0                                  # items per hour at saturation (radiology study's estimate)
ONE_TIME, HORIZON = 6.05, 3.0                 # labelling plus one tuning run; years


def demand_weights(rng):
    """Hourly share of a year's items: a business-day profile peaking mid-afternoon, weekends at 40%,
    and a log-normal day-to-day factor (sd 0.3). Sums to 1. Also returns one uniform per hour, used to round
    expected counts to whole items (so quiet hours can have no items) with common random numbers."""
    h = np.arange(24)
    prof = 0.2 + np.exp(-((h - 14) / 4.0) ** 2)
    days = 365
    wd = np.where(np.arange(days) % 7 < 5, 1.0, 0.4)
    day = wd * np.exp(rng.normal(0, 0.3, days))
    w = (day[:, None] * prof[None, :]).ravel()
    return w / w.sum(), rng.random(w.size)


def local_annual(V, wu, rng_or_none, feasible, headroom, min_inst, fallback, hosted, owned=False):
    """Annual local cost at volume V. Rented (default): HOUR_PRICE for every instance-hour. Owned: enough GPUs
    bought for the busiest hour, each costing LIST_PRICE / LIFE_YEARS a year, plus POWER_HOUR per hour on."""
    w, u = wu
    hourly = np.floor(V * w + u)
    if owned:
        power, inst_h, _ = provisioned_cost(hourly, SAT, feasible, headroom, POWER_HOUR, min_inst=min_inst)
        n_gpu = max(1.0, float(np.ceil(hourly.max() / (SAT * feasible * headroom))))
        cost = n_gpu * LIST_PRICE / LIFE_YEARS + power
    else:
        cost, inst_h, _ = provisioned_cost(hourly, SAT, feasible, headroom, HOUR_PRICE, min_inst=min_inst)
    return cost + ONE_TIME / HORIZON + fallback * V * hosted, inst_h


def be_volume(w, feasible, headroom, min_inst, fallback, hosted, owned=False):
    """Smallest annual volume at which the provisioned local route costs no more than the hosted route
    (bisection on a log scale between 1e2 and 1e10 items); None if local never wins in that range."""
    f = lambda V: local_annual(V, w, None, feasible, headroom, min_inst, fallback, hosted, owned)[0] - hosted * V
    lo, hi = 1e2, 1e10
    if f(hi) > 0:
        return None
    if f(lo) <= 0:
        return lo
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return hi


def R3(rng):
    """How far does the break-even volume move between the per-item formula and a provisioned model with
    latency-feasible throughput, headroom, an always-on instance and fallback calls? Scenarios without
    'owned' rent GPUs at HOUR_PRICE per instance-hour; 'owned' scenarios buy them (added after independent
    review 1)."""
    P = reps(200)
    naive_local = HOUR_PRICE / SAT
    out = {"paths": P, "hour_price": round(HOUR_PRICE, 6), "naive_local_per_item": round(naive_local, 8),
           "naive_ratio_std": round(HOSTED_STD / naive_local, 3),
           "naive_be_std": round(break_even(ONE_TIME, HORIZON, HOSTED_STD, naive_local), 1),
           "naive_be_batch": round(break_even(ONE_TIME, HORIZON, HOSTED_BATCH, naive_local), 1),
           "always_on_floor_per_year": round(HOUR_PRICE * 8760, 2),
           "owned_floor_per_year": round(LIST_PRICE / LIFE_YEARS + POWER_HOUR * 8760, 2),
           "be_median": {}, "be_p05": {}, "be_p95": {}, "never": {}, "per_item_1m": {}, "ratio_1m": {},
           "per_item_100k": {}, "ratio_100k": {}, "util_1m": {},
           "per_item_100m": {}, "ratio_100m": {}, "util_100m": {}}
    scen = {
        "short_on": (0.94, 0.7, 1, 0.0, HOSTED_STD),
        "long_on": (0.35, 0.7, 1, 0.0, HOSTED_STD),
        "short_zero": (0.94, 0.7, 0, 0.0, HOSTED_STD),
        "long_zero": (0.35, 0.7, 0, 0.0, HOSTED_STD),
        "short_on_fb5": (0.94, 0.7, 1, 0.05, HOSTED_STD),
        "short_on_fb20": (0.94, 0.7, 1, 0.20, HOSTED_STD),
        "short_on_batch": (0.94, 0.7, 1, 0.0, HOSTED_BATCH),
        "long_zero_batch": (0.35, 0.7, 0, 0.0, HOSTED_BATCH),
        # owned GPUs: bought for the busiest hour, one always on, list price over 3 years plus power
        "short_owned": (0.94, 0.7, 1, 0.0, HOSTED_STD, True),
        "long_owned": (0.35, 0.7, 1, 0.0, HOSTED_STD, True),
        "short_owned_fb20": (0.94, 0.7, 1, 0.20, HOSTED_STD, True),
        "short_owned_batch": (0.94, 0.7, 1, 0.0, HOSTED_BATCH, True),
    }
    paths = [demand_weights(rng) for _ in range(P)]
    for name, sc_ in scen.items():
        fe, hr, mi, fb, ho = sc_[:5]
        ow = len(sc_) > 5 and sc_[5]
        bes, never, pi1, pi100, ut, pi9, ut9 = [], 0, [], [], [], [], []
        for w in paths:
            b = be_volume(w, fe, hr, mi, fb, ho, ow)
            if b is None:
                never += 1
            else:
                bes.append(b)
            c1, ih = local_annual(1e6, w, None, fe, hr, mi, fb, ho, ow)
            c100, _ = local_annual(1e5, w, None, fe, hr, mi, fb, ho, ow)
            pi1.append(c1 / 1e6)
            pi100.append(c100 / 1e5)
            ut.append(1e6 / (ih * SAT))
            c9, ih9 = local_annual(1e8, w, None, fe, hr, mi, fb, ho, ow)
            pi9.append(c9 / 1e8)
            ut9.append(1e8 / (ih9 * SAT))
        out["never"][name] = round(never / P, 6)
        if bes:
            out["be_median"][name] = round(float(np.median(bes)), 1)
            out["be_p05"][name] = round(float(np.quantile(bes, 0.05)), 1)
            out["be_p95"][name] = round(float(np.quantile(bes, 0.95)), 1)
        out["per_item_1m"][name] = round(float(np.mean(pi1)), 8)
        out["ratio_1m"][name] = round(float(ho / np.mean(pi1)), 4)
        out["per_item_100k"][name] = round(float(np.mean(pi100)), 8)
        out["ratio_100k"][name] = round(float(ho / np.mean(pi100)), 4)
        out["util_1m"][name] = round(float(np.mean(ut)), 6)
        out["per_item_100m"][name] = round(float(np.mean(pi9)), 8)
        out["ratio_100m"][name] = round(float(ho / np.mean(pi9)), 4)
        out["util_100m"][name] = round(float(np.mean(ut9)), 6)
    return out


# ---------- round 4 ----------
def route(small, hosted, conf, share):
    """System answers when the `share` of items with the lowest small-model confidence go to the hosted model.
    Returns the system's per-item correctness and the routed mask."""
    small = np.asarray(small)
    hosted = np.asarray(hosted)
    conf = np.asarray(conf, dtype=float)
    k = int(round(share * small.size))
    routed = np.zeros(small.size, dtype=bool)
    if k > 0:
        routed[np.argsort(conf, kind="stable")[:k]] = True
    return np.where(routed, hosted, small), routed


def R4(rng):
    """Can sending the small model's least confident items to the hosted model close a 3-point gap, how
    often does a 2,000-item check then pass a 3-point margin, and what does the routed share do to the
    break-even volume?"""
    P_H, GAP, MARGIN, N = 0.85, 0.03, 0.03, 2000
    R = reps(1000)
    wu = demand_weights(rng)
    out = {"reps": R, "n_items": N, "gap": GAP, "margin": MARGIN, "truth_diff": {}, "noninf": {},
           "noninf_ci95": {}, "be": {}, "be_none": round(be_volume(wu, 0.94, 0.7, 1, 0.0, HOSTED_STD), 1),
           "auroc": {}}
    for share_corr in (0.3, 0.7):
        for sd in (0.6, 1.2):
            # truth on a large population
            NP = max(100000, int(400000 * SCALE))
            s, h = paired_outcomes(rng, NP, P_H - GAP, P_H, share_corr)
            conf = s + rng.normal(0, sd, NP)
            pos, neg = conf[s == 1], conf[s == 0]
            sub = rng.integers(0, min(pos.size, neg.size), size=(2, 20000))
            out["auroc"][f"sd{int(sd * 10)}"] = round(float(np.mean(pos[sub[0]] > neg[sub[1]])), 4)
            for r in (0.0, 0.05, 0.1, 0.2):
                name = f"s{int(share_corr * 10)}_sd{int(sd * 10)}_r{int(round(r * 100))}"
                sysc, _ = route(s, h, conf, r)
                out["truth_diff"][name] = round(float(sysc.mean() - h.mean()), 6)
                ok = 0
                for _ in range(R):
                    a, b = paired_outcomes(rng, N, P_H - GAP, P_H, share_corr)
                    c = a + rng.normal(0, sd, N)
                    sc, _ = route(a, b, c, r)
                    ok += paired_diff(sc, b)[1] > -MARGIN
                out["noninf"][name] = round(ok / R, 6)
                out["noninf_ci95"][name] = wilson_ci(ok, R)
    for r in (0.05, 0.1, 0.2):
        out["be"][f"r{int(round(r * 100))}"] = round(be_volume(wu, 0.94, 0.7, 1, r, HOSTED_STD), 1)
    return out


ROUNDS = {k: v for k, v in globals().items() if k in ("R1", "R2", "R3", "R4")}


def main(args):
    global SCALE
    if "--scale" in args:
        i = args.index("--scale")
        SCALE = float(args[i + 1])
        args = args[:i] + args[i + 2:]
    which = args or sorted(ROUNDS)
    code = open(__file__, encoding="utf-8").read()
    res = {}
    t0 = time.time()
    for r in which:
        rng = np.random.default_rng([SEED, int(r[1:])])
        res[r] = ROUNDS[r](rng)
    out = {"seed": SEED, "scale": SCALE, "code_sha256": hashlib.sha256(code.encode()).hexdigest(),
           "runtime_seconds": round(time.time() - t0, 1), "results": res}
    print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    main(sys.argv[1:])
