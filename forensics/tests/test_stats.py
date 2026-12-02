#!/usr/bin/env python3
"""Tests for forensics.stats (plain-python pattern of test_deep.py). Run: python3 forensics/tests/test_stats.py"""
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from forensics import stats as S  # noqa: E402

fails = []


def check(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def close(a, b, tol=1e-6):
    return abs(a - b) <= tol


check(close(S.binom_sf(5, 10, 0.5), 0.623046875, 1e-12), "binom_sf exact: P(X>=5 | 10, 0.5) = 638/1024")
check(close(S.binom_sf(0, 10, 0.3), 1.0) and S.binom_sf(11, 10, 0.3) == 0.0, "binom_sf edges: k<=0 is 1, k>n is 0")
from math import comb  # independent oracle: exact rational tail
oracle = sum(comb(1000, i) * 0.05 ** i * 0.95 ** (1000 - i) for i in range(60, 1001))
check(close(S.binom_sf(60, 1000, 0.05), oracle, 1e-9), f"binom_sf(60,1000,0.05) matches the comb() oracle {oracle:.6f}")
check(close(S.poisson_sf(5, 1.0), 0.0036599, 1e-6), "poisson_sf(5, 1.0)")
lo, hi = S.wilson(45, 50)
check(close(lo, 0.786, 1e-3) and close(hi, 0.957, 1e-3), f"wilson(45,50) = (0.786, 0.957) (got {lo:.4f}, {hi:.4f})")
check([round(x, 10) for x in S.bh([0.01, 0.04, 0.03])] == [0.03, 0.04, 0.04], "bh q-values keep input order")
check(close(S.robust_z(100, [1, 2, 3, 4, 100]), 97 / 1.4826, 1e-9), "robust_z = (x - median) / (1.4826 MAD)")
check(close(S.robust_z(5, [0, 0, 0, 0, 5]), 5 / 1.2533, 1e-9), "robust_z falls back to 1.2533 MeanAD when MAD = 0 (AG2-P-02)")
check(S.robust_z(0, [0, 0, 0, 0]) is None, "robust_z is None (NA) when MAD and MeanAD are both 0")
check(S.flag(30, 500, 0.02, q=0.001, rz=None, min_count=20, ratio=2) is True,
      "flag rule skips the robust-z criterion when it is NA")
check(S.flag(30, 500, 0.02, q=0.02, rz=5, min_count=20, ratio=2) is False, "flag needs q < 0.01")
check(S.flag(30, 500, 0.02, q=0.001, rz=3.0, min_count=20, ratio=2) is False, "flag needs robust z >= 3.5")
check(S.flag(15, 100, 0.02, q=0.001, rz=9, min_count=20, ratio=2) is False, "flag needs the minimum count")
check(S.flag(30, 500, 0.04, q=0.001, rz=9, min_count=20, ratio=2) is False, "flag needs rate >= ratio x baseline")


def sim(seed, units=2000, n=500, p=0.03, rho=0.01, planted=0, pp=0.15):
    """Booths with household clustering (beta-binomial, intra-class correlation rho); the first `planted` booths have a
    real effect (true rate pp)."""
    rnd = random.Random(seed)
    out = []
    for u in range(units):
        if u < planted:
            pi = pp
        elif rho > 0:
            pi = rnd.betavariate(p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho)
        else:
            pi = p
        out.append((sum(1 for _ in range(n) if rnd.random() < pi), n))
    return out


def flagged(units):
    return [i for i, f in enumerate(S.flag_family(units, min_count=20, ratio=2)) if f]


f = flagged(sim(7))
check(len(f) <= 5, f"overdispersed null (2000 clustered booths, no effect) gives <= 5 flags (got {len(f)})")
f = flagged(sim(7, rho=0))
check(len(f) <= 5, f"pure binomial null gives <= 5 flags (got {len(f)})")
f = flagged(sim(7, planted=10))
check(sum(i < 10 for i in f) >= 7 and sum(i >= 10 for i in f) <= 5,
      f"10 planted 5x booths under clustering: >= 7 caught, <= 5 false (got {sum(i < 10 for i in f)} / {sum(i >= 10 for i in f)})")
p0, rho = S.family_null(sim(3, rho=0.01))
check(0.006 <= rho <= 0.012 and abs(p0 - 0.03) < 0.003, f"family_null recovers p0 and rho on clean clustered data (got {p0:.4f}, {rho:.4f})")
check(abs(S.betabinom_sf(5, 10, 0.5, 0.0) - 0.623046875) < 1e-12, "betabinom_sf with rho = 0 equals the binomial tail")
check(S.betabinom_sf(60, 1000, 0.05, 0.01) > S.binom_sf(60, 1000, 0.05), "clustering fattens the tail (beta-binomial p > binomial p)")


# AG2's condition on CC2-M-01: a state-wide null mixes high-removal and low-removal ACs. 20 "plains" ACs (rate 30 %)
# and 20 "hill" ACs (rate 6 %), 100 booths each; one hill booth at 20 % (3.3x its AC, below the plains' rate).
rnd = random.Random(11)
units, groups = [], []
for ac in range(40):
    rate = 0.30 if ac < 20 else 0.06
    for b in range(100):
        r = 0.20 if (ac == 30 and b == 0) else rate
        units.append((sum(1 for _ in range(500) if rnd.random() < r), 500))
        groups.append(ac)
target = 30 * 100
state = S.flag_family(units, min_count=20, ratio=2)
within = S.flag_by_group(units, groups, min_count=20, ratio=2)
check(not state[target], "state-wide null misses a hill outlier hidden by plains booths (the problem AG2 named)")
check(within[target] and sum(within) <= 3, f"within-AC null catches it with few false flags (flags {sum(within)})")
check(S.family_null([(1, 10)] * 3 + [(9, 10)])[0] < 0.5, "trim drops the units farthest from the median by absolute distance")

ft = S.family_test(sim(7, planted=10))
check(len(ft.rows) == 2000 and ft.p0 > 0 and all(len(r) == 4 for r in ft.rows),
      "family_test returns the null it used and (p, q, robust z, flag) per unit")
check([r[3] for r in ft.rows] == S.flag_family(sim(7, planted=10), min_count=20, ratio=2),
      "flag_family is family_test's flags")

print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED'}")
raise SystemExit(1 if fails else 0)
