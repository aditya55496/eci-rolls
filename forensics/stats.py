"""Statistics for the S28 forensic checks (plan P2.2 / P2.3). Pure Python, no new dependencies.

bh and poisson_sf are CC1's (deep_analysis), reused by import as the brief asks.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from deep_analysis import bh, poisson_sf  # noqa: E402,F401  (re-exported)


def binom_sf(k, n, p):
    """Exact P(X >= k) for X ~ Binomial(n, p), summed in log space from k upwards (booth/AC sizes: n <= ~250k)."""
    if k <= 0:
        return 1.0
    if k > n or p <= 0:
        return 0.0
    if p >= 1:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    total = 0.0
    for i in range(k, n + 1):
        t = math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * lp + (n - i) * lq)
        total += t
        if i > n * p and t < total * 1e-17:
            break
    return min(1.0, total)


def wilson(k, n, z=1.96):
    """Wilson 95 % interval for a precision of k matches out of n (plan P2.8)."""
    if n == 0:
        return (0.0, 1.0)
    ph = k / n
    den = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / den
    h = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def _median(xs):
    s = sorted(xs)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2


def robust_z(x, xs):
    """(x - median) / (1.4826 MAD) over the family xs; if MAD = 0, (x - median) / (1.2533 MeanAD); if both are 0,
    None (NA: plan P2.2, AG2-P-02)."""
    med = _median(xs)
    dev = [abs(v - med) for v in xs]
    mad = _median(dev)
    if mad > 0:
        return (x - med) / (1.4826 * mad)
    mean_ad = sum(dev) / len(dev)
    if mean_ad > 0:
        return (x - med) / (1.2533 * mean_ad)
    return None


def flag(count, n, baseline, q, rz, min_count, ratio, q_max=0.01, z_min=3.5):
    """Plan P2.3: q < 0.01 AND robust z >= 3.5 (skipped when NA) AND count >= min_count AND rate >= ratio x baseline."""
    if n <= 0 or q >= q_max or count < min_count:
        return False
    if rz is not None and rz < z_min:
        return False
    return count / n >= ratio * baseline


def _lbeta(a, b):
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def betabinom_sf(k, n, p, rho):
    """P(X >= k) for a beta-binomial with mean p and intra-class correlation rho (household clustering). rho = 0 is
    the binomial."""
    if rho <= 1e-9:
        return binom_sf(k, n, p)
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    a, b = p * (1 - rho) / rho, (1 - p) * (1 - rho) / rho
    base = _lbeta(a, b)
    total = 0.0
    for i in range(k, n + 1):
        t = math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + _lbeta(i + a, n - i + b) - base)
        total += t
        if i > n * p and t < total * 1e-15:
            break
    return min(1.0, total)


TRIM = 0.025   # plan P2.2 v0.4: share of the most extreme units left out when estimating the family's null


def family_null(units, trim=TRIM):
    """(p0, rho) of a family of units [(count, n), ...]: drop the `trim` share of units farthest from the median rate,
    then p0 = pooled rate and rho = method-of-moments ICC on the rest (clipped at 0). Trimming keeps a few real
    clusters from inflating rho and hiding themselves (synthetic test, 2026-12-02)."""
    med = _median([c / n for c, n in units])
    keep = sorted(units, key=lambda u: abs(u[0] / u[1] - med))[:max(10, int(len(units) * (1 - trim)))]
    p0 = sum(c for c, _ in keep) / max(1, sum(n for _, n in keep))
    if p0 <= 0 or p0 >= 1:
        return p0, 0.0
    v = [((c - n * p0) ** 2 / (n * p0 * (1 - p0)) - 1) / (n - 1) for c, n in keep if n > 1]
    return p0, max(0.0, sum(v) / max(1, len(v)))


FamilyTest = __import__("collections").namedtuple("FamilyTest", "p0 rho rows")


def family_test(units, min_count=20, ratio=2, baseline=None, adjusted=True):
    """Plan P2.3 on one family of units [(count, n), ...]: beta-binomial p against the trimmed family null
    (adjusted=False: plain binomial, the 'unadjusted' variant), BH q, robust z, flag. Returns the null it used
    (p0, rho) and one (p, q, robust_z, flag) per unit, so every printed number is the one the flag used."""
    p0, rho = family_null(units)
    if baseline is not None:
        p0 = baseline
    if not adjusted:
        rho = 0.0
    rates = [c / n for c, n in units]
    ps = [betabinom_sf(c, n, p0, rho) for c, n in units]
    qs = bh(ps)
    out = []
    for (c, n), r, p, q in zip(units, rates, ps, qs):
        rz = robust_z(r, rates)
        out.append((p, q, rz, flag(c, n, p0, q=q, rz=rz, min_count=min_count, ratio=ratio)))
    return FamilyTest(p0, rho, out)


def flag_family(units, min_count, ratio, baseline=None, adjusted=True):
    """The flags of family_test (one boolean per unit)."""
    return [r[3] for r in family_test(units, min_count, ratio, baseline, adjusted).rows]


def flag_by_group(units, groups, min_count, ratio, adjusted=True):
    """flag_family run separately inside each group (e.g. the booths of one AC), so a high-rate region does not set
    the null for a low-rate one (AG2 condition on CC2-M-01). Returns booleans in the input order."""
    idx = {}
    for i, g in enumerate(groups):
        idx.setdefault(g, []).append(i)
    out = [False] * len(units)
    for members in idx.values():
        for i, f in zip(members, flag_family([units[i] for i in members], min_count, ratio, adjusted=adjusted)):
            out[i] = f
    return out
