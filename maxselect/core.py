"""Exact finite-sample lab for max-selection bias in random forests.

Model (lab's own formalisation, inspired by arXiv:2612.38959; only the
abstract was read): a decision stump on n samples.  The response Y is
i.i.d. Bernoulli(1/2), independent of all features (null case).  There is
a block of c perfectly correlated (identical) binary features and m
independent binary features, every feature vector uniform on {0,1}^n.
The stump picks the feature with the largest Gini impurity decrease;
ties are broken uniformly unless stated otherwise.  MDI of the winner is
the winning decrease (shared equally among tied winners).

Key subtlety: candidate decreases are NOT independent across features,
because they share the same response Y.  Conditional on k = sum(Y),
however, the decreases of distinct features are i.i.d. (feature vectors
are independent given Y, and the conditional law of one decrease given
Y depends on Y only through k).  All exact computations therefore mix
over k ~ Binomial(n, 1/2) and use i.i.d.-draw formulas given k.
Everything is exact Fraction arithmetic except the Gaussian-score
Monte Carlo and the correction-factor bisection, which are floats.
"""

from collections import defaultdict
from fractions import Fraction
from math import comb, factorial, sqrt
import random
from functools import lru_cache


def gini_decrease(n, n1, k, k1):
    """Gini impurity decrease of a binary split.

    n samples, n1 in the right child, k positives total, k1 positives in
    the right child.  Decrease = 2 * w0 * w1 * (p1 - p0)^2.
    """
    if n1 == 0 or n1 == n:
        return Fraction(0)
    p1 = Fraction(k1, n1)
    p0 = Fraction(k - k1, n - n1)
    return 2 * Fraction(n1 * (n - n1), n * n) * (p1 - p0) ** 2


def decrease_pmf_given_k(n, k):
    """Exact pmf of one feature's Gini decrease given sum(Y) = k.

    The feature vector is uniform on {0,1}^n, independent of Y.
    """
    d = defaultdict(Fraction)
    for n1 in range(n + 1):
        lo = max(0, k - (n - n1))
        hi = min(n1, k)
        for k1 in range(lo, hi + 1):
            cnt = comb(k, k1) * comb(n - k, n1 - k1)
            d[gini_decrease(n, n1, k, k1)] += Fraction(cnt, 2 ** n)
    return dict(sorted(d.items()))


def _cdf(pmf):
    """List of (value, prob, prob_strictly_below)."""
    out = []
    f = Fraction(0)
    for v, q in pmf.items():
        out.append((v, q, f))
        f += q
    return out


def expected_max(pmf, draws):
    """E[max of `draws` i.i.d. draws from pmf], exact."""
    if draws == 0:
        return Fraction(0)
    total = Fraction(0)
    for v, q, f in _cdf(pmf):
        total += v * ((f + q) ** draws - f ** draws)
    return total


def win_from_pmf(pmf, c, m, tie="uniform"):
    """Per-feature selection prob and expected MDI, i.i.d. distinct draws.

    One distinct block value repeated c times (c identical features),
    m independent features, all distinct values i.i.d. from pmf.
    Returns dict with pin, pbl (per independent / per block feature),
    mdin, mdib, emax (expected winning decrease), ptie (prob the max
    is attained by >= 2 features).

    tie rules: "uniform" (share equally), "block_first" (feature order
    is block copies then independents; first maximum wins outright),
    "indep_first" (independents first, then block copies).
    """
    pin = pbl = mdin = mdib = Fraction(0)
    emax = expected_max(pmf, m + (1 if c else 0))
    ptie = Fraction(0)
    for v, q, f in _cdf(pmf):
        big_f = f + q  # P(draw <= v)
        if m:
            if tie == "uniform":
                s = Fraction(0)
                for j in range(m):
                    block_factor = (f / (1 + j) + q / (1 + j + c)) if c else Fraction(1, 1 + j)
                    s += comb(m - 1, j) * q ** j * f ** (m - 1 - j) * block_factor
            elif tie == "block_first":
                # must beat block strictly; first among tied independents
                s = f * sum(f ** r * big_f ** (m - 1 - r) for r in range(m)) / m
            elif tie == "indep_first":
                # may tie block; first among tied independents
                s = big_f * sum(f ** r * big_f ** (m - 1 - r) for r in range(m)) / m
            else:
                raise ValueError(tie)
            pin += q * s
            mdin += v * q * s
        if c:
            if tie == "uniform":
                s = sum(comb(m, j) * q ** j * f ** (m - j) / (c + j)
                        for j in range(m + 1))
            elif tie == "block_first":
                s = big_f ** m / c  # first copy wins ties; average over copies
            elif tie == "indep_first":
                s = f ** m / c
            else:
                raise ValueError(tie)
            pbl += q * s
            mdib += v * q * s
    # P(unique winning feature): an independent strictly above block and
    # all other independents, or (only if c == 1) block strictly above all.
    unique = Fraction(0)
    for v, q, f in _cdf(pmf):
        if m:
            unique += m * q * f ** (m - 1) * (f if c else 1)
        if c == 1:
            unique += q * f ** m
    ptie = 1 - unique
    return {"pin": pin, "pbl": pbl, "mdin": mdin, "mdib": mdib,
            "emax": emax, "ptie": ptie}


@lru_cache(maxsize=None)
def null_win(n, c, m, tie="uniform"):
    """Exact null-case stump: mix win_from_pmf over k ~ Binomial(n, 1/2)."""
    out = {key: Fraction(0) for key in
           ("pin", "pbl", "mdin", "mdib", "emax", "ptie")}
    ed = Fraction(0)  # E[decrease of one feature]
    pzero = Fraction(0)
    for k in range(n + 1):
        w = Fraction(comb(n, k), 2 ** n)
        pmf = decrease_pmf_given_k(n, k)
        r = win_from_pmf(pmf, c, m, tie)
        for key in out:
            out[key] += w * r[key]
        ed += w * sum(v * q for v, q in pmf.items())
        pzero += w * pmf.get(Fraction(0), Fraction(0))
    out["ed"] = ed
    out["pzero"] = pzero
    return out


def mixture_correlation_win(n, c, m, rho):
    """Block identical with prob rho, else c independent features.

    An exchangeable mixture model of partial correlation (lab's device,
    not the paper's Gaussian/Bernoulli correlation).  rho is a Fraction.
    """
    ident = null_win(n, c, m)
    # all c+m features independent: symmetry given k
    pin = pbl = mdin = mdib = Fraction(0)
    for k in range(n + 1):
        w = Fraction(comb(n, k), 2 ** n)
        pmf = decrease_pmf_given_k(n, k)
        em = expected_max(pmf, c + m)
        pin += w / (c + m)
        pbl += w / (c + m)
        mdin += w * em / (c + m)
        mdib += w * em / (c + m)
    return {key: rho * ident[key] + (1 - rho) * val
            for key, val in
            (("pin", pin), ("pbl", pbl), ("mdin", mdin), ("mdib", mdib))}


def mtry_win(n, c, m, s):
    """Stump restricted to a uniform random subset of s of the c+m features."""
    pin = pbl = mdin = mdib = Fraction(0)
    total_subsets = comb(c + m, s)
    for b in range(max(0, s - m), min(c, s) + 1):
        i = s - b
        w = Fraction(comb(c, b) * comb(m, i), total_subsets)
        if w == 0:
            continue
        r = null_win(n, b, i)
        # r is per-feature within the subset; convert to totals, then
        # divide by the full counts for per-feature (unconditional) values
        pin += w * i * r["pin"] / m if m else Fraction(0)
        pbl += w * b * r["pbl"] / c if c else Fraction(0)
        mdin += w * i * r["mdin"] / m if m else Fraction(0)
        mdib += w * b * r["mdib"] / c if c else Fraction(0)
    return {"pin": pin, "pbl": pbl, "mdin": mdin, "mdib": mdib}


def signal_win(n, c, m, s):
    """Block feature carries signal; m independent noise features.

    Signal feature xs uniform on {0,1}^n (c identical copies); each
    Y_i equals xs_i with prob (1+s)/2, s a Fraction in [0, 1] (s=0 is
    the null, s=1 is Y = xs).  Noise features uniform, independent.
    Exact: enumerate category counts of (xs, Y), condition on k=sum(Y)
    for the noise decreases (i.i.d. given k, independent of xs given Y
    in distribution through k only -- noise vectors are independent of
    everything, and their decrease law given Y depends only on k).
    """
    pa = (1 + s) / 2
    pd = (1 - s) / 2
    pin = pbl = mdin = mdib = Fraction(0)
    cache = {}
    for a in range(n + 1):
        for b in range(n + 1 - a):
            for cc in range(n + 1 - a - b):
                dd = n - a - b - cc
                cnt = (factorial(n) // (factorial(a) * factorial(b)
                                        * factorial(cc) * factorial(dd)))
                w = Fraction(cnt, 2 ** n) * pa ** (a + dd) * pd ** (b + cc)
                if w == 0:
                    continue
                vb = gini_decrease(n, a + b, a + cc, a)
                k = a + cc
                if k not in cache:
                    pmf = decrease_pmf_given_k(n, k)
                    cache[k] = (pmf, _cdf(pmf))
                pmf, cdf = cache[k]
                f_below = sum(q for v, q in pmf.items() if v < vb)
                q_eq = pmf.get(vb, Fraction(0))
                sbl = sum(comb(m, j) * q_eq ** j * f_below ** (m - j) / (c + j)
                          for j in range(m + 1))
                pbl += w * sbl
                mdib += w * vb * sbl
                if m:
                    for v, q, f in cdf:
                        if v < vb:
                            continue
                        s_in = Fraction(0)
                        for j in range(m):
                            base = comb(m - 1, j) * q ** j * f ** (m - 1 - j)
                            s_in += base / (1 + j) if vb < v else base / (1 + j + c)
                        pin += w * q * s_in
                        mdin += w * v * q * s_in
    return {"pin": pin, "pbl": pbl, "mdin": mdin, "mdib": mdib}


@lru_cache(maxsize=None)
def threshold_win(n, c, m, t):
    """Each distinct feature offers t candidate thresholds (abstract).

    A feature's score is the max of t i.i.d. draws from the decrease pmf
    given k; block copies share the same t draws.  Real thresholds of
    one feature are correlated, so this isolates the pure
    'more draws' effect.
    """
    out = {key: Fraction(0) for key in ("pin", "pbl", "mdin", "mdib", "emax", "ptie")}
    for k in range(n + 1):
        w = Fraction(comb(n, k), 2 ** n)
        pmf = decrease_pmf_given_k(n, k)
        maxpmf = {}
        for v, q, f in _cdf(pmf):
            p = (f + q) ** t - f ** t
            if p:
                maxpmf[v] = p
        r = win_from_pmf(maxpmf, c, m)
        for key in out:
            out[key] += w * r[key]
    return out


def _selection_ratio_alpha(n, c, m, alpha):
    """Float per-feature selection ratio when block decreases are
    multiplied by alpha before the max (MDI credited unscaled)."""
    pin = pbl = 0.0
    for k in range(n + 1):
        w = comb(n, k) / 2 ** n
        pmf = [(float(v), float(q)) for v, q in decrease_pmf_given_k(n, k).items()]
        cdf = []
        f = 0.0
        for v, q in pmf:
            cdf.append((v, q, f))
            f += q
        for vb, qb, _ in cdf:
            scaled = alpha * vb
            f_below = sum(q for v, q in pmf if v < scaled - 1e-15)
            q_eq = sum(q for v, q in pmf if abs(v - scaled) <= 1e-15)
            sbl = sum(comb(m, j) * q_eq ** j * f_below ** (m - j) / (c + j)
                      for j in range(m + 1))
            pbl += w * qb * sbl
        for v, q, f in cdf:
            # block scaled value below / equal to v
            p_below = sum(qb for vb, qb in pmf if alpha * vb < v - 1e-15)
            p_eq = sum(qb for vb, qb in pmf if abs(alpha * vb - v) <= 1e-15)
            s_in = 0.0
            for j in range(m):
                base = comb(m - 1, j) * q ** j * f ** (m - 1 - j)
                s_in += base * (p_below / (1 + j) + p_eq / (1 + j + c))
            pin += w * q * s_in
    return pin / pbl


def correction_alpha(n, c, m):
    """Alpha that equalises per-feature selection (bisection, float)."""
    lo, hi = 1.0, 64.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _selection_ratio_alpha(n, c, m, mid) > 1.0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def gaussian_mc(c, m, rho, mu=0.0, trials=200000, seed=20261226):
    """Gaussian-score model (float Monte Carlo, seeded).

    Block scores Z_j = mu + sqrt(rho) G + sqrt(1-rho) E_j, independent
    scores Z = E; decrease = Z^2 (proportional to a squared normal
    score, the usual large-n shape of an impurity decrease).  Returns
    per-feature selection probs and expected MDI (winner's Z^2).
    """
    rng = random.Random(seed)
    sr, s1 = sqrt(rho), sqrt(1 - rho)
    pin = pbl = mdin = mdib = 0.0
    for _ in range(trials):
        g = rng.gauss(0, 1)
        block = [(mu + sr * g + s1 * rng.gauss(0, 1)) ** 2 for _ in range(c)]
        indep = [rng.gauss(0, 1) ** 2 for _ in range(m)]
        best_b = max(block)
        best_i = max(indep) if indep else -1.0
        if best_b > best_i:
            j = block.index(best_b)
            pbl += 1.0 / c
            mdib += best_b / c
        else:
            pin += 1.0 / m
            mdin += best_i / m
    return {"pin": pin / trials, "pbl": pbl / trials,
            "mdin": mdin / trials, "mdib": mdib / trials}
