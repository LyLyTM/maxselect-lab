import itertools
import unittest
from fractions import Fraction

from maxselect.core import (
    correction_alpha,
    decrease_pmf_given_k,
    expected_max,
    gaussian_mc,
    gini_decrease,
    mixture_correlation_win,
    mtry_win,
    null_win,
    signal_win,
    threshold_win,
    win_from_pmf,
)


def brute_null(n, c, m):
    """Enumerate Y, block vector and m noise vectors; uniform ties."""
    pin = pbl = mdin = mdib = Fraction(0)
    total = 0
    for vecs in itertools.product(range(2 ** n), repeat=m + 2):
        y = [(vecs[0] >> i) & 1 for i in range(n)]
        k = sum(y)
        ds = []
        for v in vecs[1:]:
            x = [(v >> i) & 1 for i in range(n)]
            ds.append(gini_decrease(n, sum(x), k,
                                    sum(xi * yi for xi, yi in zip(x, y))))
        vb, vi = ds[0], ds[1:]
        mx = max(ds)
        nb = c if vb == mx else 0
        ni = sum(1 for v in vi if v == mx)
        total += 1
        if nb:
            pbl += Fraction(nb, c * (nb + ni))
            mdib += mx * Fraction(nb, c * (nb + ni))
        if ni:
            pin += Fraction(ni, m * (nb + ni))
            mdin += mx * Fraction(ni, m * (nb + ni))
    return pin / total, pbl / total, mdin / total, mdib / total


class TestGini(unittest.TestCase):
    def test_perfect_split(self):
        self.assertEqual(gini_decrease(4, 2, 2, 2), Fraction(1, 2))

    def test_useless_split(self):
        self.assertEqual(gini_decrease(4, 2, 2, 1), Fraction(0))

    def test_empty_child(self):
        self.assertEqual(gini_decrease(4, 0, 2, 0), Fraction(0))
        self.assertEqual(gini_decrease(4, 4, 2, 2), Fraction(0))

    def test_pmf_sums_to_one(self):
        for n in (4, 8, 12):
            for k in range(n + 1):
                self.assertEqual(sum(decrease_pmf_given_k(n, k).values()), 1)

    def test_pmf_degenerate_k(self):
        self.assertEqual(decrease_pmf_given_k(8, 0), {Fraction(0): Fraction(1)})

    def test_expected_max_single(self):
        pmf = decrease_pmf_given_k(8, 4)
        self.assertEqual(expected_max(pmf, 1),
                         sum(v * q for v, q in pmf.items()))


class TestNullWin(unittest.TestCase):
    def test_brute_force_small(self):
        for n, c, m in ((4, 3, 1), (4, 2, 2), (6, 3, 1)):
            r = null_win(n, c, m)
            self.assertEqual((r["pin"], r["pbl"], r["mdin"], r["mdib"]),
                             brute_null(n, c, m))

    def test_probabilities_sum_to_one(self):
        for n, c, m in ((8, 3, 5), (12, 4, 1), (16, 2, 10)):
            r = null_win(n, c, m)
            self.assertEqual(m * r["pin"] + c * r["pbl"], 1)

    def test_mdi_sums_to_expected_max(self):
        r = null_win(12, 3, 4)
        self.assertEqual(4 * r["mdin"] + 3 * r["mdib"], r["emax"])

    def test_single_block_feature_no_bias(self):
        r = null_win(12, 1, 5)
        self.assertEqual(r["pin"], r["pbl"])
        self.assertEqual(r["mdin"], r["mdib"])

    def test_ratio_below_c_and_increasing_in_n(self):
        ratios = []
        for n in (4, 8, 16, 32):
            r = null_win(n, 3, 1)
            ratios.append(r["pin"] / r["pbl"])
            self.assertLess(ratios[-1], 3)
        self.assertEqual(ratios, sorted(ratios))

    def test_mdi_ratio_closer_to_c_than_selection(self):
        r = null_win(16, 3, 1)
        self.assertLess(r["pin"] / r["pbl"], r["mdin"] / r["mdib"])
        self.assertLess(r["mdin"] / r["mdib"], 3)

    def test_tie_probability_large(self):
        # Discrete decreases tie often; copies always tie with each other.
        self.assertGreater(null_win(16, 3, 1)["ptie"], Fraction(1, 2))

    def test_tie_rules_order(self):
        ratios = {tie: null_win(12, 3, 1, tie) for tie in
                  ("uniform", "block_first", "indep_first")}
        for r in ratios.values():
            self.assertEqual(r["pin"] + 3 * r["pbl"], 1)
        self.assertLess(ratios["block_first"]["pin"] / ratios["block_first"]["pbl"],
                        ratios["uniform"]["pin"] / ratios["uniform"]["pbl"])
        self.assertLess(ratios["uniform"]["pin"] / ratios["uniform"]["pbl"],
                        ratios["indep_first"]["pin"] / ratios["indep_first"]["pbl"])


class TestVariants(unittest.TestCase):
    def test_mixture_endpoints(self):
        r0 = mixture_correlation_win(12, 3, 2, Fraction(0))
        self.assertEqual(r0["pin"], r0["pbl"])
        r1 = mixture_correlation_win(12, 3, 2, Fraction(1))
        rn = null_win(12, 3, 2)
        self.assertEqual(r1["pin"], rn["pin"])
        self.assertEqual(r1["mdib"], rn["mdib"])

    def test_mixture_ratio_increasing_in_rho(self):
        ratios = []
        for rho in (Fraction(0), Fraction(1, 2), Fraction(1)):
            r = mixture_correlation_win(12, 3, 1, rho)
            ratios.append(r["pin"] / r["pbl"])
        self.assertEqual(ratios, sorted(ratios))

    def test_mtry_one_no_bias(self):
        r = mtry_win(12, 3, 9, 1)
        self.assertEqual(r["pin"], r["pbl"])
        self.assertEqual(r["mdin"], r["mdib"])

    def test_mtry_full_equals_null(self):
        r = mtry_win(12, 3, 4, 7)
        rn = null_win(12, 3, 4)
        self.assertEqual(r["pin"], rn["pin"])
        self.assertEqual(r["pbl"], rn["pbl"])

    def test_mtry_ratio_increasing_in_s(self):
        ratios = []
        for s in (1, 3, 6, 12):
            r = mtry_win(16, 3, 9, s)
            ratios.append(r["pin"] / r["pbl"])
        self.assertEqual(ratios, sorted(ratios))

    def test_signal_zero_equals_null(self):
        r = signal_win(10, 3, 2, Fraction(0))
        rn = null_win(10, 3, 2)
        self.assertEqual(r["pin"], rn["pin"])
        self.assertEqual(r["pbl"], rn["pbl"])
        self.assertEqual(r["mdin"], rn["mdin"])
        self.assertEqual(r["mdib"], rn["mdib"])

    def test_signal_perfect_block_wins(self):
        r = signal_win(10, 3, 2, Fraction(1))
        self.assertGreater(r["pbl"], r["pin"])
        self.assertEqual(2 * r["pin"] + 3 * r["pbl"], 1)

    def test_signal_ratio_decreasing_in_s(self):
        ratios = []
        for s in (Fraction(0), Fraction(1, 5), Fraction(2, 5)):
            r = signal_win(12, 3, 5, s)
            ratios.append(r["pin"] / r["pbl"])
        self.assertEqual(ratios, sorted(ratios, reverse=True))

    def test_threshold_one_equals_null(self):
        r = threshold_win(12, 3, 2, 1)
        rn = null_win(12, 3, 2)
        self.assertEqual(r["pin"], rn["pin"])
        self.assertEqual(r["mdib"], rn["mdib"])

    def test_correction_alpha_above_one(self):
        alpha = correction_alpha(12, 3, 1)
        self.assertGreater(alpha, 3.0)  # more than the asymptotic factor c
        self.assertLess(alpha, 12.0)

    def test_gaussian_rho_endpoints(self):
        r0 = gaussian_mc(3, 1, 0.0, trials=40000)
        self.assertAlmostEqual(r0["pin"] / r0["pbl"], 1.0, delta=0.08)
        r1 = gaussian_mc(3, 1, 1.0, trials=40000)
        self.assertAlmostEqual(r1["pin"] / r1["pbl"], 3.0, delta=0.15)

    def test_win_from_pmf_continuous_like(self):
        # Many distinct values, tiny tie mass: ratio approaches c.
        pmf = {Fraction(i, 1000): Fraction(1, 1000) for i in range(1000)}
        r = win_from_pmf(pmf, 3, 1)
        self.assertAlmostEqual(float(r["pin"] / r["pbl"]), 3.0, delta=0.01)


if __name__ == "__main__":
    unittest.main()
