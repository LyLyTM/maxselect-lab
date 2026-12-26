"""Benchmark tables for maxselect-lab (exact Fraction unless noted).

Run: python3 -m benchmarks.bench
"""

from fractions import Fraction

from maxselect.core import (
    correction_alpha,
    gaussian_mc,
    mixture_correlation_win,
    mtry_win,
    null_win,
    signal_win,
    threshold_win,
)


def f(x, digits=4):
    return f"{float(x):.{digits}f}"


def ratio(r, a="pin", b="pbl"):
    return float(r[a] / r[b])


def main():
    print("Table 1: null stump, c=3 identical block features, m=1 independent; "
          "ratio -> c as n grows (ties slow it down)")
    print("  n   P(indep)  P(block ea)  sel.ratio  MDI ratio  P(tie)  E[max]/E[D]  P(D=0)")
    for n in (4, 6, 8, 12, 16, 24, 32, 48, 64):
        r = null_win(n, 3, 1)
        print(f"  {n:<3} {f(r['pin'])}    {f(r['pbl'])}       {ratio(r):.4f}     "
              f"{ratio(r, 'mdin', 'mdib'):.4f}     {f(r['ptie'])}  "
              f"{float(r['emax'] / r['ed']):.4f}       {f(r['pzero'])}")

    print("\nTable 2: block size c (n=16, m=1)")
    print("  c   sel.ratio  MDI ratio  ratio/c")
    for c in (1, 2, 3, 4, 6, 8):
        r = null_win(16, c, 1)
        print(f"  {c}   {ratio(r):.4f}     {ratio(r, 'mdin', 'mdib'):.4f}     {ratio(r) / c:.4f}")

    print("\nTable 3: number m of independent features (n=16, c=3)")
    print("  m   P(indep ea)  P(block ea)  sel.ratio  MDI ratio  block group MDI share")
    for m in (1, 2, 5, 10, 20):
        r = null_win(16, 3, m)
        print(f"  {m:<3} {f(r['pin'])}       {f(r['pbl'])}       {ratio(r):.4f}     "
              f"{ratio(r, 'mdin', 'mdib'):.4f}     {float(3 * r['mdib'] / r['emax']):.4f}")

    print("\nTable 4: tie-breaking rule (n=16, c=3, m=1); order matters "
          "because ties are common")
    for tie in ("uniform", "block_first", "indep_first"):
        r = null_win(16, 3, 1, tie)
        print(f"  {tie:<12} sel.ratio {ratio(r):.4f}  MDI ratio {ratio(r, 'mdin', 'mdib'):.4f}")

    print("\nTable 5: partial correlation, mixture model (n=16, c=3, m=1); "
          "rho = P(block identical)")
    for rho in (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1)):
        r = mixture_correlation_win(16, 3, 1, rho)
        print(f"  rho={float(rho):.2f}  sel.ratio {ratio(r):.4f}  MDI ratio {ratio(r, 'mdin', 'mdib'):.4f}")

    print("\nTable 6: mtry subsampling (n=16, c=3 block + m=9 independent, "
          "subset size s); small s mitigates the bias")
    print("  s   sel.ratio  MDI ratio")
    for s in (1, 2, 3, 4, 6, 9, 12):
        r = mtry_win(16, 3, 9, s)
        print(f"  {s:<3} {ratio(r):.4f}     {ratio(r, 'mdin', 'mdib'):.4f}")

    print("\nTable 7: signal block vs noise (n=16, c=3, m=5); "
          "s = corr-like signal strength, P(Y=xs)=(1+s)/2")
    print("  s     sel.ratio(noise/block)  MDI ratio")
    for s in (Fraction(0), Fraction(1, 10), Fraction(1, 5), Fraction(3, 10),
              Fraction(2, 5), Fraction(1, 2)):
        r = signal_win(16, 3, 5, s)
        print(f"  {float(s):.2f}  {ratio(r):.4f}                  {ratio(r, 'mdin', 'mdib'):.4f}")
    print("  (n=8, c=3, m=1 for comparison)")
    for s in (Fraction(0), Fraction(1, 5), Fraction(3, 10), Fraction(1, 2)):
        r = signal_win(8, 3, 1, s)
        print(f"  {float(s):.2f}  {ratio(r):.4f}                  {ratio(r, 'mdin', 'mdib'):.4f}")

    print("\nTable 8: t candidate thresholds per distinct feature (n=16, c=3, m=1, "
          "abstract i.i.d. draws)")
    for t in (1, 2, 4, 8, 16):
        r = threshold_win(16, 3, 1, t)
        print(f"  t={t:<3} sel.ratio {ratio(r):.4f}  MDI ratio {ratio(r, 'mdin', 'mdib'):.4f}  "
              f"P(tie) {f(r['ptie'])}")

    print("\nTable 9: correction factor alpha multiplying block decreases "
          "before the max, equalising per-feature selection (float bisection)")
    for n, c, m in ((8, 3, 1), (16, 2, 1), (16, 3, 1), (16, 4, 1),
                    (32, 3, 1), (16, 3, 5)):
        print(f"  n={n} c={c} m={m}: alpha={correction_alpha(n, c, m):.4f} "
              f"(asymptotic factor would be c={c})")

    print("\nTable 10: Gaussian-score model, decrease=Z^2, block score "
          "correlation rho (Monte Carlo, seeded, c=3, m=1)")
    for rho in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        r = gaussian_mc(3, 1, rho, trials=120000)
        print(f"  rho={rho:.2f}  sel.ratio {r['pin'] / r['pbl']:.4f}  "
              f"MDI ratio {r['mdin'] / r['mdib']:.4f}")
    print("  with signal mu on block scores (rho=1):")
    for mu in (0.0, 0.25, 0.5, 1.0):
        r = gaussian_mc(3, 1, 1.0, mu=mu, trials=120000)
        print(f"  mu={mu:.2f}  sel.ratio {r['pin'] / r['pbl']:.4f}  "
              f"MDI ratio {r['mdin'] / r['mdib']:.4f}")


if __name__ == "__main__":
    main()
