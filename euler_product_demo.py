"""
Numerical illustration of Euler's product for the Riemann zeta function:

For any real k > 1,

    zeta(k) = sum_{n>=1} 1 / n^k = prod_{p prime} 1 / (1 - p^{-k})

This script does NOT constitute a formal proof; instead, it provides
high-precision numerical evidence by comparing partial sums and partial
products for several choices of k, with increasing cutoffs.

Run examples:

    python3 euler_product_demo.py
    python3 euler_product_demo.py --k 2 3 4 --n-max 200000 --p-max 200000

Notes:
- Floating-point double precision is sufficient to see convergence for
  modest cutoffs when k ≥ 2. For k close to 1, convergence is slow and
  higher precision arithmetic would be preferred.
"""

from __future__ import annotations

import argparse
import math
from typing import Iterable, List, Tuple


def sieve_of_eratosthenes(limit: int) -> List[int]:
    """Return a list of all primes ≤ limit using a memory-efficient sieve."""
    if limit < 2:
        return []
    # Boolean array where index i indicates primality of i
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"  # 0 and 1 are not prime

    # Only need to cross out multiples up to sqrt(limit)
    max_factor = int(limit ** 0.5)
    for p in range(2, max_factor + 1):
        if sieve[p]:
            step = p
            start = p * p
            sieve[start: limit + 1: step] = b"\x00" * ((limit - start) // step + 1)

    return [i for i in range(2, limit + 1) if sieve[i]]


def zeta_partial_sum(k: float, n_max: int) -> float:
    """Compute the partial Dirichlet series sum_{n=1..n_max} 1/n^k."""
    # Use a straightforward loop; for better numerical behavior, sum from largest to smallest
    # to reduce rounding error.
    total = 0.0
    for n in range(n_max, 0, -1):
        total += n ** (-k)
    return total


def zeta_euler_product_partial(k: float, p_max: int) -> float:
    """Compute the partial Euler product over primes ≤ p_max of 1/(1 - p^{-k})."""
    primes = sieve_of_eratosthenes(p_max)
    product = 1.0
    for p in primes:
        product *= 1.0 / (1.0 - p ** (-k))
    return product


def convergence_table(
    k_values: Iterable[float],
    n_cutoffs: Iterable[int],
    p_cutoffs: Iterable[int],
) -> List[Tuple[float, int, int, float, float, float]]:
    """Build a table comparing partial sum and Euler product for various cutoffs.

    Returns rows of (k, n_max, p_max, series_value, product_value, abs_diff).
    """
    rows: List[Tuple[float, int, int, float, float, float]] = []
    for k in k_values:
        for n_max in n_cutoffs:
            s_val = zeta_partial_sum(k, n_max)
            for p_max in p_cutoffs:
                p_val = zeta_euler_product_partial(k, p_max)
                rows.append((k, n_max, p_max, s_val, p_val, abs(s_val - p_val)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Numerically verify Euler's product for zeta(k) by comparing "
            "partial sums and partial products."
        )
    )
    parser.add_argument(
        "--k",
        type=float,
        nargs="+",
        default=[2.0, 3.0, 4.0],
        help="One or more exponents k > 1 to test (default: 2 3 4)",
    )
    parser.add_argument(
        "--n-max",
        type=int,
        default=100000,
        help="Maximum n for partial series sum (default: 100000)",
    )
    parser.add_argument(
        "--p-max",
        type=int,
        default=100000,
        help="Maximum prime for partial Euler product (default: 100000)",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=6,
        help=(
            "Number of rows in the table, using geometric spacing of cutoffs "
            "(default: 6)"
        ),
    )
    args = parser.parse_args()

    if any(k <= 1.0 for k in args.k):
        raise SystemExit("All k values must satisfy k > 1.")

    # Build geometrically spaced cutoffs for better coverage
    def geom_sequence(n_max: int, rows: int) -> List[int]:
        if rows <= 1:
            return [n_max]
        # Start not too small to avoid trivial zeros; ensure monotonically increasing unique ints
        values = sorted({max(10, int(round(n_max ** (i / (rows - 1)))) ) for i in range(rows)})
        # Guarantee last element equals n_max
        values[-1] = n_max
        return values

    n_cutoffs = geom_sequence(args.n_max, args.rows)
    p_cutoffs = geom_sequence(args.p_max, args.rows)

    # Print a header explaining the experiment
    print(
        "Numerical check of Euler product: zeta(k) = sum_{n>=1} 1/n^k = prod_{p} 1/(1 - p^{-k})"
    )
    print("(Partial sums/products; differences should decrease as cutoffs grow)\n")

    # Table header
    print(
        f"{'k':>4}  {'n_max':>10}  {'p_max':>10}  {'series':>18}  {'product':>18}  {'|diff|':>12}"
    )
    print("-" * 86)

    for k in args.k:
        for n_max in n_cutoffs:
            s_val = zeta_partial_sum(k, n_max)
            for p_max in p_cutoffs:
                p_val = zeta_euler_product_partial(k, p_max)
                diff = abs(s_val - p_val)
                print(
                    f"{k:>4.1f}  {n_max:>10d}  {p_max:>10d}  {s_val:>18.12f}  {p_val:>18.12f}  {diff:>12.3e}"
                )
        print()

    print(
        "Observation: For each fixed k > 1, as n_max and p_max increase, the "
        "partial series and partial product approach the same limit. This is "
        "consistent with the theorem derived from the uniqueness of prime "
        "factorization (FTA) and the geometric-series identity."
    )


if __name__ == "__main__":
    main()


