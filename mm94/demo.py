"""Command line demonstrations of the port.

Run with ``python -m mm94.demo``.
"""

from __future__ import annotations

from fractions import Fraction
import random

from .algorithm import BlockPower, Padded, power_cost
from .certificates import strassen
from .cost import Seed, boundary_scale, exact_factor, lambda_a, lambda_exponent_bound, power_bill
from .field import PrimeField, RationalField


def _naive_multiply(left, right, field):
    rows, inner, columns = len(left), len(right), len(right[0])
    out = [[field.zero] * columns for _ in range(rows)]
    for i in range(rows):
        for j in range(columns):
            acc = field.zero
            for l in range(inner):
                acc = field.add(acc, field.mul(left[i][l], right[l][j]))
            out[i][j] = acc
    return out


def _random_matrix(rows, columns, rng, field):
    if isinstance(field, RationalField):
        return [[Fraction(rng.randint(-3, 3)) for _ in range(columns)] for _ in range(rows)]
    return [[rng.randrange(field.p) for _ in range(columns)] for _ in range(rows)]


def _equal(a, b, field):
    return all(field.eq(x, y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


def demo_strassen() -> None:
    print("== Strassen seed ==")
    field = RationalField()
    seed = strassen()
    seed.verify(field)
    print("rank-7 decomposition of 2x2x2 verified over Q")
    algo = BlockPower(seed, depth=1)
    left = [[Fraction(1), Fraction(2)], [Fraction(3), Fraction(4)]]
    right = [[Fraction(5), Fraction(6)], [Fraction(7), Fraction(8)]]
    product = algo.evaluate(left, right, field)
    expected = _naive_multiply(left, right, field)
    assert _equal(product, expected, field)
    print(f"depth 1: {_describe_counts(algo)}")
    for depth in (2, 3, 4):
        algo = BlockPower(seed, depth=depth)
        n = 2**depth
        rng = random.Random(1234 + depth)
        left = _random_matrix(n, n, rng, field)
        right = _random_matrix(n, n, rng, field)
        product = algo.evaluate(left, right, field)
        expected = _naive_multiply(left, right, field)
        assert _equal(product, expected, field)
        print(f"depth {depth}: {n}x{n} verified; {_describe_counts(algo)}")


def _describe_counts(algo) -> str:
    """Counts of ``algo``, with the Lean powerCost next to the program it models.

    ``lean_cost`` is the cost of the pure Kronecker power, so it is shown
    beside the ``cutoff=1`` counts; a larger cutoff's hybrid counts are
    reported separately rather than against powerCost.
    """
    pure_adds, pure_muls = algo.pure_operation_counts()
    text = (f"pure power: {pure_muls} multiplications, {pure_adds} additions "
            f"(Lean powerCost = {algo.lean_cost})")
    cutoff = algo.algorithm.cutoff if isinstance(algo, Padded) else algo.cutoff
    if cutoff > 1:
        adds, muls = algo.operation_counts()
        text += f"; with cutoff={cutoff}: {muls} multiplications, {adds} additions"
    return text


def demo_cutoff() -> None:
    print("\n== Cutoff ==")
    field = PrimeField(101)
    n = 16
    rng = random.Random(99)
    left = _random_matrix(n, n, rng, field)
    right = _random_matrix(n, n, rng, field)
    expected = _naive_multiply(left, right, field)
    for cutoff in (1, 4, 8):
        algo = BlockPower(strassen(), depth=4, cutoff=cutoff)
        assert _equal(algo.evaluate(left, right, field), expected, field)
        print(f"{n}x{n} Strassen^4, cutoff={cutoff}: {_describe_counts(algo)}")


def demo_padding() -> None:
    print("\n== Padding ==")
    field = PrimeField(101)
    algo = Padded(BlockPower(strassen(), depth=2), rows=3, inner=3, columns=3)
    rng = random.Random(7)
    left = _random_matrix(3, 3, rng, field)
    right = _random_matrix(3, 3, rng, field)
    product = algo.evaluate(left, right, field)
    assert _equal(product, _naive_multiply(left, right, field), field)
    adds, muls = algo.operation_counts()
    print(f"3x3 over GF(101) via padded 4x4 Strassen^2: {muls} multiplications, {adds} additions")


def demo_cost() -> None:
    print("\n== Multiplier arithmetic ==")
    # A Seed is (b, rank, L, p) with 256 <= b, 4 <= L, rank+1 <= b^2 L and L^(4p) <= b^(p+1).
    b, rank, p = 256, 4096, 2
    L = boundary_scale(b, rank, p)
    print(f"b={b} rank={rank} p={p}: boundaryScale = {L}")
    # Only build a Seed when the rate condition holds.
    if L ** (4 * p) <= b ** (p + 1):
        seed = Seed(b=b, rank=rank, L=L, p=p)
        print(f"  unitCost={seed.unit_cost} reserve={seed.reserve} gridFactor={seed.grid_factor}")
        print(f"  factor={seed.factor} overhead={seed.overhead} exponent={seed.exponent}")
        size = 1024
        cost = seed.quoted_operations(size, size, size, depth=1)
        C = seed.exact_multiplier(size, cost)
        print(f"  powerCost(1)={cost}; exactFactor for size {size} = {C}")
        print(f"  proves bound: {seed.proves(cost, size, C)}")
    cost, area = power_bill(2, 7, 3)
    print(f"powerBill(2,7,3) = cost {cost}, area {area}; powerCost = {power_cost(2,2,2,7,3)}")
    print(f"exactFactor(p=2, a=10, cost=10^6) = {exact_factor(2, 10, 10**6)}")


def demo_lambda() -> None:
    print("\n== Explicit rate bound Lambda_a (Shpilka, ECCC TR26-281) ==")
    for a in (2, 3, 4, 5, 10, 20, 50):
        print(f"a={a:3d}  Lambda_a={float(lambda_a(a)):10.4f}  exponent bound={lambda_exponent_bound(a):.6f}")


def main() -> None:
    demo_strassen()
    demo_cutoff()
    demo_padding()
    demo_cost()
    demo_lambda()


if __name__ == "__main__":
    main()
