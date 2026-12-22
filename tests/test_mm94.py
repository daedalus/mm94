"""Tests for the Python port of the 9/4 matrix multiplication core."""

from __future__ import annotations

from fractions import Fraction
import random

import pytest

from mm94.algorithm import BlockPower, Padded, RankDecomposition, power_cost
from mm94.certificates import naive, strassen
from mm94.cost import (
    Seed,
    boundary_scale,
    ceil_ratio,
    exact_factor,
    lambda_a,
    least_width,
    numerator,
    power_bill,
)
from mm94.field import PrimeField, RationalField

FIELDS = [RationalField(), PrimeField(101)]


def naive_multiply(left, right, field):
    rows, inner, columns = len(left), len(right), len(right[0])
    out = [[field.zero] * columns for _ in range(rows)]
    for i in range(rows):
        for j in range(columns):
            acc = field.zero
            for l in range(inner):
                acc = field.add(acc, field.mul(left[i][l], right[l][j]))
            out[i][j] = acc
    return out


def random_matrix(rows, columns, rng, field):
    if isinstance(field, RationalField):
        return [[Fraction(rng.randint(-3, 3)) for _ in range(columns)] for _ in range(rows)]
    if isinstance(field, PrimeField):
        return [[rng.randrange(field.p) for _ in range(columns)] for _ in range(rows)]
    return [[rng.uniform(-1.0, 1.0) for _ in range(columns)] for _ in range(rows)]


def assert_equal(a, b, field):
    assert len(a) == len(b)
    for ra, rb in zip(a, b):
        assert len(ra) == len(rb)
        for x, y in zip(ra, rb):
            assert field.eq(x, y), (x, y)


@pytest.mark.parametrize("field", FIELDS)
def test_strassen_is_a_rank_decomposition(field):
    strassen().verify(field)


@pytest.mark.parametrize("field", FIELDS)
def test_naive_is_a_rank_decomposition(field):
    naive(2).verify(field)


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_block_power_multiplies_correctly(field, depth):
    rng = random.Random(depth)
    algo = BlockPower(strassen(), depth)
    n = 2**depth
    left = random_matrix(n, n, rng, field)
    right = random_matrix(n, n, rng, field)
    product = algo.evaluate(left, right, field)
    assert_equal(product, naive_multiply(left, right, field), field)


def test_block_power_leaf_count():
    algo = BlockPower(strassen(), 4)
    assert algo.multiplications == 7**4
    assert algo.rows == algo.inner == algo.columns == 16


def test_power_cost_matches_power_bill_for_square():
    for b, rank, depth in [(2, 7, 1), (2, 7, 4), (3, 23, 3), (5, 100, 2)]:
        assert power_cost(b, b, b, rank, depth) == power_bill(b, rank, depth)[0]


def test_power_cost_first_level():
    # powerCost m n k r 1 = r + 2*r*(m*n + m*k + n*k)
    m, k, n, r = 3, 4, 5, 6
    assert power_cost(m, n, k, r, 1) == r + 2 * r * (m * n + m * k + n * k)


@pytest.mark.parametrize("field", FIELDS)
def test_padding_still_multiplies(field):
    rng = random.Random(11)
    algo = Padded(BlockPower(strassen(), 2), rows=3, inner=3, columns=3)
    left = random_matrix(3, 3, rng, field)
    right = random_matrix(3, 3, rng, field)
    product = algo.evaluate(left, right, field)
    assert_equal(product, naive_multiply(left, right, field), field)
    assert algo.multiplications == 7**2


def test_padding_rejects_oversized_shapes():
    with pytest.raises(ValueError):
        Padded(BlockPower(strassen(), 1), rows=3, inner=2, columns=2)


def test_counting_field_counts_operations():
    field = RationalField()
    algo = BlockPower(strassen(), 1)
    left = [[Fraction(1), Fraction(2)], [Fraction(3), Fraction(4)]]
    right = [[Fraction(5), Fraction(6)], [Fraction(7), Fraction(8)]]
    _, (adds, muls) = algo.evaluate_counted(left, right, field)
    assert muls == 7
    assert adds > 0
    assert (adds, muls) == algo.operation_counts()


@pytest.mark.parametrize("cutoff", [1, 2, 4])
@pytest.mark.parametrize("depth", [1, 2, 3])
def test_operation_counts_match_counted(cutoff, depth):
    field = RationalField()
    rng = random.Random(17 + depth)
    n = 2**depth
    algo = BlockPower(strassen(), depth, cutoff=cutoff)
    left = random_matrix(n, n, rng, field)
    right = random_matrix(n, n, rng, field)
    product, counted = algo.evaluate_counted(left, right, field)
    assert_equal(product, naive_multiply(left, right, field), field)
    assert counted == algo.operation_counts()


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("cutoff", [2, 4])
def test_cutoff_multiplies_correctly(field, cutoff):
    rng = random.Random(23 + cutoff)
    algo = BlockPower(strassen(), 3, cutoff=cutoff)
    n = 8
    left = random_matrix(n, n, rng, field)
    right = random_matrix(n, n, rng, field)
    product = algo.evaluate(left, right, field)
    assert_equal(product, naive_multiply(left, right, field), field)


def test_numpy_leaf_matches_pure_python():
    # p = 2^31 - 1 exercises the split int64 path; cutoff 8 makes every leaf 8x8.
    field = PrimeField(2**31 - 1)
    rng = random.Random(31)
    n = 64
    left = random_matrix(n, n, rng, field)
    right = random_matrix(n, n, rng, field)
    fast = BlockPower(strassen(), 6, cutoff=8).evaluate(left, right, field)
    reference = naive_multiply(left, right, field)
    assert_equal(fast, reference, field)


def test_ceil_ratio():
    assert ceil_ratio(4, 2) == 2
    assert ceil_ratio(5, 2) == 3
    assert ceil_ratio(0, 3) == 0


@pytest.mark.parametrize("k,need", [(0, 0), (0, 5), (1, 2), (2, 26), (3, 10**12), (6, 2**100 + 1)])
def test_least_width(k, need):
    q = least_width(k, need)
    if need > 0:
        assert q ** (k + 1) >= need
    assert q == 0 or (q - 1) ** (k + 1) < need


@pytest.mark.parametrize("p,a,cost", [(1, 10, 100), (2, 1000, 10**6), (3, 7, 5000)])
def test_exact_factor_is_least(p, a, cost):
    C = exact_factor(p, a, cost)
    assert cost ** (4 * p) <= C ** (4 * p) * a ** (9 * p + 1)
    if C > 0:
        assert cost ** (4 * p) > (C - 1) ** (4 * p) * a ** (9 * p + 1)


@pytest.mark.parametrize("T,a,d", [(25, 10, 1), (1000, 100, 3), (7, 2, 1)])
def test_numerator_is_least(T, a, d):
    b = numerator(T, a, d)
    assert (T * d) ** 4 <= b**4 * a**9
    if b > 0:
        assert (T * d) ** 4 > (b - 1) ** 4 * a**9


def test_boundary_scale_spec():
    b, rank, p = 256, 200_000, 1
    # hypothesis of boundaryScale_spec
    assert (5 * rank) ** (4 * p) <= b ** (9 * p + 1)
    L = boundary_scale(b, rank, p)
    assert 4 + rank // (b * b) <= L
    assert L ** (4 * p) <= b ** (p + 1)


def test_boundary_scale_uses_log2_floor():
    b = 2**10 + 123
    p = 3
    expected = 2 ** (((b.bit_length() - 1) * (p + 1)) // (4 * p))
    assert boundary_scale(b, 0, p) == expected


def test_seed_constraints_and_exponent():
    b, rank, p = 256, 4096, 2
    L = boundary_scale(b, rank, p)
    if L ** (4 * p) > b ** (p + 1):
        pytest.skip("boundary scale does not satisfy the rate for this choice")
    seed = Seed(b=b, rank=rank, L=L, p=p)
    assert seed.exponent == Fraction(9 * p + 1, 4 * p)
    assert seed.exponent == Fraction(9, 4) + Fraction(1, 4 * p)
    assert seed.unit_cost > 0
    assert seed.grid_factor == 4 * seed.reserve * seed.unit_cost
    assert seed.panel_factor == seed.panel_reserve * seed.unit_cost
    assert seed.factor == 4 * b * (7 * rank + 2)
    assert seed.overhead == 6 * rank * b * b


def test_seed_rejects_bad_rate():
    with pytest.raises(ValueError):
        Seed(b=256, rank=4096, L=1000, p=1)


def test_seed_matches_power_cost():
    b, rank, p = 256, 4096, 2
    L = boundary_scale(b, rank, p)
    if L ** (4 * p) > b ** (p + 1):
        pytest.skip("rate condition not met")
    seed = Seed(b=b, rank=rank, L=L, p=p)
    depth = 2
    assert seed.quoted_operations(b, b, b, depth) == power_cost(b, b, b, rank, depth)


def test_lambda_values():
    assert lambda_a(1) == Fraction(1)
    assert lambda_a(2) == Fraction(10, 3)
    assert lambda_a(3) == Fraction(56, 9)
    assert lambda_a(4) > 4 ** (4 / 3)


def test_benchmark_naive_multiply():
    from mm94.benchmark import naive_multiply

    field = PrimeField(101)
    left = [[1, 2], [3, 4]]
    right = [[5, 6], [7, 8]]
    assert naive_multiply(left, right, field) == [[19, 22], [43, 50]]


def test_benchmark_time_call():
    from mm94.benchmark import time_call

    best, average = time_call(lambda: None, repeats=3)
    assert 0 <= best <= average


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("depth", [1, 2, 3])
@pytest.mark.parametrize("cutoff", [1, 2])
def test_classical_strassen_matches_block_power(field, depth, cutoff):
    from mm94.classical import strassen_multiply_counted

    rng = random.Random(5 + depth)
    n = 2**depth
    left = random_matrix(n, n, rng, field)
    right = random_matrix(n, n, rng, field)
    product, counts = strassen_multiply_counted(left, right, field, cutoff)
    assert_equal(product, naive_multiply(left, right, field), field)
    algo = BlockPower(strassen(), depth, cutoff=cutoff)
    assert counts == algo.operation_counts()


def test_numpy_matmul_arm():
    from mm94.algorithm import numpy_matmul

    field = PrimeField(2**31 - 1)
    rng = random.Random(41)
    left = random_matrix(6, 5, rng, field)
    right = random_matrix(5, 7, rng, field)
    assert_equal(numpy_matmul(left, right, field), naive_multiply(left, right, field), field)
    with pytest.raises(ValueError):
        numpy_matmul([[Fraction(1)]], [[Fraction(1)]], RationalField())


def test_float_track():
    from mm94.field import FloatField

    field = FloatField()
    rng = random.Random(51)
    algo = BlockPower(strassen(), 3, cutoff=2)
    left = random_matrix(8, 8, rng, field)
    right = random_matrix(8, 8, rng, field)
    product = algo.evaluate(left, right, field)
    expected = naive_multiply(left, right, field)
    assert all(abs(x - y) <= 1e-9 for ra, rb in zip(product, expected)
               for x, y in zip(ra, rb))


def test_numpy_matmul_float():
    from mm94.algorithm import numpy_matmul
    from mm94.field import FloatField

    field = FloatField()
    left = [[1.0, 2.0], [3.0, 4.0]]
    right = [[0.5, 0.25], [0.125, 0.75]]
    got = numpy_matmul(left, right, field)
    expected = naive_multiply(left, right, field)
    assert all(abs(x - y) <= 1e-12 for ra, rb in zip(got, expected) for x, y in zip(ra, rb))


def test_classical_strassen_requires_power_of_two():
    from mm94.classical import strassen_multiply

    with pytest.raises(ValueError):
        strassen_multiply([[1, 2, 3]], [[1, 2, 3]], PrimeField(101))


def _map_term(tensor, term, function):
    return tuple(
        tuple(tuple(function(v) if t == term else v for t, v in enumerate(vec)) for vec in row)
        for row in tensor
    )


@pytest.mark.parametrize("cutoff", [1, 8])
@pytest.mark.parametrize("bound", [-(2**31), 2**40, 2**70])
def test_prime_field_accepts_unreduced_entries(cutoff, bound):
    # The int64 fast path must agree with PrimeField semantics, which accept
    # negative and arbitrarily large integers.
    field = PrimeField(2**31 - 1)
    rng = random.Random(bound)
    lo, hi = sorted((0, bound))
    left = [[rng.randint(lo, hi) for _ in range(8)] for _ in range(8)]
    right = [[rng.randint(lo, hi) for _ in range(8)] for _ in range(8)]
    product = BlockPower(strassen(), 3, cutoff=cutoff).evaluate(left, right, field)
    assert_equal(product, naive_multiply(left, right, field), field)
    assert all(0 <= x < field.p for row in product for x in row)


@pytest.mark.parametrize("field", FIELDS)
def test_scaling_coefficients_are_not_counted(field):
    # Rescale one term by 2 on the left and 1/2 on the output: still a valid
    # decomposition, and the scalings must not be charged as multiplications.
    base = strassen()
    seed = RankDecomposition(
        2, 2, 2, 7,
        _map_term(base.left, 0, lambda v: 2 * v),
        base.right,
        _map_term(base.output, 0, lambda v: v / 2),
    )
    seed.verify(field)
    algo = BlockPower(seed, 2)
    rng = random.Random(1)
    left, right = random_matrix(4, 4, rng, field), random_matrix(4, 4, rng, field)
    product, counts = algo.evaluate_counted(left, right, field)
    assert_equal(product, naive_multiply(left, right, field), field)
    assert counts == algo.operation_counts()


def test_operation_counts_with_an_empty_linear_form():
    # An eighth term with an empty left form contributes nothing; the static
    # count must not go negative for it.
    base = strassen()
    zero, one = Fraction(0), Fraction(1)

    def extend(tensor, value):
        return tuple(tuple(tuple(vec) + (value,) for vec in row) for row in tensor)

    seed = RankDecomposition(2, 2, 2, 8, extend(base.left, zero),
                             extend(base.right, one), extend(base.output, zero))
    field = RationalField()
    seed.verify(field)
    for depth in (1, 2):
        algo = BlockPower(seed, depth)
        rng = random.Random(depth)
        n = 2**depth
        left, right = random_matrix(n, n, rng, field), random_matrix(n, n, rng, field)
        product, counts = algo.evaluate_counted(left, right, field)
        assert_equal(product, naive_multiply(left, right, field), field)
        assert counts == algo.operation_counts()


@pytest.mark.parametrize("cutoff", [1, 2, 4, 8])
def test_lean_cost_pairs_with_pure_counts(cutoff):
    # lean_cost models the pure Kronecker power whatever the cutoff, and
    # pure_operation_counts is the matching count for that program.
    algo = BlockPower(strassen(), 3, cutoff=cutoff)
    pure = BlockPower(strassen(), 3)
    assert algo.lean_cost == pure.lean_cost
    assert algo.pure_operation_counts() == pure.operation_counts() == (1674, 343)
    padded = Padded(algo, rows=5, inner=5, columns=5)
    assert padded.pure_operation_counts() == pure.operation_counts()
    if cutoff > 1:
        assert algo.operation_counts() != algo.pure_operation_counts()


def test_demo_reports_cutoff_counts_separately(capsys):
    from mm94 import demo

    demo.main()
    out = capsys.readouterr().out
    assert "cutoff=4: pure power: 2401 multiplications, 12870 additions (Lean powerCost = 122521)" in out
    assert "with cutoff=4: 3136 multiplications, 5520 additions" in out
