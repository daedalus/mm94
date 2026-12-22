"""Concrete rank decompositions used by the examples and tests.

* :func:`naive` -- the schoolbook ``n x n x n`` decomposition of rank ``n^3``.
* :func:`strassen` -- Strassen's seven-product decomposition of ``2 x 2 x 2``,
  the smallest nontrivial seed and the one used to exercise the block-power
  machinery end to end.

The 9/4 seed used by the paper is not constructed here: in the Lean source it
comes from a polynomial-method certificate whose base is at least ``2^128``
(see ``Seed.published`` in ``Application/ArrayProducts.lean``), so it cannot
be materialised.  This package ports the machinery that consumes such a
certificate.
"""

from __future__ import annotations

from fractions import Fraction

from .algorithm import RankDecomposition


def naive(n: int) -> RankDecomposition:
    """The ``n^3``-term decomposition of ``n x n x n`` multiplication."""
    rank = n * n * n
    left = [[[Fraction(0)] * rank for _ in range(n)] for _ in range(n)]
    right = [[[Fraction(0)] * rank for _ in range(n)] for _ in range(n)]
    output = [[[Fraction(0)] * rank for _ in range(n)] for _ in range(n)]
    t = 0
    for i in range(n):
        for j in range(n):
            for k in range(n):
                left[i][j][t] = Fraction(1)
                right[j][k][t] = Fraction(1)
                output[i][k][t] = Fraction(1)
                t += 1
    return RankDecomposition.build(n, n, n, rank, left, right, output)


def strassen() -> RankDecomposition:
    """Strassen's rank-7 decomposition of ``2 x 2 x 2`` multiplication.

    With inputs ``a`` (2x2) and ``b`` (2x2) the seven products are

        t0 = (a00+a11)(b00+b11)      t4 = (a00+a01) b11
        t1 = (a10+a11) b00           t5 = (a10-a00)(b00+b01)
        t2 = a00 (b01-b11)           t6 = (a01-a11)(b10+b11)
        t3 = a11 (b10-b00)

    and the outputs are

        c00 = t0+t3-t4+t6   c01 = t2+t4
        c10 = t1+t3         c11 = t0-t1+t2+t5
    """
    z, o, m = Fraction(0), Fraction(1), Fraction(-1)
    # left[i][l], right[l][j], output[i][k], each a length-7 coefficient vector.
    left = [
        [(o, z, o, z, o, m, z), (z, z, z, z, o, z, o)],
        [(z, o, z, z, z, o, z), (o, o, z, o, z, z, m)],
    ]
    right = [
        [(o, o, z, m, z, o, z), (z, z, o, z, z, o, z)],
        [(z, z, z, o, z, z, o), (o, z, m, z, o, z, o)],
    ]
    output = [
        [(o, z, z, o, m, z, o), (z, z, o, z, o, z, z)],
        [(z, o, z, o, z, z, z), (o, m, o, z, z, o, z)],
    ]
    # left[i][l], right[l][j], output[i][j] as above.
    return RankDecomposition.build(2, 2, 2, 7, left, right, output)
