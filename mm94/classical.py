"""Classical recursive Strassen multiplication.

The direct implementation of Strassen's 1969 algorithm: split each matrix
into four half-size blocks, compute seven products recursively, and combine
them with 18 block additions.  This is kept independent of the generic
:class:`mm94.algorithm.BlockPower` machinery so the benchmark can compare
the two, even though they are the same bilinear algorithm.

``cutoff`` mirrors the parameter of ``BlockPower``: below that side the
recursion stops and a schoolbook product finishes the job.
"""

from __future__ import annotations

from .algorithm import CountingField, _schoolbook
from .field import Field


def strassen_multiply(left, right, field: Field, cutoff: int = 1):
    """Multiply square matrices of power-of-two side and return the product."""
    n = len(left)
    if n == 0 or n & (n - 1):
        raise ValueError("classical Strassen needs a power-of-two side")
    if len(right) != n or any(len(row) != n for row in left + right):
        raise ValueError("expected square matrices of the same side")
    if cutoff < 1:
        raise ValueError("cutoff must be positive")
    return _rec(left, right, field, cutoff)


def strassen_multiply_counted(left, right, field: Field, cutoff: int = 1):
    """Like :func:`strassen_multiply`, but also return ``(additions, multiplications)``."""
    counting = CountingField(field)
    product = strassen_multiply(left, right, counting, cutoff)
    return product, (counting.additions, counting.multiplications)


def _add(a, b, field):
    return [[field.add(x, y) for x, y in zip(row_a, row_b)] for row_a, row_b in zip(a, b)]


def _sub(a, b, field):
    return [[field.sub(x, y) for x, y in zip(row_a, row_b)] for row_a, row_b in zip(a, b)]


def _rec(left, right, field, cutoff: int):
    n = len(left)
    if n == 1 or n <= cutoff:
        return _schoolbook(left, right, field)
    h = n // 2
    a11 = [row[:h] for row in left[:h]]
    a12 = [row[h:] for row in left[:h]]
    a21 = [row[:h] for row in left[h:]]
    a22 = [row[h:] for row in left[h:]]
    b11 = [row[:h] for row in right[:h]]
    b12 = [row[h:] for row in right[:h]]
    b21 = [row[:h] for row in right[h:]]
    b22 = [row[h:] for row in right[h:]]

    m1 = _rec(_add(a11, a22, field), _add(b11, b22, field), field, cutoff)
    m2 = _rec(_add(a21, a22, field), b11, field, cutoff)
    m3 = _rec(a11, _sub(b12, b22, field), field, cutoff)
    m4 = _rec(a22, _sub(b21, b11, field), field, cutoff)
    m5 = _rec(_add(a11, a12, field), b22, field, cutoff)
    m6 = _rec(_sub(a21, a11, field), _add(b11, b12, field), field, cutoff)
    m7 = _rec(_sub(a12, a22, field), _add(b21, b22, field), field, cutoff)

    c11 = _add(_sub(_add(m1, m4, field), m5, field), m7, field)
    c12 = _add(m3, m5, field)
    c21 = _add(m2, m4, field)
    c22 = _add(_add(_sub(m1, m2, field), m3, field), m6, field)

    out = [[field.zero] * n for _ in range(n)]
    for i in range(h):
        for j in range(h):
            out[i][j] = c11[i][j]
            out[i][h + j] = c12[i][j]
            out[h + i][j] = c21[i][j]
            out[h + i][h + j] = c22[i][j]
    return out
