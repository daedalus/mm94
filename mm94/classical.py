"""Classical recursive Strassen multiplication.

The direct implementation of Strassen's 1969 algorithm: split each matrix
into four half-size blocks, compute seven products recursively, and combine
them with 18 block additions.  This is kept independent of the generic
:class:`mm94.algorithm.BlockPower` machinery so the benchmark can compare
the two, even though they are the same bilinear algorithm.
"""

from __future__ import annotations

from .algorithm import CountingField
from .field import Field


def strassen_multiply(left, right, field: Field):
    """Multiply square matrices of power-of-two side.

    Returns ``(product, (additions, multiplications))``.
    """
    n = len(left)
    if n == 0 or n & (n - 1):
        raise ValueError("classical Strassen needs a power-of-two side")
    if len(right) != n or any(len(row) != n for row in left + right):
        raise ValueError("expected square matrices of the same side")
    counting = CountingField(field)
    product = _rec(left, right, counting)
    return product, (counting.additions, counting.multiplications)


def _add(a, b, field):
    return [[field.add(x, y) for x, y in zip(row_a, row_b)] for row_a, row_b in zip(a, b)]


def _sub(a, b, field):
    return [[field.sub(x, y) for x, y in zip(row_a, row_b)] for row_a, row_b in zip(a, b)]


def _rec(left, right, field: CountingField):
    n = len(left)
    if n == 1:
        return [[field.mul(left[0][0], right[0][0])]]
    h = n // 2
    a11 = [row[:h] for row in left[:h]]
    a12 = [row[h:] for row in left[:h]]
    a21 = [row[:h] for row in left[h:]]
    a22 = [row[h:] for row in left[h:]]
    b11 = [row[:h] for row in right[:h]]
    b12 = [row[h:] for row in right[:h]]
    b21 = [row[:h] for row in right[h:]]
    b22 = [row[h:] for row in right[h:]]

    m1 = _rec(_add(a11, a22, field), _add(b11, b22, field), field)
    m2 = _rec(_add(a21, a22, field), b11, field)
    m3 = _rec(a11, _sub(b12, b22, field), field)
    m4 = _rec(a22, _sub(b21, b11, field), field)
    m5 = _rec(_add(a11, a12, field), b22, field)
    m6 = _rec(_sub(a21, a11, field), _add(b11, b12, field), field)
    m7 = _rec(_sub(a12, a22, field), _add(b21, b22, field), field)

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
