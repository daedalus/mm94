"""Multiplier arithmetic for the 9/4 bound.

This ports the executable arithmetic of ``Seed`` from
``rdpc/MatrixMultiplicationExponent/Application/ArrayProducts.lean`` (the
namespace around line 955) together with the small numeric helpers it uses:
``ceilRatio``, ``leastWidth``, ``exactFactor`` and ``numerator``.

A ``Seed`` bundles a base side ``b``, a rank ``rank`` of a decomposition of
``b x b x b`` multiplication, a scale ``L`` and a precision ``p``.  Its rate
condition ``L^(4p) <= b^(p+1)`` is what turns a rank bound into

    operations^(4p) <= multiplier^(4p) * size^(9p+1),

i.e. an exponent of ``9/4 + 1/(4p)``.

What is *not* ported: the construction of the 9/4 certificate itself
(``layer``/``selected``/``published`` and the polynomial-method development
under ``SquarePowerRates``).  That certificate has base at least ``2^128``
and a rank far beyond materialisation; deriving it is the research result,
not an executable algorithm at this scale.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math


def ceil_ratio(a: int, b: int) -> int:
    """Port of ``ceilRatio a b = (a+b-1)/b``."""
    if b <= 0:
        raise ValueError("denominator must be positive")
    return (a + b - 1) // b


def least_width(k: int, need: int) -> int:
    """Least ``q`` with ``need <= q^(k+1)`` (port of ``leastWidth``).

    The Lean definition is a well-founded search; here it is binary search
    on the monotone predicate ``q^(k+1) >= need``.
    """
    if need <= 0:
        return 0
    n = k + 1
    hi = 1 << ceil_ratio(need.bit_length(), n)
    lo = 0
    while lo < hi:
        mid = (lo + hi) // 2
        if mid**n >= need:
            hi = mid
        else:
            lo = mid + 1
    return lo


def exact_factor(p: int, a: int, cost: int) -> int:
    """Least ``C`` with ``cost^(4p) <= C^(4p) * a^(9p+1)``.

    Port of ``exactFactor``: the least integer root is taken after the
    ceiling division so that no fractional side bits are lost.
    """
    if p < 1 or a <= 0:
        raise ValueError("p >= 1 and a > 0 required")
    return least_width(4 * p - 1, ceil_ratio(cost ** (4 * p), a ** (9 * p + 1)))


def numerator(T: int, a: int, d: int = 1) -> int:
    """Least ``b`` with ``(T*d)^4 <= b^4 * a^9`` (port of ``numerator``)."""
    if a <= 0:
        raise ValueError("a > 0 required")
    return least_width(3, ceil_ratio((T * d) ** 4, a**9))


def boundary_scale(b: int, rank: int, p: int) -> int:
    """Port of ``boundaryScale b r p``.

    ``max (5*r/(b*b)) (2^((log2 b * (p+1)) / (4*p)))``
    """
    if b <= 0 or p < 1:
        raise ValueError("b > 0 and p >= 1 required")
    log2 = b.bit_length() - 1
    return max(5 * rank // (b * b), 2 ** ((log2 * (p + 1)) // (4 * p)))


def boundary_scale_spec(b: int, rank: int, p: int) -> tuple[int, int]:
    """Return ``(L, check)`` where ``check`` is ``b^(p+1) // L^(4p) >= 1``.

    Mirrors ``boundaryScale_spec``: if ``b*b <= rank`` and
    ``(5*rank)^(4p) <= b^(9p+1)`` then ``4 + rank/(b*b) <= L`` and
    ``L^(4p) <= b^(p+1)``.
    """
    scale = boundary_scale(b, rank, p)
    return scale, b ** (p + 1) // scale ** (4 * p)


def power_bill(b: int, rank: int, depth: int) -> tuple[int, int]:
    """Port of ``powerBill``: ``(cost, area)`` after ``depth`` levels.

    ``cost(d+1) = rank*cost(d) + 6*rank*(b*b)^(d+1)`` and
    ``area(d) = (b*b)^d``.  For square products this is exactly
    ``BlockData.powerCost``.
    """
    cost, area = 1, 1
    for _ in range(depth):
        area *= b * b
        cost = rank * cost + 6 * rank * area
    return cost, area


def lambda_a(a: int) -> Fraction:
    """The explicit diagonal rate bound ``Lambda_a`` from Shpilka's exposition.

    ``Lambda_a = (3a-1)/2 * prod_{i=1}^{a-1} (1 + 1/(3i))``
    (ECCC TR26-281, equation (1.3)).
    """
    if a < 1:
        raise ValueError("a >= 1 required")
    value = Fraction(3 * a - 1, 2)
    for i in range(1, a):
        value *= Fraction(3 * i + 1, 3 * i)
    return value


def lambda_exponent_bound(a: int) -> float:
    """Exponent bound ``3*log(2a-1)/log(Lambda_a)`` from Theorem 1.1."""
    rate = lambda_a(a)
    return 3.0 * math.log(2 * a - 1) / math.log(rate)


@dataclass(frozen=True)
class Seed:
    """A cost certificate, porting the ``Seed`` structure.

    Fields mirror the Lean structure: ``b`` (base side), ``rank``, ``L``
    (scale) and ``p`` (precision).  The Lean structure also carries
    ``data`` (an actual rank decomposition), which is irrelevant to the
    arithmetic ported here.
    """

    b: int
    rank: int
    L: int
    p: int

    def __post_init__(self) -> None:
        if self.p < 1:
            raise ValueError("p >= 1 required")
        if self.b < 256:
            raise ValueError("the Lean Seed requires 256 <= b")
        if self.L < 4:
            raise ValueError("the Lean Seed requires 4 <= L")
        if not self.rank + 1 <= self.b * self.b * self.L:
            raise ValueError("paid: rank + 1 <= b*b*L required")
        if not self.L ** (4 * self.p) <= self.b ** (self.p + 1):
            raise ValueError("rate: L^(4p) <= b^(p+1) required")

    @property
    def unit_cost(self) -> int:
        """Port of ``unitCost``."""
        return max(
            ceil_ratio(7 * self.rank + 2, self.b),
            max(1, ceil_ratio(6 * self.rank, self.L - 1)) + 1,
        )

    @property
    def reserve(self) -> int:
        """Port of ``reserve = ceilRatio (4*b) L``."""
        return ceil_ratio(4 * self.b, self.L)

    @property
    def strips(self) -> int:
        """Port of ``strips = ceilRatio (3*b) (L-3)``."""
        return ceil_ratio(3 * self.b, self.L - 3)

    @property
    def grid_factor(self) -> int:
        """Port of ``gridFactor = 4 * reserve * unitCost``."""
        return 4 * self.reserve * self.unit_cost

    @property
    def panel_reserve(self) -> int:
        """Port of ``panelReserve = ceilRatio (25*b) (8*L)``."""
        return ceil_ratio(25 * self.b, 8 * self.L)

    @property
    def panel_factor(self) -> int:
        """Port of ``panelFactor = panelReserve * unitCost``."""
        return self.panel_reserve * self.unit_cost

    @property
    def factor(self) -> int:
        """Port of ``factor = 4*b*(7*rank+2)``."""
        return 4 * self.b * (7 * self.rank + 2)

    @property
    def overhead(self) -> int:
        """Port of ``overhead = blockOverhead b b b rank``.

        ``blockOverhead`` counts two coefficient operations per rank term and
        output entry: ``2*rank*(b*b + b*b + b*b)``.
        """
        return 2 * self.rank * (self.b * self.b + self.b * self.b + self.b * self.b)

    @property
    def exponent(self) -> Fraction:
        """The exponent certified by the rate condition: ``9/4 + 1/(4p)``."""
        return Fraction(9 * self.p + 1, 4 * self.p)

    def quoted_operations(self, rows: int, inner: int, columns: int, depth: int) -> int:
        """Lean operation count ``powerCost`` for this seed at a given depth."""
        from .algorithm import power_cost

        return power_cost(self.b, self.b, self.b, self.rank, depth)

    def exact_multiplier(self, size: int, cost: int) -> int:
        """Least coefficient for one concrete size (port of ``exactFactor``)."""
        return exact_factor(self.p, size, cost)

    def proves(self, cost: int, size: int, multiplier: int | None = None) -> bool:
        """Check ``cost^(4p) <= multiplier^(4p) * size^(9p+1)``."""
        C = self.factor if multiplier is None else multiplier
        return cost ** (4 * self.p) <= C ** (4 * self.p) * size ** (9 * self.p + 1)
