"""Small field hierarchy used by the port.

The Lean development defines a bundled field structure (see ``Field`` in
``rdpc/Paper.lean``).  The algorithms only ever use ``zero``/``one`` and the
five operations below, so a light protocol is enough here.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Protocol, TypeVar, runtime_checkable

T = TypeVar("T")


@runtime_checkable
class Field(Protocol[T]):
    """Minimal interface of a field, matching the Lean ``Field`` bundle."""

    zero: T
    one: T

    def add(self, x: T, y: T) -> T: ...
    def sub(self, x: T, y: T) -> T: ...
    def neg(self, x: T) -> T: ...
    def mul(self, x: T, y: T) -> T: ...
    def inv(self, x: T) -> T: ...
    def of_rational(self, x) -> T: ...
    def is_zero(self, x: T) -> bool: ...
    def eq(self, x: T, y: T) -> bool: ...


class RationalField:
    """The field of rational numbers, used for the worked examples."""

    zero = Fraction(0)
    one = Fraction(1)

    def add(self, x: Fraction, y: Fraction) -> Fraction:
        return x + y

    def sub(self, x: Fraction, y: Fraction) -> Fraction:
        return x - y

    def neg(self, x: Fraction) -> Fraction:
        return -x

    def mul(self, x: Fraction, y: Fraction) -> Fraction:
        return x * y

    def inv(self, x: Fraction) -> Fraction:
        return 1 / x

    def of_rational(self, x) -> Fraction:
        return Fraction(x)

    def is_zero(self, x: Fraction) -> bool:
        return x == 0

    def eq(self, x: Fraction, y: Fraction) -> bool:
        return x == y


class PrimeField:
    """The prime field ``GF(p)`` for a prime ``p``."""

    def __init__(self, p: int) -> None:
        if p < 2:
            raise ValueError("a prime field needs p >= 2")
        self.p = p
        self.zero = 0
        self.one = 1 % p

    def _reduce(self, x: int) -> int:
        return x % self.p

    def add(self, x: int, y: int) -> int:
        return (x + y) % self.p

    def sub(self, x: int, y: int) -> int:
        return (x - y) % self.p

    def neg(self, x: int) -> int:
        return (-x) % self.p

    def mul(self, x: int, y: int) -> int:
        return (x * y) % self.p

    def inv(self, x: int) -> int:
        if x % self.p == 0:
            raise ZeroDivisionError("inverse of zero in a field")
        return pow(x, -1, self.p)

    def of_rational(self, x) -> int:
        """Embed a rational number, e.g. a tensor coefficient, into GF(p)."""
        from fractions import Fraction

        value = Fraction(x)
        return value.numerator % self.p * pow(value.denominator % self.p, -1, self.p) % self.p

    def is_zero(self, x: int) -> bool:
        return x % self.p == 0

    def eq(self, x: int, y: int) -> bool:
        return (x - y) % self.p == 0

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"GF({self.p})"


class FloatField:
    """Double-precision floating point, for the approximate benchmark track.

    Not a field in the mathematical sense (rounding, and inverses of zero are
    undefined), but it provides the operation interface the algorithms use.
    Equality is exact; callers comparing results should use a tolerance.
    """

    zero = 0.0
    one = 1.0

    def add(self, x: float, y: float) -> float:
        return x + y

    def sub(self, x: float, y: float) -> float:
        return x - y

    def neg(self, x: float) -> float:
        return -x

    def mul(self, x: float, y: float) -> float:
        return x * y

    def inv(self, x: float) -> float:
        if x == 0.0:
            raise ZeroDivisionError("inverse of zero in a field")
        return 1.0 / x

    def of_rational(self, x) -> float:
        return float(x)

    def is_zero(self, x: float) -> bool:
        return x == 0.0

    def eq(self, x: float, y: float) -> bool:
        return x == y

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return "float64"
