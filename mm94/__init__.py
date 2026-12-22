"""Python port of the executable core of the 9/4 matrix multiplication development.

See ``README.md`` for what is ported from which Lean module and what is out of
scope.
"""

from .algorithm import BlockPower, CountingField, Padded, RankDecomposition, numpy_matmul, power_cost
from .certificates import naive, strassen
from .classical import strassen_multiply
from .cost import (
    Seed,
    boundary_scale,
    ceil_ratio,
    exact_factor,
    lambda_a,
    lambda_exponent_bound,
    least_width,
    numerator,
    power_bill,
)
from .field import FloatField, PrimeField, RationalField

__all__ = [
    "BlockPower",
    "CountingField",
    "FloatField",
    "Padded",
    "PrimeField",
    "RankDecomposition",
    "RationalField",
    "Seed",
    "boundary_scale",
    "ceil_ratio",
    "exact_factor",
    "lambda_a",
    "lambda_exponent_bound",
    "least_width",
    "naive",
    "numpy_matmul",
    "numerator",
    "power_bill",
    "power_cost",
    "strassen",
    "strassen_multiply",
]
