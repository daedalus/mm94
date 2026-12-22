# mm94

Python port of the executable core of

> Jon Chesterfield, *Computing matrix multiplication with exponent nine fourths* (2026),
> <https://rdpc.ai/ComputingMatrixMultiplicationWithExponentNineFourths/> ·
> <https://github.com/rdpcai/ComputingMatrixMultiplicationWithExponentNineFourths>

The paper is a fully formalized Lean 4 development. It compiles, for a field `F`,
a precision `p` and dimensions `m k n`, an arithmetic program for `m×k · k×n`
matrix multiplication, and proves

    (additions + multiplications)^(4p) ≤ multiplier^(4p) · max(m,k,n)^(9p+1),

i.e. an exponent of `9/4 + 1/(4p)`. This package ports the parts of that
development that are executable at ordinary scale.

## What is ported

| Python | Lean source | Content |
|---|---|---|
| `mm94/algorithm.py` `RankDecomposition` | `ProgramConstruction/BlockData.lean` (`MatrixRankDecomposition`) | A length-`r` decomposition of the matrix multiplication tensor `T_{rows,columns,inner}`, with an exact trilinear-identity check. |
| `mm94/algorithm.py` `BlockPower` | `ProgramConstruction.lean` (`blockPowerAlgorithm`) | The `depth`-th Kronecker power: multiplies `rows^depth × inner^depth` by `inner^depth × columns^depth` matrices with `rank^depth` leaf products. |
| `mm94/algorithm.py` `Padded` | `ProgramConstruction.lean` (`padAlgorithm`) | Restriction of a larger algorithm to an arbitrary smaller rectangle. |
| `mm94/algorithm.py` `power_cost` | `ProgramConstruction/BlockData.lean` (`powerCost`) | The Lean operation count `c(d+1) = r·c(d) + 2r((rc)^(d+1)+(ri)^(d+1)+(ci)^(d+1))`. |
| `mm94/cost.py` `Seed`, `boundary_scale`, `unit_cost`, `reserve`, `grid_factor`, `panel_factor`, `factor`, `overhead` | `Application/ArrayProducts.lean`, `Seed` namespace | The multiplier arithmetic and the rate condition `L^(4p) ≤ b^(p+1)` that yields the exponent `9/4 + 1/(4p)`. |
| `mm94/cost.py` `exact_factor`, `numerator`, `least_width`, `ceil_ratio`, `power_bill` | same file (`exactFactor`, `numerator`, `leastWidth`, `ceilRatio`, `powerBill`) | Exact integer root/ceiling arithmetic used to state the bound with no rounding loss. |
| `mm94/cost.py` `lambda_a`, `lambda_exponent_bound` | not in the Lean paper | The explicit diagonal rate bound `Λ_a` and exponent `3·log(2a-1)/log(Λ_a)` from Shpilka's exposition (ECCC TR26-281), useful for concrete numbers. |

`mm94/certificates.py` contains two concrete rank decompositions that make the
machinery runnable: the schoolbook `n³` decomposition and Strassen's rank-7
decomposition of `2×2×2` multiplication.

## What is not ported, and why

The 9/4 *certificate* itself is not constructed. In the Lean source it is
produced by `layer`/`selected`/`published` from the polynomial-method
development under `SquarePowerRates/` (tens of megabytes of proof). Its base
side is at least `2^128` and its rank is far larger, so no explicit coefficient
table can exist; the Lean itself keeps the data behind `Thunk`s and only ever
computes bounds from it. Reproducing that construction is the research result
of the paper, not an executable algorithm at this scale. This port supplies the
machinery that consumes such a certificate, plus the exact integer arithmetic
that states the resulting bound.

## Operation counts

Two different counts exist and are reported separately:

* `BlockPower.lean_cost` is the Lean's `powerCost`, a dense straight-line
  program that does not share work between terms. This is the count the paper's
  bound is proved for, and the paper notes its multiplier is "larger than one
  would wish for practical purposes".
* The `(additions, multiplications)` returned by `evaluate` are the operations
  actually performed by the recursive evaluation implemented here, with
  multiplication by compile-time coefficients treated as free (the standard
  bilinear model). The leaf count `rank^depth` is exact.

For Strassen at depth 1: 7 multiplications, 18 additions practically, versus
`powerCost = 175` in the Lean model.

## Usage

```python
from mm94 import BlockPower, Padded, Seed, strassen, boundary_scale
from mm94.field import RationalField
from fractions import Fraction

field = RationalField()
algo = BlockPower(strassen(), depth=3)          # multiplies 8x8 matrices
A = [[Fraction(i + j) for j in range(8)] for i in range(8)]
B = [[Fraction(i - j) for j in range(8)] for i in range(8)]
C, (adds, muls) = algo.evaluate(A, B, field)    # C == A · B

small = Padded(BlockPower(strassen(), 2), rows=3, inner=3, columns=3)

b, rank, p = 256, 4096, 2
L = boundary_scale(b, rank, p)
seed = Seed(b=b, rank=rank, L=L, p=p)
print(seed.exponent)                            # 19/8 == 9/4 + 1/(4p)
```

Run the demonstrations and tests:

```sh
python -m mm94.demo
python -m pytest -q
```

Benchmark the algorithms on random matrices of increasing size:

```sh
python -m mm94.benchmark --max-depth 4 --repeats 3
```

The benchmark verifies each product against schoolbook multiplication before
timing it, and compares three implementations:

* `strassen_generic` -- the generic `BlockPower` construction with Strassen's
  rank-7 seed at depth `d`;
* `strassen_classical` -- the classical recursive Strassen algorithm
  (`mm94/classical.py`), written independently;
* `schoolbook` -- the naive triple loop.

The first two are the same bilinear algorithm, so their product and addition
counts agree exactly (7/18, 49/198, 343/1674, ...), which cross-checks the
generic machinery against the classical formulation; the generic version pays
a constant overhead per level. At these sizes all of them trail schoolbook in
pure Python -- the port measures the construction, not a tuned implementation.

## Layout

```
mm94/
  mm94/
    field.py         # Field protocol, Q and GF(p)
    algorithm.py     # RankDecomposition, BlockPower, Padded, powerCost
    certificates.py  # Strassen and schoolbook decompositions
    cost.py          # Seed multiplier arithmetic, exact integer helpers
    classical.py     # classical recursive Strassen (1969)
    benchmark.py     # python -m mm94.benchmark
    demo.py          # python -m mm94.demo
  tests/
    test_mm94.py
```
