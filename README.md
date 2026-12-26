# mm94

I, Darío Clavijo can only take credit for prompting several LLMs to make this piece of work.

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
| `mm94/algorithm.py` `BlockPower` | `ProgramConstruction.lean` (`blockPowerAlgorithm`) | The `depth`-th Kronecker power: multiplies `rows^depth × inner^depth` by `inner^depth × columns^depth` matrices with `rank^depth` leaf products. Recursion stops at a configurable `cutoff` side, and the sparse seed schedule is compiled once per evaluation. |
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

Three different counts exist and are reported separately:

* `BlockPower.lean_cost` is the Lean's `powerCost`, a dense straight-line
  program that does not share work between terms. This is the count the paper's
  bound is proved for, and the paper notes its multiplier is "larger than one
  would wish for practical purposes".
  It describes the pure Kronecker power and ignores `cutoff`; compare it with
  `BlockPower.pure_operation_counts()` (the `cutoff=1` counts), which the demo
  prints beside it, not with the hybrid counts of a larger cutoff.
* `BlockPower.operation_counts()` is the exact `(additions, multiplications)`
  of the recursive algorithm as implemented, computed statically from the
  sparse schedule -- timed runs never pay for counting. At `cutoff=1` it equals
  what a counting field measures; for a larger cutoff it counts the hybrid
  (Strassen levels followed by a schoolbook finish).
* `BlockPower.evaluate_counted` runs through a counting field and returns the
  counts it actually performed; it is the reference the static count is tested
  against. `evaluate` returns only the product.

For Strassen at depth 1 (`cutoff=1`): 7 multiplications, 18 additions, versus
`powerCost = 175` in the Lean model.

## Performance notes

`evaluate` is the optimized path:

* the seed's sparse structure is compiled into a schedule once per call;
* each product is folded into its output blocks immediately;
* coefficients `±1` bypass scaling, and the `add`/`mul` methods are bound once
  per loop;
* recursion stops at `cutoff` and finishes with schoolbook;
* for prime fields with `p < 2^31` and numpy installed, leaves and large block
  forms run in int64 with a 15-bit split, so no intermediate overflows.

Measured on GF(2^31-1) with `cutoff=32`: at n=64 the generic block power takes
~2.7 ms against ~48 ms for the hand-written classical Strassen, and the
`cutoff=1` pure algorithm is ~550 ms. The cutoff trades fewer Python recursion
levels for more leaf multiplications; the asymptotic exponent is unchanged.

## Usage

```python
from mm94 import BlockPower, Padded, Seed, strassen, boundary_scale
from mm94.field import RationalField
from fractions import Fraction

field = RationalField()
algo = BlockPower(strassen(), depth=3)          # multiplies 8x8 matrices
A = [[Fraction(i + j) for j in range(8)] for i in range(8)]
B = [[Fraction(i - j) for j in range(8)] for i in range(8)]
C = algo.evaluate(A, B, field)                  # C == A · B
adds, muls = algo.operation_counts()            # exact counts, no counting field
C, (adds, muls) = algo.evaluate_counted(A, B, field)  # counts measured instead

tuned = BlockPower(strassen(), depth=3, cutoff=4)     # schoolbook below 4x4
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
python -m mm94.benchmark --max-depth 9 --repeats 1
```

The benchmark verifies each product before timing it, and compares four
implementations:

* `strassen_generic` -- the generic `BlockPower` construction with Strassen's
  rank-7 seed at depth `d` (optimized path, `--cutoff` default 32);
* `strassen_classical` -- the classical recursive Strassen algorithm
  (`mm94/classical.py`), written independently, with the same cutoff;
* `numpy` -- vectorised matrix multiplication (`numpy_matmul`);
* `schoolbook` -- the naive triple loop.

It runs in two tracks (`--track both|integer|float`):

* `integer` -- GF(2³¹−1), exact: products are compared exactly and the numpy
  arm is an exact modular int64 product;
* `float` -- float64, approximate: products are compared with a relative
  tolerance and the numpy arm is a plain BLAS product.

The two Strassen rows are the same bilinear algorithm, so their product and
addition counts agree exactly in both tracks, which cross-checks the generic
machinery against the classical formulation. With `--cutoff 1` the counts are
the pure tensor-power ones (7/18, 49/198, 343/1674, ...). Pass `--cutoff 1` to
see the unoptimized pure algorithm.

## Layout

```
mm94/
  mm94/
    field.py         # Field protocol, Q, GF(p) and float64
    algorithm.py     # RankDecomposition, BlockPower, Padded, powerCost
    certificates.py  # Strassen and schoolbook decompositions
    cost.py          # Seed multiplier arithmetic, exact integer helpers
    classical.py     # classical recursive Strassen (1969)
    benchmark.py     # python -m mm94.benchmark
    demo.py          # python -m mm94.demo
  tests/
    test_mm94.py
```
