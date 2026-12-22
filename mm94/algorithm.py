"""Matrix algorithms built from rank decompositions of the matrix product.

This ports the executable core of
``rdpc/MatrixMultiplicationExponent/ProgramConstruction.lean``:

* ``MatrixRankDecomposition`` -- a length-``rank`` decomposition of the
  matrix multiplication tensor ``T_{rows, columns, inner}``;
* ``blockPowerAlgorithm`` -- the ``depth``-th Kronecker power, which
  multiplies ``rows^depth x inner^depth`` by ``inner^depth x columns^depth``
  matrices;
* ``padAlgorithm`` -- restriction to a smaller rectangle.

and the cost formula ``BlockData.powerCost`` from
``rdpc/MatrixMultiplicationExponent/ProgramConstruction/BlockData.lean``.

The Lean program compiler is a straight-line arithmetic program over the
coefficient table.  Here the same bilinear algorithm is evaluated
recursively; the number of leaf multiplications is exact and the additions
are counted while the algorithm runs.
"""

from __future__ import annotations

from dataclasses import dataclass

from .field import Field

Matrix = list[list]


def _zeros(rows: int, columns: int, zero):
    return [[zero for _ in range(columns)] for _ in range(rows)]


def _split(matrix: Matrix, row_blocks: int, col_blocks: int, rows: int, columns: int):
    """Split ``matrix`` into ``row_blocks x col_blocks`` blocks of shape rows x columns.

    The index map is the mixed-radix bijection
    ``(a, i, b, j) -> (a*rows + i, b*columns + j)``; in array terms this is a
    reshape to ``(row_blocks, rows, col_blocks, columns)`` with the middle
    axes swapped.
    """
    out = []
    for a in range(row_blocks):
        strip = matrix[a * rows:(a + 1) * rows]
        out.append([
            [row[b * columns:(b + 1) * columns] for row in strip]
            for b in range(col_blocks)
        ])
    return out


def _assemble(blocks: list[list[Matrix]], rows: int, columns: int) -> Matrix:
    """Inverse of :func:`_split`: concatenate blocks vertically and horizontally."""
    out = []
    for block_row in blocks:
        for i in range(rows):
            out.append([x for block in block_row for x in block[i]])
    return out


class CountingField:
    """Wrap a field and count ``add`` and ``mul`` calls.

    This mirrors the Lean ``CountingField`` in ``rdpc/Paper.lean``.  Scaling
    by a coefficient is routed through :meth:`scale` so that it is not
    charged as a field multiplication (the usual bilinear model).
    """

    def __init__(self, field: Field) -> None:
        self.field = field
        self.additions = 0
        self.multiplications = 0
        self.zero = field.zero
        self.one = field.one

    def add(self, x, y):
        self.additions += 1
        return self.field.add(x, y)

    def sub(self, x, y):
        self.additions += 1
        return self.field.sub(x, y)

    def neg(self, x):
        return self.field.neg(x)

    def mul(self, x, y):
        self.multiplications += 1
        return self.field.mul(x, y)

    def scale(self, coefficient, x):
        # Multiplication by a compile-time constant: free in the bilinear
        # model, but the constant must be embedded in the target field first
        # (a rational coefficient is not an element of GF(p) as-is).
        return self.field.mul(self.field.of_rational(coefficient), x)

    def inv(self, x):
        return self.field.inv(x)

    def of_rational(self, x):
        return self.field.of_rational(x)

    def is_zero(self, x) -> bool:
        return self.field.is_zero(x)

    def eq(self, x, y) -> bool:
        return self.field.eq(x, y)


@dataclass(frozen=True)
class RankDecomposition:
    """A rank decomposition of ``T_{rows, columns, inner}``.

    ``left[a][b]``, ``right[b][c]`` and ``output[a][c]`` are coefficient
    vectors of length ``rank``.  The tensor identity is

        T = sum_t left_t (x) right_t (x) output_t,

    checked by :meth:`verify`.
    """

    rows: int
    columns: int
    inner: int
    rank: int
    left: tuple[tuple[tuple, ...], ...]   # [rows][inner][rank]
    right: tuple[tuple[tuple, ...], ...]  # [inner][columns][rank]
    output: tuple[tuple[tuple, ...], ...]  # [rows][columns][rank]

    @staticmethod
    def build(rows, columns, inner, rank, left, right, output) -> "RankDecomposition":
        def freeze(x):
            return tuple(tuple(tuple(term) for term in row) for row in x)

        return RankDecomposition(rows, columns, inner, rank,
                                 freeze(left), freeze(right), freeze(output))

    def verify(self, field: Field) -> None:
        """Check the trilinear identity with independent indices on each leg."""
        for i in range(self.rows):
            for l in range(self.inner):
                for j in range(self.columns):
                    for i2 in range(self.rows):
                        for l2 in range(self.inner):
                            for j2 in range(self.columns):
                                total = field.zero
                                for t in range(self.rank):
                                    term = field.mul(
                                        field.mul(
                                            field.of_rational(self.left[i][l][t]),
                                            field.of_rational(self.right[l2][j][t]),
                                        ),
                                        field.of_rational(self.output[i2][j2][t]),
                                    )
                                    total = field.add(total, term)
                                expected = (
                                    field.one if (i, l, j) == (i2, l2, j2) else field.zero
                                )
                                if not field.eq(total, expected):
                                    raise ValueError(
                                        f"not a rank decomposition: sum_t A{ (i, l) } B{ (l2, j) } "
                                        f"C{ (i2, j2) } = {total}, expected {expected}"
                                    )


def power_cost(rows: int, columns: int, inner: int, rank: int, depth: int) -> int:
    """Port of ``BlockData.powerCost``.

    ``powerCost e = rank * powerCost (e-1)
              + 2*rank*((rows*columns)^e + (rows*inner)^e + (columns*inner)^e)``
    with ``powerCost 0 = 1``; this is the Lean's operation count for the
    depth-``depth`` block program.
    """
    cost = 1
    rc = rows * columns
    ri = rows * inner
    ci = columns * inner
    for e in range(1, depth + 1):
        cost = rank * cost + 2 * rank * (rc**e + ri**e + ci**e)
    return cost


@dataclass(frozen=True)
class BlockPower:
    """The ``depth``-th power of a rank decomposition (``blockPowerAlgorithm``)."""

    base: RankDecomposition
    depth: int

    def __post_init__(self) -> None:
        if self.depth < 0:
            raise ValueError("depth must be nonnegative")

    @property
    def rows(self) -> int:
        return self.base.rows**self.depth

    @property
    def inner(self) -> int:
        return self.base.inner**self.depth

    @property
    def columns(self) -> int:
        return self.base.columns**self.depth

    @property
    def multiplications(self) -> int:
        return self.base.rank**self.depth

    @property
    def lean_cost(self) -> int:
        return power_cost(self.base.rows, self.base.columns, self.base.inner,
                          self.base.rank, self.depth)

    def evaluate(self, left: Matrix, right: Matrix, field: Field,
                 counting: CountingField | None = None):
        """Multiply ``left`` (rows x inner) by ``right`` (inner x columns).

        Returns the product.  If ``counting`` is supplied its counters hold
        the number of additions and multiplications performed.
        """
        if len(left) != self.rows or len(right) != self.inner:
            raise ValueError("matrix shapes do not match the algorithm")
        if counting is None:
            counting = CountingField(field)
        result = self._eval(left, right, counting, self.depth)
        return result, (counting.additions, counting.multiplications)

    def _eval(self, left: Matrix, right: Matrix, field: CountingField, depth: int) -> Matrix:
        if depth == 0:
            return [[field.mul(left[0][0], right[0][0])]]

        base = self.base
        sub_rows = base.rows ** (depth - 1)
        sub_inner = base.inner ** (depth - 1)
        sub_columns = base.columns ** (depth - 1)

        left_blocks = _split(left, base.rows, base.inner, sub_rows, sub_inner)
        right_blocks = _split(right, base.inner, base.columns, sub_inner, sub_columns)

        products = []
        for t in range(base.rank):
            lform = self._linear_form(
                left_blocks, base.left, base.rows, base.inner, t,
                sub_rows, sub_inner, field,
            )
            rform = self._linear_form(
                right_blocks, base.right, base.inner, base.columns, t,
                sub_inner, sub_columns, field,
            )
            products.append(self._eval(lform, rform, field, depth - 1))

        out_blocks = [
            [None for _ in range(base.columns)]
            for _ in range(base.rows)
        ]
        for a in range(base.rows):
            for c in range(base.columns):
                acc = None
                for t in range(base.rank):
                    coefficient = base.output[a][c][t]
                    if field.is_zero(coefficient):
                        continue
                    acc = self._accumulate(acc, products[t], coefficient,
                                           sub_rows, sub_columns, field)
                out_blocks[a][c] = acc if acc is not None else _zeros(sub_rows, sub_columns, field.zero)
        return _assemble(out_blocks, sub_rows, sub_columns)

    @staticmethod
    def _accumulate(acc, block, coefficient, rows, columns, field):
        """Add ``coefficient * block`` to ``acc`` (allocating ``acc`` if needed).

        Coefficients ``+1`` and ``-1`` are routed through ``add``/``sub``
        directly, avoiding an intermediate scaled matrix.
        """
        if acc is None:
            return [
                [field.scale(coefficient, block[i][j]) for j in range(columns)]
                for i in range(rows)
            ]
        embedded = field.of_rational(coefficient)
        if field.eq(embedded, field.one):
            for i in range(rows):
                row, extra = acc[i], block[i]
                for j in range(columns):
                    row[j] = field.add(row[j], extra[j])
        elif field.eq(embedded, field.neg(field.one)):
            for i in range(rows):
                row, extra = acc[i], block[i]
                for j in range(columns):
                    row[j] = field.sub(row[j], extra[j])
        else:
            for i in range(rows):
                row, extra = acc[i], block[i]
                for j in range(columns):
                    row[j] = field.add(row[j], field.scale(coefficient, extra[j]))
        return acc

    @staticmethod
    def _linear_form(blocks, coefficients, outer, count, term, rows, columns, field):
        """Sum ``coefficients[a][b][term] * blocks[a][b]`` over the outer grid.

        The first nonzero summand initializes the accumulator, so the number
        of additions is one less than the number of nonzero coefficients --
        the same count as the classical formulation.
        """
        acc = None
        for a in range(outer):
            for b in range(count):
                coefficient = coefficients[a][b][term]
                if field.is_zero(coefficient):
                    continue
                acc = BlockPower._accumulate(acc, blocks[a][b], coefficient,
                                             rows, columns, field)
        return acc if acc is not None else _zeros(rows, columns, field.zero)


@dataclass(frozen=True)
class Padded:
    """Restriction of a larger algorithm to ``rows x inner x columns``.

    Port of ``ProgramConstruction.padAlgorithm``: inputs and outputs are
    cropped, the underlying program and its counts are unchanged.
    """

    algorithm: BlockPower
    rows: int
    inner: int
    columns: int

    def __post_init__(self) -> None:
        if not (1 <= self.rows <= self.algorithm.rows):
            raise ValueError("rows out of range")
        if not (1 <= self.inner <= self.algorithm.inner):
            raise ValueError("inner out of range")
        if not (1 <= self.columns <= self.algorithm.columns):
            raise ValueError("columns out of range")

    @property
    def multiplications(self) -> int:
        return self.algorithm.multiplications

    @property
    def lean_cost(self) -> int:
        return self.algorithm.lean_cost

    def evaluate(self, left: Matrix, right: Matrix, field: Field,
                 counting: CountingField | None = None):
        big_left = [
            [left[i][j] if (i < self.rows and j < self.inner) else field.zero
             for j in range(self.algorithm.inner)]
            for i in range(self.algorithm.rows)
        ]
        big_right = [
            [right[i][j] if (i < self.inner and j < self.columns) else field.zero
             for j in range(self.algorithm.columns)]
            for i in range(self.algorithm.inner)
        ]
        product, counts = self.algorithm.evaluate(big_left, big_right, field, counting)
        cropped = [[product[i][j] for j in range(self.columns)] for i in range(self.rows)]
        return cropped, counts
