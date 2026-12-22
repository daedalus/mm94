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

Implementation notes
--------------------
* The sparse structure of the seed is compiled once per evaluation into a
  schedule, so nodes never rescan zero coefficients.
* Each product is accumulated into its output blocks as soon as it is
  produced (no intermediate product array).
* Recursion stops at a configurable ``cutoff`` side and finishes with a
  schoolbook product.
* ``operation_counts`` computes the exact addition and multiplication
  counts statically, so timed runs never pay for a counting field.
* For prime fields with ``p < 2^31`` and numpy installed, the leaf product
  and large block forms run vectorised in int64 (with a 15-bit split so no
  intermediate overflows).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

from .field import Field, FloatField, PrimeField

try:  # numpy is optional: it only accelerates prime-field work
    import numpy as np
except ImportError:  # pragma: no cover - depends on the environment
    np = None

Matrix = list[list]

# Above this many entries a block sum is worth handing to numpy.
_VECTORIZE_AREA = 1024
# Inner dimensions up to this are safe for the split int64 leaf product.
_VECTORIZE_INNER = 1024
# Split width for exact int64 modular matrix multiplication.
_SPLIT_BITS = 15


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


def _schoolbook(left: Matrix, right: Matrix, field: Field) -> Matrix:
    rows, inner, columns = len(left), len(right), len(right[0])
    out = [[field.zero] * columns for _ in range(rows)]
    for i in range(rows):
        row = left[i]
        out_row = out[i]
        for j in range(columns):
            if inner == 0:
                continue
            acc = field.mul(row[0], right[0][j])
            for l in range(1, inner):
                acc = field.add(acc, field.mul(row[l], right[l][j]))
            out_row[j] = acc
    return out


def _vectorizable(field: Field) -> bool:
    """Whether int64 numpy arithmetic is exact for this field."""
    return (
        np is not None
        and isinstance(field, PrimeField)
        and field.p < 2**31
    )


def _numpy_float(field: Field) -> bool:
    """Whether numpy float64 (and therefore BLAS) can be used for this field."""
    return np is not None and isinstance(field, FloatField)


def _schoolbook_numpy(left: Matrix, right: Matrix, field: PrimeField) -> Matrix:
    """Exact modular matrix product in int64, splitting one operand in 15 bits.

    ``A @ B_lo`` and ``A @ B_hi`` have entries below ``2^31 * 2^16 * inner``,
    which stays inside int64 for ``inner <= 1024``; the two halves are then
    recombined modulo ``p``.
    """
    p = field.p
    a = np.asarray(left, dtype=np.int64)
    b = np.asarray(right, dtype=np.int64)
    low = b & ((1 << _SPLIT_BITS) - 1)
    high = b >> _SPLIT_BITS
    product = (a @ low + ((a @ high) % p) * (1 << _SPLIT_BITS)) % p
    return product.tolist()


def numpy_matmul(left: Matrix, right: Matrix, field: Field) -> Matrix:
    """Exact modular matrix product on the numpy int64 path.

    Performs the same scalar operations as :func:`_schoolbook`; requires
    numpy and a prime field with ``p < 2^31``.  For :class:`FloatField` it is
    a plain float64 product (BLAS).  Used as an independent reference arm by
    the benchmark.
    """
    if _numpy_float(field):
        a = np.asarray(left, dtype=np.float64)
        b = np.asarray(right, dtype=np.float64)
        return (a @ b).tolist()
    if not _vectorizable(field):
        raise ValueError(
            "numpy_matmul needs numpy and either float64 or a prime field with p < 2^31"
        )
    return _schoolbook_numpy(left, right, field)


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


class CountingField:
    """Wrap a field and count ``add`` and ``mul`` calls.

    Mirrors the Lean ``CountingField`` in ``rdpc/Paper.lean``.  Scaling by a
    coefficient is routed through :meth:`scale` so it is not charged as a
    field multiplication (the usual bilinear model).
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
class _Schedule:
    """Sparse per-term coefficient lists of a seed."""

    left: tuple[tuple[tuple[int, int, object], ...], ...]   # [term] -> (a, b, coefficient)
    right: tuple[tuple[tuple[int, int, object], ...], ...]  # [term] -> (b, c, coefficient)
    output: tuple[tuple[tuple[int, int, object], ...], ...]  # [term] -> (a, c, coefficient)

    @staticmethod
    def compile(decomposition: RankDecomposition) -> "_Schedule":
        base = decomposition
        left, right, output = [], [], []
        for t in range(base.rank):
            left.append(tuple(
                (a, b, base.left[a][b][t])
                for a in range(base.rows)
                for b in range(base.inner)
                if base.left[a][b][t] != 0
            ))
            right.append(tuple(
                (b, c, base.right[b][c][t])
                for b in range(base.inner)
                for c in range(base.columns)
                if base.right[b][c][t] != 0
            ))
            output.append(tuple(
                (a, c, base.output[a][c][t])
                for a in range(base.rows)
                for c in range(base.columns)
                if base.output[a][c][t] != 0
            ))
        return _Schedule(tuple(left), tuple(right), tuple(output))


@dataclass(frozen=True)
class BlockPower:
    """The ``depth``-th power of a rank decomposition (``blockPowerAlgorithm``).

    ``cutoff`` is the largest matrix side at which the recursion is replaced
    by a schoolbook product (``cutoff=1`` is the pure Kronecker power).
    """

    base: RankDecomposition
    depth: int
    cutoff: int = 1

    def __post_init__(self) -> None:
        if self.depth < 0:
            raise ValueError("depth must be nonnegative")
        if self.cutoff < 1:
            raise ValueError("cutoff must be positive")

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
        return self.operation_counts()[1]

    @property
    def lean_cost(self) -> int:
        """The Lean ``powerCost`` of the pure Kronecker power.

        It ignores ``cutoff``: compare it with :meth:`pure_operation_counts`,
        not with :meth:`operation_counts`, which counts the hybrid algorithm
        whenever ``cutoff > 1``.
        """
        return power_cost(self.base.rows, self.base.columns, self.base.inner,
                          self.base.rank, self.depth)

    def pure_operation_counts(self) -> tuple[int, int]:
        """``operation_counts`` of the pure power (``cutoff=1``), the program
        :attr:`lean_cost` describes."""
        return replace(self, cutoff=1).operation_counts()

    # ------------------------------------------------------------------ counts

    def operation_counts(self) -> tuple[int, int]:
        """Exact ``(additions, multiplications)`` of this algorithm.

        Follows the recursive structure: at every level each term pays
        ``nnz-1`` block additions to form its left and right linear form, each
        output block pays one addition per term after the first, and the
        ``rank`` subproblems recurse.  At the cutoff the count is schoolbook.
        """
        base = self.base
        schedule = _Schedule.compile(base)
        left_nz = [len(terms) for terms in schedule.left]
        right_nz = [len(terms) for terms in schedule.right]
        # Additions for one output block are (number of contributing terms - 1).
        output_nz = sum(
            max(0, sum(1 for t in range(base.rank) if base.output[a][c][t] != 0) - 1)
            for a in range(base.rows)
            for c in range(base.columns)
        )
        cutoff = self.cutoff

        def counts(rows: int, inner: int, columns: int, depth: int) -> tuple[int, int]:
            if depth == 0 or max(rows, inner, columns) <= cutoff:
                multiplications = rows * inner * columns
                additions = rows * columns * (inner - 1) if inner else 0
                return additions, multiplications
            sub_rows = rows // base.rows
            sub_inner = inner // base.inner
            sub_columns = columns // base.columns
            additions = output_nz * sub_rows * sub_columns
            for t in range(base.rank):
                additions += max(0, left_nz[t] - 1) * sub_rows * sub_inner
                additions += max(0, right_nz[t] - 1) * sub_inner * sub_columns
            sub_additions, sub_multiplications = counts(
                sub_rows, sub_inner, sub_columns, depth - 1)
            return (additions + base.rank * sub_additions,
                    base.rank * sub_multiplications)

        return counts(self.rows, self.inner, self.columns, self.depth)

    # -------------------------------------------------------------- execution

    def evaluate(self, left: Matrix, right: Matrix, field: Field) -> Matrix:
        """Multiply ``left`` (rows x inner) by ``right`` (inner x columns)."""
        if len(left) != self.rows or len(right) != self.inner:
            raise ValueError("matrix shapes do not match the algorithm")
        if _vectorizable(field):
            # The int64 paths assume entries in [0, p); PrimeField otherwise
            # accepts any int, so reduce once here (on Python ints, before
            # any cast, so arbitrarily large entries cannot overflow).
            p = field.p
            left = [[x % p for x in row] for row in left]
            right = [[x % p for x in row] for row in right]
        schedule = _Schedule.compile(self.base)
        return self._eval(left, right, field, self.depth, schedule)

    def evaluate_counted(self, left: Matrix, right: Matrix, field: Field):
        """Like :meth:`evaluate`, but also return ``(additions, multiplications)``.

        Goes through a counting field, so the vectorised path is disabled.
        """
        counting = CountingField(field)
        product = self.evaluate(left, right, counting)
        return product, (counting.additions, counting.multiplications)

    def _eval(self, left: Matrix, right: Matrix, field: Field,
              depth: int, schedule: _Schedule) -> Matrix:
        base = self.base
        rows, inner, columns = len(left), len(right), len(right[0])
        if depth == 0 or max(rows, inner, columns) <= self.cutoff:
            if (_vectorizable(field) and inner <= _VECTORIZE_INNER
                    and min(rows, inner, columns) >= 4):
                return _schoolbook_numpy(left, right, field)
            if _numpy_float(field) and min(rows, inner, columns) >= 4:
                a = np.asarray(left, dtype=np.float64)
                b = np.asarray(right, dtype=np.float64)
                return (a @ b).tolist()
            return _schoolbook(left, right, field)

        sub_rows = rows // base.rows
        sub_inner = inner // base.inner
        sub_columns = columns // base.columns
        left_blocks = _split(left, base.rows, base.inner, sub_rows, sub_inner)
        right_blocks = _split(right, base.inner, base.columns, sub_inner, sub_columns)

        out_acc: dict[tuple[int, int], Matrix] = {}
        for t in range(base.rank):
            lform = _form(left_blocks, schedule.left[t], sub_rows, sub_inner, field)
            rform = _form(right_blocks, schedule.right[t], sub_inner, sub_columns, field)
            product = self._eval(lform, rform, field, depth - 1, schedule)
            for (a, c, coefficient) in schedule.output[t]:
                key = (a, c)
                out_acc[key] = _accumulate(
                    out_acc.get(key), product, coefficient,
                    sub_rows, sub_columns, field,
                )

        out_blocks = [
            [
                out_acc[(a, c)] if (a, c) in out_acc
                else _zeros(sub_rows, sub_columns, field.zero)
                for c in range(base.columns)
            ]
            for a in range(base.rows)
        ]
        return _assemble(out_blocks, sub_rows, sub_columns)


def _scale_mul(field: Field):
    """Multiplication used for scaling by a seed coefficient.

    Scaling by a constant is free in the bilinear model, so under a
    :class:`CountingField` it goes to the wrapped field's ``mul`` and is not
    counted (the same convention as :meth:`CountingField.scale`).
    """
    if isinstance(field, CountingField):
        return field.field.mul
    return field.mul


def _form(blocks, terms, rows: int, columns: int, field: Field) -> Matrix:
    """Sum ``coefficient * blocks[a][b]`` over the sparse term list."""
    if _vectorizable(field) and rows * columns >= _VECTORIZE_AREA:
        p = field.p
        acc = None
        for (a, b, coefficient) in terms:
            block = np.asarray(blocks[a][b], dtype=np.int64)
            c = int(field.of_rational(coefficient))
            term = (c * block) % p
            acc = term if acc is None else (acc + term) % p
        if acc is not None:
            return acc.tolist()

    if _numpy_float(field) and rows * columns >= _VECTORIZE_AREA:
        acc = None
        for (a, b, coefficient) in terms:
            block = np.asarray(blocks[a][b], dtype=np.float64)
            term = float(field.of_rational(coefficient)) * block
            acc = term if acc is None else acc + term
        if acc is not None:
            return acc.tolist()

    acc = None
    add = field.add
    mul = _scale_mul(field)
    for (a, b, coefficient) in terms:
        block = blocks[a][b]
        if acc is None:
            if coefficient == 1:
                acc = [row[:] for row in block]
            elif coefficient == -1:
                acc = [[field.neg(x) for x in row] for row in block]
            else:
                constant = field.of_rational(coefficient)
                acc = [[mul(constant, x) for x in row] for row in block]
            continue
        if coefficient == 1:
            for i in range(rows):
                row, extra = acc[i], block[i]
                for j in range(columns):
                    row[j] = add(row[j], extra[j])
        elif coefficient == -1:
            for i in range(rows):
                row, extra = acc[i], block[i]
                for j in range(columns):
                    row[j] = field.sub(row[j], extra[j])
        else:
            constant = field.of_rational(coefficient)
            for i in range(rows):
                row, extra = acc[i], block[i]
                for j in range(columns):
                    row[j] = add(row[j], mul(constant, extra[j]))
    return acc if acc is not None else _zeros(rows, columns, field.zero)


def _accumulate(acc: Optional[Matrix], block: Matrix, coefficient,
                rows: int, columns: int, field: Field) -> Matrix:
    """Add ``coefficient * block`` to ``acc`` (allocating ``acc`` if needed)."""
    if acc is None:
        if coefficient == 1:
            return [row[:] for row in block]
        if coefficient == -1:
            return [[field.neg(x) for x in row] for row in block]
        constant = field.of_rational(coefficient)
        mul = _scale_mul(field)
        return [[mul(constant, x) for x in row] for row in block]

    if _vectorizable(field) and rows * columns >= _VECTORIZE_AREA:
        p = field.p
        c = int(field.of_rational(coefficient))
        total = (np.asarray(acc, dtype=np.int64) + c * np.asarray(block, dtype=np.int64)) % p
        return total.tolist()

    if _numpy_float(field) and rows * columns >= _VECTORIZE_AREA:
        c = float(field.of_rational(coefficient))
        total = np.asarray(acc, dtype=np.float64) + c * np.asarray(block, dtype=np.float64)
        return total.tolist()

    add = field.add
    if coefficient == 1:
        for i in range(rows):
            row, extra = acc[i], block[i]
            for j in range(columns):
                row[j] = add(row[j], extra[j])
    elif coefficient == -1:
        for i in range(rows):
            row, extra = acc[i], block[i]
            for j in range(columns):
                row[j] = field.sub(row[j], extra[j])
    else:
        constant = field.of_rational(coefficient)
        mul = _scale_mul(field)
        for i in range(rows):
            row, extra = acc[i], block[i]
            for j in range(columns):
                row[j] = add(row[j], mul(constant, extra[j]))
    return acc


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

    def pure_operation_counts(self) -> tuple[int, int]:
        return self.algorithm.pure_operation_counts()

    def operation_counts(self) -> tuple[int, int]:
        return self.algorithm.operation_counts()

    def evaluate(self, left: Matrix, right: Matrix, field: Field) -> Matrix:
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
        product = self.algorithm.evaluate(big_left, big_right, field)
        return [[product[i][j] for j in range(self.columns)] for i in range(self.rows)]

    def evaluate_counted(self, left: Matrix, right: Matrix, field: Field):
        counting = CountingField(field)
        product = self.evaluate(left, right, counting)
        return product, (counting.additions, counting.multiplications)
