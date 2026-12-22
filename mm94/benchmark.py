"""Benchmark of the ported algorithms on random matrices, in two tracks.

Run with ``python -m mm94.benchmark``.

For each power-of-two size ``n = 2^depth`` the benchmark builds random
``n x n`` matrices and checks every product against schoolbook
multiplication once, then times four algorithms:

* ``strassen_generic`` -- the generic :class:`mm94.algorithm.BlockPower`
  construction with Strassen's rank-7 seed at depth ``d``;
* ``strassen_classical`` -- the classical recursive Strassen algorithm
  (:func:`mm94.classical.strassen_multiply`), implemented independently;
* ``numpy`` -- vectorised matrix multiplication (:func:`mm94.algorithm.numpy_matmul`);
* ``schoolbook`` -- the naive triple loop.

Two tracks share that structure:

* ``integer`` -- the prime field GF(2^31-1), exact arithmetic (products are
  compared exactly, and the numpy arm is an exact modular int64 product);
* ``float`` -- float64, approximate arithmetic (products are compared with a
  relative tolerance, and the numpy arm is a plain BLAS product).

The two Strassen rows are the same bilinear algorithm, so their product and
addition counts agree exactly in both tracks; the benchmark is also a
cross-check of the generic machinery against the classical formulation.
Counts are computed statically (:meth:`BlockPower.operation_counts`), so the
timed runs do no counting.

Output is flushed line by line, and every completed row is written to a JSON
cache.  Re-running with the same arguments reuses the cached rows, so a long
run can be interrupted and resumed without losing measurements.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

from .algorithm import BlockPower, numpy_matmul
from .certificates import strassen
from .classical import strassen_multiply
from .field import FloatField, PrimeField


def say(*args, **kwargs) -> None:
    """Print a line and flush immediately, so redirected logs are live."""
    print(*args, **kwargs, flush=True)


def random_matrix(rows: int, columns: int, rng: random.Random, field):
    if isinstance(field, PrimeField):
        return [[rng.randrange(field.p) for _ in range(columns)] for _ in range(rows)]
    return [[rng.uniform(-1.0, 1.0) for _ in range(columns)] for _ in range(rows)]


def naive_multiply(left, right, field):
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


def _exact_equal(a, b, field) -> bool:
    return all(field.eq(x, y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


def _close_enough(a, b, tolerance: float = 1e-8) -> bool:
    """Relative-tolerance comparison for the float track."""
    magnitude = max((abs(x) for row in b for x in row), default=0.0)
    scale = max(1.0, magnitude)
    return all(abs(x - y) <= tolerance * scale for ra, rb in zip(a, b) for x, y in zip(ra, rb))


def time_call(call, repeats: int) -> tuple[float, float]:
    """Return ``(best, mean)`` wall time in seconds over ``repeats`` runs."""
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        samples.append(time.perf_counter() - start)
    return min(samples), sum(samples) / len(samples)


def load_cache(path: str | None) -> dict:
    if not path or not os.path.exists(path):
        return {}
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}


def save_cache(path: str | None, cache: dict) -> None:
    if not path:
        return
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(cache, handle, indent=1, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _format_row(n, name, products, additions, best_ms, mean_ms, cached=False):
    suffix = "  (cached)" if cached else ""
    return (f"{n:>4} {name:>20} {products:>10} {additions:>12} "
            f"{best_ms:>10.2f} {mean_ms:>10.2f}{suffix}")


def _format_ratios(n, best_ms):
    """Best-time ratios of the generic Strassen against the other algorithms."""
    generic = best_ms.get("strassen_generic")
    classical = best_ms.get("strassen_classical")
    numpy_ms = best_ms.get("numpy")
    schoolbook = best_ms.get("schoolbook")
    parts = []
    if generic is not None and classical is not None:
        parts.append(f"generic/classical = {generic / classical:.2f}x")
    if generic is not None and numpy_ms is not None:
        parts.append(f"generic/numpy = {generic / numpy_ms:.2f}x")
    if generic is not None and schoolbook is not None:
        parts.append(f"generic/schoolbook = {generic / schoolbook:.2f}x")
    if not parts:
        return None
    return f"{n:>4} {'timing ratios':>20}   " + ", ".join(parts)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-depth", type=int, default=4,
                        help="largest Strassen recursion depth (default 4)")
    parser.add_argument("--repeats", type=int, default=3,
                        help="timed runs per size (default 3)")
    parser.add_argument("--seed", type=int, default=2026, help="random seed")
    parser.add_argument("--cutoff", type=int, default=32,
                        help="side at which recursion stops and schoolbook runs (default 32)")
    parser.add_argument("--cache", default="benchmark-cache.json",
                        help="JSON file of cached measurements (default benchmark-cache.json)")
    parser.add_argument("--no-cache", action="store_true",
                        help="do not read or write the measurement cache")
    parser.add_argument("--track", choices=["both", "integer", "float"], default="both",
                        help="which arithmetic track to run (default both)")
    args = parser.parse_args(argv)
    cache_path = None if args.no_cache else args.cache
    cache = load_cache(cache_path)

    tracks = [
        ("integer", PrimeField(2**31 - 1),
         lambda a, b, f: _exact_equal(a, b, f)),
        ("float", FloatField(),
         lambda a, b, f: _close_enough(a, b)),
    ]
    if args.track != "both":
        tracks = [track for track in tracks if track[0] == args.track]

    for track_name, field, check in tracks:
        rng = random.Random(args.seed)
        say(f"== {track_name} track: {field!r} ==")
        say(f"repeats: {args.repeats}, cutoff: {args.cutoff}, "
            f"cache: {cache_path or 'disabled'}")
        say(f"{'n':>4} {'algorithm':>20} {'products':>10} {'additions':>12} "
            f"{'best ms':>10} {'mean ms':>10}")
        say("-" * 76)

        for depth in range(1, args.max_depth + 1):
            n = 2**depth
            left = random_matrix(n, n, rng, field)
            right = random_matrix(n, n, rng, field)
            block_pow = BlockPower(strassen(), depth, cutoff=args.cutoff)
            counts = block_pow.operation_counts()
            runs = [
                ("strassen_generic", lambda: block_pow.evaluate(left, right, field), counts),
                ("strassen_classical",
                 lambda: strassen_multiply(left, right, field, args.cutoff), counts),
                ("numpy", lambda: numpy_matmul(left, right, field),
                 (n * n * (n - 1), n**3)),
                ("schoolbook", lambda: naive_multiply(left, right, field),
                 (n * n * (n - 1), n**3)),
            ]
            expected = None
            best_times = {}
            for name, run, (additions, products) in runs:
                key = (f"{track_name}|{name}|n={n}|repeats={args.repeats}"
                       f"|seed={args.seed}|cutoff={args.cutoff}")
                cached = cache.get(key)
                if cached is not None:
                    best_times[name] = cached["best_ms"]
                    say(_format_row(n, name, cached["products"], cached["additions"],
                                    cached["best_ms"], cached["mean_ms"], cached=True))
                    continue
                if expected is None:
                    expected = naive_multiply(left, right, field)
                product = run()
                if not check(product, expected, field):
                    raise AssertionError(f"{name} failed at n={n} in the {track_name} track")
                best, avg = time_call(run, args.repeats)
                row = {
                    "n": n,
                    "track": track_name,
                    "algorithm": name,
                    "products": products,
                    "additions": additions,
                    "best_ms": best * 1e3,
                    "mean_ms": avg * 1e3,
                }
                cache[key] = row
                save_cache(cache_path, cache)
                best_times[name] = row["best_ms"]
                say(_format_row(n, name, products, additions, row["best_ms"], row["mean_ms"]))
            ratios = _format_ratios(n, best_times)
            if ratios is not None:
                say(ratios)
        say("")


if __name__ == "__main__":
    main()
