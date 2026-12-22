"""Benchmark of the ported algorithms on random matrices.

Run with ``python -m mm94.benchmark``.

For each power-of-two size ``n = 2^depth`` the benchmark builds random
``n x n`` matrices over a prime field, checks each product against schoolbook
multiplication once, then times three algorithms:

* ``strassen_generic`` -- the generic :class:`mm94.algorithm.BlockPower`
  construction with Strassen's rank-7 seed at depth ``d``;
* ``strassen_classical`` -- the classical recursive Strassen algorithm
  (:func:`mm94.classical.strassen_multiply`), implemented independently;
* ``schoolbook`` -- the naive triple loop.

The first two are the same bilinear algorithm, so their product and addition
counts should agree exactly; the benchmark is also a cross-check of the
generic machinery against the classical formulation.  Counts are computed
statically (:meth:`BlockPower.operation_counts`), so the timed runs do no
counting.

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

from .algorithm import BlockPower
from .certificates import strassen
from .classical import strassen_multiply
from .field import PrimeField


def say(*args, **kwargs) -> None:
    """Print a line and flush immediately, so redirected logs are live."""
    print(*args, **kwargs, flush=True)


def random_matrix(rows: int, columns: int, rng: random.Random, field: PrimeField):
    return [[rng.randrange(field.p) for _ in range(columns)] for _ in range(rows)]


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


def _equal(a, b, field) -> bool:
    return all(field.eq(x, y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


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
    """Best-time ratios of the generic Strassen against the other two algorithms."""
    generic = best_ms.get("strassen_generic")
    classical = best_ms.get("strassen_classical")
    schoolbook = best_ms.get("schoolbook")
    parts = []
    if generic is not None and classical is not None:
        parts.append(f"generic/classical = {generic / classical:.2f}x")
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
    args = parser.parse_args(argv)
    cache_path = None if args.no_cache else args.cache
    cache = load_cache(cache_path)

    field = PrimeField(2**31 - 1)
    rng = random.Random(args.seed)
    say(f"field GF({field.p}), repeats: {args.repeats}, cutoff: {args.cutoff}, "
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
            ("schoolbook", lambda: naive_multiply(left, right, field),
             (n * n * (n - 1), n**3)),
        ]
        expected = None
        best_times = {}
        for name, run, (additions, products) in runs:
            key = (f"{name}|n={n}|repeats={args.repeats}|seed={args.seed}"
                   f"|cutoff={args.cutoff}")
            cached = cache.get(key)
            if cached is not None:
                best_times[name] = cached["best_ms"]
                say(_format_row(n, name, cached["products"], cached["additions"],
                                cached["best_ms"], cached["mean_ms"], cached=True))
                continue
            if expected is None:
                expected = naive_multiply(left, right, field)
            product = run()
            if not _equal(product, expected, field):
                raise AssertionError(f"{name} failed at n={n}")
            best, avg = time_call(run, args.repeats)
            row = {
                "n": n,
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


if __name__ == "__main__":
    main()
