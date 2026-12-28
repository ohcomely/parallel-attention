#!/usr/bin/env python3
"""Pipeline depth T* for Split and balanced Split from a calibration run (experiments/daint/calib.toml).

Per (ranks per node, n, P, alg) the median times at three or more T are fitted with

    t(T) = A + B / T + delta * T        (B: work split into blocks, pipeline idle ~ one block; delta: cost per block)

by least squares; T* = sqrt(B / delta), rounded to whichever valid neighbouring power of two the fit says is faster.
Writes a TOML table that run.py reads for `T = "tstar"`:

    python3 tools/tstar.py results/daint/calib/results.csv --out experiments/daint/tstar.toml
"""
import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import costmodel as cm  # noqa: E402


def fit(points):
    """Least-squares A, B, delta for t = A + B/T + delta*T through (T, t) points (at least three distinct T)."""
    rows = [(1.0, 1.0 / T, float(T)) for T, _ in points]
    ys = [t for _, t in points]
    # normal equations, 3 x 3
    M = [[sum(r[i] * r[j] for r in rows) for j in range(3)] for i in range(3)]
    v = [sum(r[i] * y for r, y in zip(rows, ys)) for i in range(3)]
    for c in range(3):  # Gauss-Jordan with partial pivoting
        p = max(range(c, 3), key=lambda r: abs(M[r][c]))
        M[c], M[p], v[c], v[p] = M[p], M[c], v[p], v[c]
        for r in range(3):
            if r != c:
                f = M[r][c] / M[c][c]
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
                v[r] -= f * v[c]
    return [v[i] / M[i][i] for i in range(3)]


def valid_T(n, d, P, grid, T):
    return n % T == 0 and cm.valid(n, d, d, grid, n // T)


def choose(A, B, delta, n, d, P, grid, tested):
    model = lambda T: A + B / T + delta * T
    candidates = [2 ** k for k in range(0, 7) if valid_T(n, d, P, grid, 2 ** k)]
    if delta <= 0:  # no measurable cost per block: the largest T tested
        return max(tested), float("inf")
    root = math.sqrt(max(B, 0.0) / delta)
    lo = max([T for T in candidates if T <= root], default=min(candidates))
    hi = min([T for T in candidates if T >= root], default=max(candidates))
    return min((lo, hi), key=model), root


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", type=Path,
                    help="results.csv of calibration runs; for a configuration in several files the last one wins")
    ap.add_argument("--out", type=Path, help="TOML table to write (default: print only)")
    a = ap.parse_args()

    times = defaultdict(list)
    shape = {}
    source = {}  # a configuration measured in several files: the last file given wins (a rerun replaces old data)
    for i, path in enumerate(a.csv):
        for r in csv.DictReader(path.open()):
            if r["alg"] not in ("split", "split-bal"):
                continue
            if int(r["T"]) < 2:  # T = 1 is no pipeline at all (no overlap), not the T -> 1 limit of the fit
                continue
            grid = (int(r["p1"]), int(r["p2"]), int(r["p3"]))
            key = (int(r["ranks_per_node"]), int(r["n"]), int(r["P"]), r["alg"], grid)
            point = key + (int(r["T"]),)
            if source.get(point, i) < i:
                times[point] = []
            source[point] = i
            times[point].append(float(r["t_total_max"]))
            shape[key] = int(r["d1"])

    table = defaultdict(dict)
    print(f"{'rpn':>3} {'n':>6} {'P':>4} {'alg':9} {'T: median ms':40} {'B ms':>7} {'delta ms':>8} {'sqrt':>6} T*   (grid)")
    for key in sorted(shape):
        pts = sorted((T, statistics.median(v)) for (*k, T), v in times.items() if tuple(k) == key)
        if len({T for T, _ in pts}) < 3:
            print(f"skip {key}: fewer than three T values", file=sys.stderr)
            continue
        A, B, delta = fit(pts)
        d = shape[key]
        rpn, n, P, alg, grid = key
        T, root = choose(A, B, delta, n, d, P, grid, [T for T, _ in pts])
        name = f"{alg}.P{P}"
        if name in table[(rpn, n)]:
            sys.exit(f"error: {key[:4]} was calibrated on more than one grid")
        table[(rpn, n)][name] = T
        shown = "  ".join(f"{T_}:{t * 1e3:.1f}" for T_, t in pts)
        print(f"{rpn:>3} {n:>6} {P:>4} {alg:9} {shown:40} {B * 1e3:7.1f} {delta * 1e3:8.3f} {root:6.1f} {T}"
              f"   ({'x'.join(map(str, grid))})")

    if a.out:
        lines = ["# T* per setting, written by tools/tstar.py from a calibration run; read by run.py for T = \"tstar\".",
                 f"# source: {', '.join(str(p) for p in a.csv)}", ""]
        for (rpn, n), entries in sorted(table.items()):
            lines.append(f'["rpn{rpn}".n{n}]')
            lines += [f'"{k}" = {v}' for k, v in sorted(entries.items())]
            lines.append("")
        a.out.write_text("\n".join(lines))
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
