"""Exclude configurations with both neighbours separated from the pinned axis."""
from itertools import product

import numpy as np

from verify_endpoint_crossing import enc, pi
from verify_grid_balance import Box, trig_tables


def positive(x):
    return Box(np.maximum(0, x.lo), np.maximum(0, x.hi))


def minimum(x, y):
    return Box(np.minimum(x.lo, y.lo), np.minimum(x.hi, y.hi))


def survivors(cells, n, trig):
    a, b, c = cells.T
    left = np.maximum(0, np.minimum(a, n-c-1))
    # If the cluster width is at most one eighth of its distance to the axis,
    # the anchored trigonometric interpolant gives a separate uniform bound.
    valid = (a <= b) & (b <= c) & (8*(c+1-a) > left)
    cells = cells[valid]
    if not len(cells):
        return cells
    a, b, c = cells.T
    step = Box(3.14159265358979, 3.14159265358980) * Box(1/n, 1/n)

    def bounds(i, gap=False):
        l, h = np.maximum(0, i-int(gap)), np.minimum(n, i+1)
        sl, sh = trig.lo[2*l], trig.lo[2*h]
        low = np.maximum(0, np.minimum(sl, sh))
        high = np.where((2*l<=n)&(2*h>=n), 1,
                        np.maximum(trig.hi[2*l], trig.hi[2*h]))
        sine = Box(low, high)
        dist = minimum(Box(l,h), Box(n-h,n-l)) * step
        return sine, dist

    sa, da = bounds(a)
    sb, _ = bounds(b)
    sc, dc = bounds(c)
    A, dbc = bounds(c-b, True)
    B, _ = bounds(c-a, True)
    C, dab = bounds(b-a, True)
    def divide(x, y):
        assert np.all(y.lo > 0)
        return x * Box(1/y.hi, 1/y.lo)
    w, p, q = divide(A, sa), divide(B, sb), divide(C, sc)
    threshold = Box(1.06399999999999, 1.06400000000001) * (A+B+C)
    active = np.ones(len(a), dtype=bool)
    for y in (positive(p-q), minimum(w,p)):
        cost = y*dab + positive(w-y)*da + positive(p-y)*dbc + positive(q-p+y)*dc
        active &= cost.hi >= threshold.lo
    return cells[active]


def main():
    n = 64
    exact = (1 + pi/2) / (1 + enc(2).sqrt())
    assert enc("1.064").hi < exact.lo
    cells = np.array([(a,b,c) for a in range(1,n-1)
                      for b in range(a,n-1) for c in range(b,n-1)])
    offsets = np.array(list(product(range(2), repeat=3)))
    while True:
        trig = trig_tables(n)
        remaining = survivors(cells, n, trig)
        print(n, len(cells), len(remaining), flush=True)
        if not len(remaining):
            break
        assert n < 8192
        cells = (2*remaining[:,None,:]+offsets).reshape(-1,3)
        n *= 2


if __name__ == "__main__":
    main()
