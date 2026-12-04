"""Certify the full pinned single-collision face, using the diameter bound."""
from functools import lru_cache

from verify_endpoint_crossing import I, enc, pi, sincos


T = (1 + pi / 2) / (1 + enc(2).sqrt())
HALF = enc("0.5")


@lru_cache(None)
def b_terms(b):
    s, _ = sincos(b)
    # Alternating Taylor bounds for sinc, including the removable endpoint.
    z = b * b
    degree8 = 1 - z / 6 * (1 - z / 20 * (1 - z / 42 * (1 - z / 72)))
    lower = degree8 - z * z * z * z * z / 39916800
    return s, T - enc(1) / I(lower.lo, degree8.hi)


def comparison(b, r, sign, derivative=False):
    # g = pi/2 + r, c = b + g.  d(g) = pi/2 + sign*r.
    s, coefficient = b_terms(b)
    sr, a = sincos(r)
    shifted_sine, v = sincos(b + r)
    base = (T - 1) * a + T * s + coefficient * v
    if derivative:
        return (-(T - 1) * sr - coefficient * shifted_sine) * v - base * shifted_sine - sign * s
    return base * v - (pi / 2 + sign * r - b) * s


def main():
    assert (enc(24) / 23).hi < T.lo
    cells = 0
    for sign in (1, -1):
        side = I(-HALF.hi, 0) if sign == 1 else I(0, HALF.hi)
        stack = [(I(0, HALF.hi), side)]
        while stack:
            u, w = stack.pop()
            cells += 1
            if (2 * u + w).lo > HALF.hi:
                continue
            b, r = pi * u, pi * w
            c = b + r + pi / 2
            if c.hi <= HALF.lo or (pi - c).hi <= HALF.lo:
                continue
            # Refine coarse boxes before evaluating trigonometric enclosures.
            width = max(u.hi - u.lo, w.hi - w.lo)
            if width <= HALF.hi // 8:
                if comparison(b, r, sign).lo > 0:
                    continue
                hull = I(min(r.lo, 0), max(r.hi, 0))
                if (b + hull).hi < enc(2).lo:
                    slope = comparison(b, hull, sign, derivative=True)
                    if (sign * slope).hi < 0:
                        continue
            assert width > 1, (u, w)
            if u.hi - u.lo >= w.hi - w.lo:
                m = u.midpoint().lo
                stack.extend([(I(u.lo, m), w), (I(m, u.hi), w)])
            else:
                m = w.midpoint().lo
                stack.extend([(u, I(w.lo, m)), (u, I(m, w.hi))])
    print(f"Certified the full collision face in {cells} visited boxes.")


if __name__ == "__main__":
    main()
