"""A regular upper bound near the sharp collision and its transport switch."""
from verify_endpoint_crossing import I, enc, pi, sincos


def main():
    T = (1 + pi / 2) / (1 + enc(2).sqrt())
    # J_r is between 0 and 1. Both p,q exceed 1/2, so the alternative
    # coupling contributes at least -r to the residual when r is negative.
    stack = [(enc(0, ".05"), enc(".65", ".92"), enc("-.06", ".06"))]
    count = 0
    while stack:
        a, b, r = stack.pop()
        count += 1
        s = sincos(b)[0]
        sr, A = sincos(r-a)
        sb, B = sincos(b+r-2*a)
        C, cp = sincos(b-a)
        sv, v = sincos(b+r-a)
        p, q = B/s, C/v
        z = enc(1) / I((1-a*a/6).lo, enc(1).hi)
        zp = I(0, (a*z*z/3).hi)
        h, d = b-2*a, pi/2-b-r+a
        jr = -(T-z)*sr - (T-h/s)*sb + q - q*sv*d/v
        ja = (T-z)*sr - A*zp + 2*(T-h/s)*sb + 2*p - T*cp + cp*d/v + q*sv*d/v - q
        if (jr.lo > 0 and jr.hi < enc(1).lo and ja.lo > enc(".5").hi
                and min(p.lo,q.lo) > enc(".5").hi and (A-p*a).lo > 0):
            continue
        box = [a,b,r]
        axis = max(range(3), key=lambda i: box[i].hi-box[i].lo)
        x = box[axis]
        assert x.hi-x.lo > enc(".00001").hi
        m = x.midpoint().lo
        for part in (I(x.lo,m), I(m,x.hi)):
            child = box.copy()
            child[axis] = part
            stack.append(child)
    print("Switch neighbourhood verified:", count, "boxes")


if __name__ == "__main__":
    main()
