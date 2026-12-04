"""Strict comparison on the diameter slice of the pinned collision face."""
from verify_endpoint_crossing import I, enc, pi, sincos


def main():
    twice_k = (1 + pi / 2) / (1 + enc(2).sqrt())
    pieces = 4096
    for j in range(pieces):
        t = pi * I(enc(j).lo, enc(j + 1).hi) / (4 * pieces)
        s, c = sincos(t)
        v, u = s * c, c * c - s * s
        factor = twice_k * (1 + s + c) - 1
        slope = twice_k * (c - s)
        if j < 256:
            test = slope * v + factor * u - u + (4 * t - pi) * v
        elif j >= pieces - 512:
            test = -twice_k * (s + c) * v + 2 * slope * u - 4 * factor * v + 8 * v + (4 * t - pi) * u
        else:
            # Centered enclosure avoids loss of precision near the double zero.
            m = t.midpoint()
            sm, cm = sincos(m)
            gm = (twice_k * (1 + sm + cm) - 1) * sm * cm - m * cm * cm - (pi / 2 - m) * sm * sm
            derivative = slope * v + (factor - 1) * u + (4 * t - pi) * v
            test = gm + derivative * (t - m)
        assert test.lo > 0, j
    print("Verified strict diameter-slice comparison on 4096 closed cells.")


if __name__ == "__main__":
    main()
