"""Certify a uniform upper bound for the scaled four-direction constant."""
from verify_endpoint_crossing import I, enc, pi, sincos


def main():
    pieces = 32768
    worst = 0
    for k in range(pieces):
        t = pi * I(enc(k).lo, enc(k + 1).hi) / (2 * pieces)
        sine, _ = sincos(t)
        # Alternating Taylor lower bound for sin(t)/t, valid also at zero.
        square = t * t
        sinc_lower = 1 - square / 6 * (1 - square / 20 * (1 - square / 42 *
                     (1 - square / 72 * (1 - square / 110))))
        bound = (enc(1) / sinc_lower + 2 * sine * (pi / 2 - 2 * t) / 7) / 2
        worst = max(worst, bound.hi)
    assert worst < enc("0.5614").lo
    print(f"Certified upper bound 0.5614 on {pieces} closed angular intervals.")


if __name__ == "__main__":
    main()
