from fractions import Fraction
from math import acos, asin, cos, factorial, isqrt, pi, sin, sqrt
import numpy as np


def verify_rational_turnaround_certificate():
    def ceil_div(a, b):
        return -(-a // b)

    def atan_sum(x, terms):
        return sum((-1) ** j * x ** (2 * j + 1) / (2 * j + 1) for j in range(terms))

    def sin_sum(x, terms):
        return sum((-1) ** j * x ** (2 * j + 1) / factorial(2 * j + 1) for j in range(terms))

    def cos_sum(x, terms):
        return sum((-1) ** j * x ** (2 * j) / factorial(2 * j) for j in range(terms))

    def sin_bounds(x_frac, terms=8):
        if x_frac < 0:
            lo, hi = sin_bounds(-x_frac, terms)
            return -hi, -lo
        return sin_sum(x_frac, terms), sin_sum(x_frac, terms + 1)

    def cos_bounds(x_frac, terms=8):
        x_abs = abs(x_frac)
        return cos_sum(x_abs, terms), cos_sum(x_abs, terms + 1)

    def sqrt_upper(frac, scale=10**10):
        num = ceil_div(frac.numerator * scale * scale, frac.denominator)
        return Fraction(isqrt(num) + 1, scale)

    a, b = Fraction(1, 5), Fraction(1, 239)
    pi_lo = 16 * atan_sum(a, 14) - 4 * atan_sum(b, 15)
    pi_hi = 16 * atan_sum(a, 15) - 4 * atan_sum(b, 14)

    lo, hi = Fraction(1, 15), Fraction(1, 14)
    for _ in range(45):
        mid = (lo + hi) / 2
        if sin_bounds(mid, 6)[1] < Fraction(1, 15):
            lo = mid
        else:
            hi = mid
    p_lo, p_hi = lo / 2, hi / 2
    Q_lo = 1 + p_lo / 5 - 3 * sin_bounds(p_lo, 8)[1] ** 2
    Q_hi = 1 + p_hi / 5 - 3 * sin_bounds(p_lo, 8)[0] ** 2

    def P_enclose(X_frac):
        target = Fraction(1, 5) / (X_frac + 3)
        lo2, hi2 = target, target * Fraction(1001, 1000)
        for _ in range(40):
            mid = (lo2 + hi2) / 2
            if sin_bounds(mid, 6)[1] < target:
                lo2 = mid
            else:
                hi2 = mid
        a_lo, a_hi = lo2 / 2, hi2 / 2
        return (
            X_frac - (X_frac + 3) * sin_bounds(a_hi, 8)[1] ** 2 + a_lo / 5,
            X_frac - (X_frac + 3) * sin_bounds(a_lo, 8)[0] ** 2 + a_hi / 5,
        )

    X_lo, X_hi = Fraction(10008345, 10**7), Fraction(10008346, 10**7)
    assert P_enclose(X_lo)[1] < Q_lo and P_enclose(X_hi)[0] > Q_hi
    YL_hi = Q_hi - pi_lo / 10
    D_cert_lo = (X_lo - YL_hi) / (2 * (sqrt_upper(X_lo) + sqrt_upper(YL_hi + 3)))
    assert D_cert_lo > Fraction(533454, 10**7)

    SCALE = 10**10
    pi_lo_s = (pi_lo.numerator * SCALE) // pi_lo.denominator
    pi_hi_s = ceil_div(pi_hi.numerator * SCALE, pi_hi.denominator)
    L_lo_s, L_hi_s = pi_lo_s // 2, ceil_div(pi_hi_s, 2)

    from functools import cache
    @cache
    def sin_lo_s(x_s):
        if x_s < 0:
            return -sin_hi_s(-x_s)
        if x_s > L_hi_s:
            return sin_lo_s(max(0, pi_lo_s - x_s))
        val = sin_sum(Fraction(x_s, SCALE), 6)
        return max(0, (val.numerator * SCALE) // val.denominator)

    @cache
    def sin_hi_s(x_s):
        if x_s < 0:
            return -sin_lo_s(-x_s)
        if x_s > L_lo_s:
            if x_s <= L_hi_s:
                return SCALE
            return sin_hi_s(min(L_hi_s, max(0, pi_hi_s - x_s)))
        val = sin_sum(Fraction(x_s, SCALE), 7)
        return min(SCALE, ceil_div(val.numerator * SCALE, val.denominator))

    def a_bounds_interval(x_lo_s, x_hi_s):
        if x_lo_s < 0 and x_hi_s <= 0:
            return a_bounds_interval(-x_hi_s, -x_lo_s)
        if x_lo_s < 0 < x_hi_s:
            _, hi1 = a_bounds_interval(0, -x_lo_s)
            _, hi2 = a_bounds_interval(0, x_hi_s)
            return 0, max(hi1, hi2)
        if x_hi_s <= L_lo_s:
            s_lo, s_hi = sin_lo_s(x_lo_s), sin_hi_s(x_hi_s)
        elif x_lo_s >= L_hi_s:
            s_lo, s_hi = sin_lo_s(x_hi_s), sin_hi_s(x_lo_s)
        else:
            s_lo, s_hi = min(sin_lo_s(x_lo_s), sin_lo_s(x_hi_s)), SCALE
        return (3 * s_lo * s_lo) // SCALE, ceil_div(3 * s_hi * s_hi, SCALE)

    zp_s = (p_lo.numerator * SCALE) // p_lo.denominator
    a_zp_hi = a_bounds_interval(zp_s, zp_s + 1)[1]

    def dist_circ_max(u_lo_s, u_hi_s, z_s):
        if u_hi_s <= L_lo_s + z_s:
            return min(L_hi_s, max(abs(u_lo_s - z_s), abs(u_hi_s - z_s)))
        elif u_lo_s >= L_hi_s + z_s:
            return min(L_hi_s, pi_hi_s - u_lo_s + z_s)
        return L_hi_s

    def G_min_interval(u_lo_s, u_hi_s):
        return max(
            SCALE - ceil_div(dist_circ_max(u_lo_s, u_hi_s, 0), 5),
            SCALE - a_zp_hi - ceil_div(dist_circ_max(u_lo_s, u_hi_s, zp_s), 5),
            SCALE - a_zp_hi - ceil_div(dist_circ_max(u_lo_s, u_hi_s, pi_lo_s - zp_s)+2, 5),
        )

    D_target = Fraction(5334547, 10**8)
    tau_f, tau_s = Fraction(1, 40), SCALE // 40
    cos_tau_lo_s = (cos_bounds(tau_f, 8)[0].numerator * SCALE) // cos_bounds(tau_f, 8)[0].denominator
    cos_tau_hi_s = ceil_div(cos_bounds(tau_f, 8)[1].numerator * SCALE, cos_bounds(tau_f, 8)[1].denominator)
    sin_tau_lo_s = (sin_bounds(tau_f, 8)[0].numerator * SCALE) // sin_bounds(tau_f, 8)[0].denominator
    sin_tau_hi_s = ceil_div(sin_bounds(tau_f, 8)[1].numerator * SCALE, sin_bounds(tau_f, 8)[1].denominator)
    cos2_lo_s = (cos_tau_lo_s * cos_tau_lo_s) // SCALE
    sin2_lo_s = (sin_tau_lo_s * sin_tau_lo_s) // SCALE
    sin2_hi_s = ceil_div(sin_tau_hi_s * sin_tau_hi_s, SCALE)
    sc_lo_s = (sin_tau_lo_s * cos_tau_lo_s) // SCALE
    sc_hi_s = ceil_div(sin_tau_hi_s * cos_tau_hi_s, SCALE)
    X_max_s = SCALE + ceil_div(L_hi_s, 5)

    def eval_turnaround_cell(v_lo, v_hi, dp_hi, dm_hi, a_v_lo, a_v_hi, a_u_lo, Gu, Gv, w_lip):
        # Averaging the two projections cancels the tangential slope.
        # The resulting ratio decreases with y=Y(u) on each active branch.
        rise = ceil_div((Gu + 3*SCALE - a_v_lo)*sin2_hi_s, SCALE)
        cap = ceil_div((rise + ceil_div(L_hi_s-tau_s, 5))*SCALE, cos2_lo_s)
        w = min(cap, w_lip)
        return Fraction(w, 2*(isqrt((Gu+a_u_lo)*SCALE) + isqrt((Gu+w+a_v_lo)*SCALE)))

    def certify_cell(v_lo, v_hi, u_lo, u_hi, depth=0):
        # Cells entirely in the analytic neighborhood are excluded.
        if v_hi < SCALE//10 and max(L_hi_s-u_lo, u_hi-L_lo_s) < SCALE//50:
            return Fraction(0)
        if u_lo >= v_hi:
            dp_lo, dp_hi = u_lo - v_hi, u_hi - v_lo
        elif u_hi <= v_lo:
            dp_lo, dp_hi = pi_lo_s + u_lo - v_hi, pi_hi_s + u_hi - v_lo
        else:
            dp_hi = max(u_hi - v_lo, v_hi - u_lo)
            a_v_lo, _ = a_bounds_interval(v_lo, v_hi)
            a_u_lo, _ = a_bounds_interval(u_lo, u_hi)
            Gu = G_min_interval(u_lo, u_hi)
            w_hi = ceil_div(dp_hi, 5)
            return Fraction(w_hi, 2 * (isqrt((Gu + a_u_lo) * SCALE) + isqrt((Gu + a_v_lo + w_hi) * SCALE)))

        dm_lo, dm_hi = max(0, pi_lo_s - dp_hi), pi_hi_s - dp_lo
        rho_hi = min(L_hi_s, dp_hi, dm_hi)
        a_v_lo, a_v_hi = a_bounds_interval(v_lo, v_hi)
        a_u_lo, _ = a_bounds_interval(u_lo, u_hi)
        Gu, Gv = G_min_interval(u_lo, u_hi), G_min_interval(v_lo, v_hi)
        w_lip = ceil_div(rho_hi, 5)
        ub_lip = Fraction(w_lip, 2 * (isqrt((Gu + a_u_lo) * SCALE) + isqrt((Gu + w_lip + a_v_lo) * SCALE)))
        if ub_lip <= D_target:
            return ub_lip
        ub_turn = (
            eval_turnaround_cell(v_lo, v_hi, dp_hi, dm_hi, a_v_lo, a_v_hi, a_u_lo, Gu, Gv, w_lip)
            if tau_s <= min(dp_lo, dm_lo)
            else ub_lip
        )
        if ub_turn <= D_target:
            return ub_turn
        if depth < 12:
            vm, um = (v_lo + v_hi) // 2, (u_lo + u_hi) // 2
            return max(
                certify_cell(v_lo, vm, u_lo, um, depth + 1),
                certify_cell(v_lo, vm, um, u_hi, depth + 1),
                certify_cell(vm, v_hi, u_lo, um, depth + 1),
                certify_cell(vm, v_hi, um, u_hi, depth + 1),
            )
        return min(ub_lip, ub_turn)

    N_init = 64
    global_ub = max(
        certify_cell(
            L_lo_s * iv // N_init,
            ceil_div(L_hi_s * (iv + 1), N_init),
            pi_lo_s * iu // (2 * N_init),
            ceil_div(pi_hi_s * (iu + 1), 2 * N_init),
        )
        for iv in range(N_init)
        for iu in range(2 * N_init)
    )
    assert global_ub < D_cert_lo
    print(f"[4/5] Pure-rational certificate OK: outside-neighborhood upper {float(global_ub):.10f} < axis lower {float(D_cert_lo):.10f}")


if __name__ == "__main__":
    verify_rational_turnaround_certificate()
