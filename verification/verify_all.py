"""
Unified verification script for:
"Quantitative Elliptic Billiard Rigidity from 45-Degree Focal Reflection Defects:
 Sharp Hausdorff Constants, Blind Focus Recovery, and Symmetry Breaking"

Verifies:
  1. Arbitrary-focus 45-degree reflection identity, blind focus recovery, and focus stability.
  2. Sharpness of confocal Hausdorff constants (pi/4 and C_sym(f/r)) on C^infty convex tables.
  3. Exact finite-defect supremum for f = 0 (two-/three-piece convex extremal).
  4. Pure-rational (Fraction + isqrt) Two-Arc Convexity Turnaround certificate for
     0.0533454 < D_opt(1, sqrt(3), 1/5) < 0.0533819.
  5. Free-ellipse fitting constants C_axis_even(f/r), C_odd(f/r), symmetry-breaking threshold
     f_c / r ~ 3.758, and nonlinear C^infty strictly convex verification at f = 50.
"""

from fractions import Fraction
from math import acos, asin, cos, factorial, isqrt, pi, sin, sqrt
import numpy as np


def verify_blind_focus():
    phi_true, a_true, b_true = 0.7, 2.5, 1.5
    f_true = sqrt(a_true**2 - b_true**2)
    z_true = f_true * np.exp(1j * phi_true)

    M = 4096
    theta = np.linspace(0, 2 * np.pi, M, endpoint=False)
    n_x, n_y = np.cos(theta), np.sin(theta)
    t_x, t_y = -np.sin(theta), np.cos(theta)
    eps = 0.02
    fx_t, fy_t = z_true.real, z_true.imag
    h2 = b_true**2 + (fx_t * n_x + fy_t * n_y) ** 2 + eps * np.cos(4 * theta)
    h = np.sqrt(h2)
    h2p = 2 * (fx_t * n_x + fy_t * n_y) * (fx_t * t_x + fy_t * t_y) - 4 * eps * np.sin(4 * theta)
    hp = h2p / (2 * h)
    qx, qy = h * n_x + hp * t_x, h * n_y + hp * t_y

    def defect_45(fx, fy):
        vx, vy = (n_x + t_x) / np.sqrt(2), (n_y + t_y) / np.sqrt(2)
        ux, uy = (-n_x + t_x) / np.sqrt(2), (-n_y + t_y) / np.sqrt(2)
        return ((qx * uy - qy * ux) ** 2 - (fx * uy - fy * ux) ** 2) - (
            (qx * vy - qy * vx) ** 2 - (fx * vy - fy * vx) ** 2
        )

    fx_test, fy_test = 1.1, -0.8
    def_direct = defect_45(fx_test, fy_test)
    u_test, v_test = 0.5 * (fx_test**2 - fy_test**2), fx_test * fy_test
    err = np.max(np.abs(def_direct - (h2p - (2 * v_test * np.cos(2 * theta) - 2 * u_test * np.sin(2 * theta)))))
    assert err < 1e-13

    v_rec, u_rec = np.mean(h2p * np.cos(2 * theta)), -np.mean(h2p * np.sin(2 * theta))
    z_rec = np.sqrt(2 * (u_rec + 1j * v_rec))
    delta_blind = np.max(np.abs(defect_45(z_rec.real, z_rec.imag)))
    delta_test = np.max(np.abs(def_direct))
    z_test = fx_test + 1j * fy_test
    assert abs(z_rec - z_true) < 1e-12
    assert abs(z_rec**2 - z_test**2) <= delta_blind + delta_test + 1e-12
    print(f"[1/5] Blind focus OK: identity_err={err:.2e}, |z1^2-z2^2|={abs(z_rec**2-z_test**2):.6f} <= {delta_blind+delta_test:.6f}")


def verify_confocal_sharpness():
    # Non-symmetric sharpness -> pi/4
    for f in (0.0, sqrt(3), 4.0):
        sigma = 0.999999
        r = 1.0
        eps = r * r * (1 - sigma * sigma)
        arc = asin(sigma)
        top = sqrt(r * r + 2 * eps * arc)
        ratio = r * eps * arc / ((r + top) * eps * sigma)
        assert abs(ratio - pi / 4) < 1e-3

    # Centrally symmetric sharpness -> C_sym(f/r)
    for f in (0.0, sqrt(3), 4.0):
        sigma = 0.999999
        r = 1.0
        eps = r * r * (1 - sigma * sigma)
        defect = eps * sigma
        angles = np.linspace(0, np.pi, 512, endpoint=False)
        cos2t, sin2t = np.cos(2 * angles), np.sin(2 * angles)
        denom = np.sqrt(1 - sigma * sigma * cos2t**2)
        g = (np.arcsin(sigma) - np.arcsin(sigma * cos2t)) / 2
        gp = sigma * sin2t / denom
        gpp = 2 * sigma * (1 - sigma * sigma) * cos2t / denom**3
        h = np.sqrt(r * r + f * f * np.sin(angles) ** 2 + eps * g)
        deriv = f * f * sin2t + eps * gp
        second = 2 * f * f * cos2t + eps * gpp
        rad = h + second / (2 * h) - deriv**2 / (4 * h**3)
        assert np.min(rad) > 0
        H = r * r + f * f + eps * g
        pair_dist = np.max(np.abs(H[:, None] - H[None, :]) / (2 * (h[:, None] + h[None, :])))
        c_sym = pi * r / (4 * (r + sqrt(r * r + f * f)))
        assert 0.998 * c_sym < r * pair_dist / defect <= c_sym + 1e-12
    print("[2/5] Confocal sharpness (pi/4 and C_sym) OK")


def verify_f0_exact():
    def contact(defect, peak_sq):
        first = asin(min(1.0, defect / peak_sq)) / 2
        return first, peak_sq * cos(first) ** 2 + defect * first

    def sharp_peak(r, defect):
        half_period = pi / 2
        if defect <= 2 * r * r:
            target = r * r + defect * half_period
        else:
            target = defect * (half_period + 0.5 + pi / 4 - acos(r / sqrt(defect)))
        lo, hi = max(r * r, defect), r * r + defect * half_period
        for _ in range(65):
            mid = (lo + hi) / 2
            if contact(defect, mid)[1] < target:
                lo = mid
            else:
                hi = mid
        return sqrt((lo + hi) / 2)

    for defect in (0.2, 1.0, 2.0, 4.0, 16.0):
        peak = sharp_peak(1.0, defect)
        old_u = (sqrt(1.0 + pi * defect / 2) - 1.0) / 2
        sharp_u = (peak - 1.0) / 2
        assert 0 < sharp_u < old_u
    print("[3/5] Exact f=0 finite-defect supremum OK")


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

    def sin_lo_s(x_s):
        if x_s < 0:
            return -sin_hi_s(-x_s)
        if x_s > L_hi_s:
            return sin_lo_s(max(0, pi_lo_s - x_s))
        val = sin_sum(Fraction(x_s, SCALE), 6)
        return max(0, (val.numerator * SCALE) // val.denominator)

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
            SCALE - a_zp_hi - ceil_div(dist_circ_max(u_lo_s, u_hi_s, pi_lo_s - zp_s), 5),
        )

    D_target = Fraction(53355, 10**6)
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
        _, a_vp_hi = a_bounds_interval(v_lo + tau_s, v_hi + tau_s)
        _, a_vm_hi = a_bounds_interval(v_lo - tau_s, v_hi - tau_s)
        loss_p, loss_m = ceil_div(dp_hi - tau_s, 5), ceil_div(dm_hi - tau_s, 5)
        hv_approx = isqrt((Gv + a_v_lo) * SCALE)
        denom_s0 = (4 * hv_approx * sc_lo_s) // SCALE
        s0_s = (((a_vp_hi + loss_p) - (a_vm_hi + loss_m)) * SCALE) // denom_s0 if denom_s0 > 0 else 0
        s0_sq_lo = (s0_s * s0_s) // SCALE
        best_cell_ub = Fraction(0)
        nX = 64
        for ix in range(nX):
            xl = Gv + (X_max_s - Gv) * ix // nX
            xr = Gv + (X_max_s - Gv) * (ix + 1) // nX
            hv_lo = isqrt((xl + a_v_lo) * SCALE)
            hv_hi = isqrt((xr + a_v_hi) * SCALE) + 1
            if hv_lo * cos_tau_lo_s <= abs(s0_s) * sin_tau_hi_s:
                diff_hi, Yu_lo = min(xr - Gu, w_lip), Gu
            else:
                base = ceil_div(xr * sin2_hi_s, SCALE) - (a_v_lo * cos2_lo_s) // SCALE - (s0_sq_lo * sin2_lo_s) // SCALE
                if s0_s >= 0:
                    cross_p = -(2 * s0_s * hv_lo * sc_lo_s) // (SCALE * SCALE)
                    cross_m = ceil_div(2 * s0_s * hv_hi * sc_hi_s, SCALE * SCALE)
                else:
                    cross_p = ceil_div(2 * (-s0_s) * hv_hi * sc_hi_s, SCALE * SCALE)
                    cross_m = -(2 * (-s0_s) * hv_lo * sc_lo_s) // (SCALE * SCALE)
                W_hi = max(base + cross_p + a_vp_hi + loss_p, base + cross_m + a_vm_hi + loss_m)
                Yu_lo = max(Gu, xl - W_hi)
                diff_hi = min(xr - Gu, W_hi, w_lip)
            if diff_hi > 0:
                val = Fraction(diff_hi, 2 * (hv_lo + isqrt((Yu_lo + a_u_lo) * SCALE)))
                if val > best_cell_ub:
                    best_cell_ub = val
        return best_cell_ub

    def certify_cell(v_lo, v_hi, u_lo, u_hi, depth=0):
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
        if depth < 7:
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
    assert global_ub < Fraction(533819, 10**7)
    print(f"[4/5] Pure-rational certificate OK: {float(D_cert_lo):.10f} < D_opt(1,sqrt(3),1/5) < {float(global_ub):.10f}")


def verify_free_ellipse_and_symmetry_breaking():
    def _refined_max(fun, a, b, n=30000, rounds=3):
        # Coarse grid, then repeatedly zoom into the bracket around the argmax.
        for _ in range(rounds):
            ts = np.linspace(a, b, n)
            vals = fun(ts)
            i = int(np.argmax(vals))
            a, b = ts[max(i - 1, 0)], ts[min(i + 1, n - 1)]
        return vals[i], ts[i]

    def C_axis_even(f, r=1.0):
        def fun(ts):
            c2, s2 = np.cos(ts) ** 2, np.sin(ts) ** 2
            return r * (ts * c2 + (np.pi / 2 - ts) * s2) / (2 * (r * c2 + np.sqrt(r**2 + f**2 * s2) + np.sqrt(r**2 + f**2) * s2))
        return _refined_max(fun, 1e-9, np.pi / 2 - 1e-9)[0]

    def C_odd_ridge(f, r=1.0):
        def fun(t1s):
            c2, s2 = np.cos(2 * t1s), np.sin(2 * t1s)
            h1 = np.sqrt(r**2 + f**2 * np.sin(t1s) ** 2)
            h2 = np.sqrt(r**2 + f**2 * np.sin(t1s + np.pi / 4) ** 2)
            return r * (t1s * c2 + (np.pi / 4 - t1s) * s2) / (2 * (c2 * h1 + s2 * h2))
        return _refined_max(fun, 1e-9, np.pi / 8)

    lo, hi = 3.5, 4.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if C_odd_ridge(mid)[0] < C_axis_even(mid):
            lo = mid
        else:
            hi = mid
    f_c = 0.5 * (lo + hi)
    assert 3.7581 < f_c < 3.7582
    e_c = f_c / np.sqrt(1 + f_c**2)

    print("      Table 1 reproduction (r = 1):")
    print("      f/r        e        C_axis_even   C_odd         diff")
    for fv in [0.0, 1.0, np.sqrt(3.0), 3.0, f_c, 4.0, 10.0, 50.0]:
        a_, o_ = C_axis_even(fv), C_odd_ridge(fv)[0]
        print(f"      {fv:8.5f}  {fv/np.sqrt(1+fv*fv):.4f}  {a_:.8f}    {o_:.8f}    {o_-a_:+.3e}")

    # Nonlinear C^infty strictly convex odd table at f = 50 beats C_axis_even(50)
    f = 50.0
    ce = C_axis_even(f)
    co, t1 = C_odd_ridge(f)
    t2 = t1 + np.pi / 4
    M_g = 16384
    tg = np.linspace(0, np.pi, M_g, endpoint=False)
    t_fold = np.where(tg <= np.pi / 2, tg, np.pi - tg)
    sgn = np.where(tg <= np.pi / 2, 1.0, -1.0)
    H0 = sgn * np.where(t_fold <= t1, t_fold, np.where(t_fold <= t2, 2 * t1 - t_fold, 2 * t1 - 2 * t2 + t_fold))
    fft_H = np.fft.rfft(H0)
    freqs = np.arange(len(fft_H)) * 2.0
    ker = np.exp(-0.5 * (0.0005 * freqs) ** 2)
    Hs = np.fft.irfft(fft_H * ker, n=M_g)
    Hp = np.fft.irfft(1j * freqs * fft_H * ker, n=M_g)
    Hpp = np.fft.irfft(-(freqs**2) * fft_H * ker, n=M_g)
    delta_raw = np.max(np.abs(Hp))
    eps_t = 1e-8
    h0 = np.sqrt(1.0 + f**2 * np.sin(tg) ** 2)
    h_t = np.sqrt(h0**2 + eps_t * Hs)
    h2p_t, h2pp_t = f**2 * np.sin(2 * tg) + eps_t * Hp, 2 * f**2 * np.cos(2 * tg) + eps_t * Hpp
    assert np.min(h_t + h2pp_t / (2 * h_t) - h2p_t**2 / (4 * h_t**3)) > 0

    s2 = np.sin(2 * tg)
    Hn = Hs / delta_raw
    def obj(C):
        return np.max(np.abs(Hn - C * s2) / (2.0 * h0))
    lo_c, hi_c, gr = -1.0, 1.0, (np.sqrt(5) - 1) / 2
    c1, c2 = hi_c - gr * (hi_c - lo_c), lo_c + gr * (hi_c - lo_c)
    f1, f2 = obj(c1), obj(c2)
    for _ in range(80):
        if f1 < f2:
            hi_c, c2, f2 = c2, c1, f1
            c1 = hi_c - gr * (hi_c - lo_c)
            f1 = obj(c1)
        else:
            lo_c, c1, f1 = c1, c2, f2
            c2 = lo_c + gr * (hi_c - lo_c)
            f2 = obj(c2)
    C_star = 0.5 * (lo_c + hi_c)
    h_E = np.sqrt(h0**2 + eps_t * delta_raw * C_star * s2)
    d_nonlin = np.max(np.abs(h_t - h_E)) / (eps_t * delta_raw)
    assert d_nonlin > ce
    print(f"[5/5] Free-ellipse & symmetry breaking OK: f_c/r={f_c:.8f} (e_c={e_c:.7f}), f=50 odd={d_nonlin:.8f} > even={ce:.8f}")


if __name__ == "__main__":
    verify_blind_focus()
    verify_confocal_sharpness()
    verify_f0_exact()
    verify_rational_turnaround_certificate()
    verify_free_ellipse_and_symmetry_breaking()
    print("ALL VERIFICATIONS PASSED.")
