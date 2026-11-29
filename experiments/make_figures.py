"""
Generate publication-quality vector figures for main.tex:
  1. fig_constants.pdf : Sharp small-defect constants vs f/r + zoomed symmetry-breaking crossing.
  2. fig_extremals.pdf : Finite-defect f=0 exact vs Lipschitz bound + f=sqrt(3), Delta=0.2 2-piece table.
"""

import numpy as np
import matplotlib.pyplot as plt
from math import acos, asin, cos, pi, sqrt

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
})


def C_axis_even(f, r=1.0):
    ts = np.linspace(1e-6, np.pi / 2 - 1e-6, 10000)
    c2, s2 = np.cos(ts) ** 2, np.sin(ts) ** 2
    return np.max(r * (ts * c2 + (np.pi / 2 - ts) * s2) / (2 * (r * c2 + np.sqrt(r**2 + f**2 * s2) + np.sqrt(r**2 + f**2) * s2)))


def C_odd_ridge(f, r=1.0):
    t1s = np.linspace(1e-6, np.pi / 8, 10000)
    c2, s2 = np.cos(2 * t1s), np.sin(2 * t1s)
    h1 = np.sqrt(r**2 + f**2 * np.sin(t1s) ** 2)
    h2 = np.sqrt(r**2 + f**2 * np.sin(t1s + np.pi / 4) ** 2)
    return np.max(r * (t1s * c2 + (np.pi / 4 - t1s) * s2) / (2 * (c2 * h1 + s2 * h2)))


def make_fig_constants():
    fs = np.linspace(0.0, 8.0, 120)
    c_sym = np.pi / (4 * (1 + np.sqrt(1 + fs**2)))
    c_even = np.array([C_axis_even(f) for f in fs])
    c_odd = np.array([C_odd_ridge(f) for f in fs])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    # Left panel: sharp constants vs f/r
    ax1.axhline(np.pi / 4, color="#555555", ls="--", lw=1.2, label=r"General confocal ($\pi/4$)")
    ax1.plot(fs, c_sym, color="#1f77b4", lw=2.0, label=r"Centrally sym. confocal $C_{\mathrm{sym}}(f/r)$")
    ax1.plot(fs, c_even, color="#d62728", lw=2.0, label=r"Free ellipse $C_{\mathrm{axis,even}}(f/r)$")
    ax1.set_xlabel(r"Focal ratio $f/r$")
    ax1.set_ylabel(r"Small-defect ratio $\limsup_{\delta\to 0}\, r\,d/\delta$")
    ax1.set_title("(a) Small-defect expressions")
    ax1.set_xlim(0, 8)
    ax1.set_ylim(0, 0.85)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.9)

    # Right panel: symmetry-breaking difference C_odd - C_axis_even
    fs_zoom = np.linspace(0.0, 12.0, 160)
    diff = np.array([C_odd_ridge(f) - C_axis_even(f) for f in fs_zoom]) * 1e5
    ax2.axhline(0.0, color="#333333", ls="--", lw=1.0)
    ax2.axvline(3.758, color="#2ca02c", ls=":", lw=1.5, label=r"Near $f/r \approx 3.758$")
    ax2.plot(fs_zoom, diff, color="#9467bd", lw=2.0, label=r"$(C_{\mathrm{odd}} - C_{\mathrm{axis,even}})\times 10^5$")
    ax2.fill_between(fs_zoom, 0, diff, where=(diff > 0), color="#9467bd", alpha=0.18)
    ax2.set_xlabel(r"Focal ratio $f/r$")
    ax2.set_ylabel(r"$(C_{\mathrm{odd}} - C_{\mathrm{axis,even}})\times 10^5$")
    ax2.set_title("(b) Numerical comparison of candidate expressions")
    ax2.set_xlim(0, 12)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper left", frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig("fig_constants.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig_extremals():
    def contact(defect, peak_sq):
        first = asin(min(1.0, defect / peak_sq)) / 2
        return first, peak_sq * cos(first) ** 2 + defect * first

    def sharp_peak(r, defect):
        if defect == 0:
            return r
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

    deltas = np.linspace(0.0, 12.0, 200)
    lip_u = (np.sqrt(1.0 + np.pi * deltas / 2) - 1.0) / 2
    exact_u = np.array([(sharp_peak(1.0, d) - 1.0) / 2 for d in deltas])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))

    # Left panel: f=0 Lipschitz vs exact convex supremum
    ax1.plot(deltas, lip_u, color="#7f7f7f", ls="--", lw=1.8, label=r"Lipschitz bound $(\sqrt{1+\pi\Delta/2}-1)/2$")
    ax1.plot(deltas, exact_u, color="#1f77b4", lw=2.2, label=r"Exact convex supremum $D_{\mathrm{opt}}(1,0,\Delta)$")
    ax1.axvline(2.0, color="#d62728", ls=":", lw=1.4, label=r"Regime switch $\Delta = 2r^2$")
    ax1.set_xlabel(r"Defect budget $\Delta$ ($r=1, f=0$)")
    ax1.set_ylabel(r"Maximal Hausdorff distance $d_*(K)$")
    ax1.set_title(r"(a) Exact finite-defect supremum ($f=0$)")
    ax1.set_xlim(0, 12)
    ax1.set_ylim(0, 1.8)
    ax1.grid(True, alpha=0.25)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.9)

    # Right panel: 2-piece extremal profile h(t) - h_E(t) for f=sqrt(3), r=1, Delta=0.2
    k, Delta, L = 3.0, 0.2, np.pi / 2
    p = 0.5 * np.arcsin(Delta / k)
    Q = 1.0 + Delta * p - k * np.sin(p) ** 2
    def P_func(X):
        a0 = 0.5 * np.arcsin(Delta / (X + k))
        return X - (X + k) * np.sin(a0) ** 2 + Delta * a0
    lo, hi = 1.0, Q
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if P_func(mid) < Q:
            lo = mid
        else:
            hi = mid
    X = 0.5 * (lo + hi)
    a0 = 0.5 * np.arcsin(Delta / (X + k))
    t = np.linspace(0, L, 1000)
    h = np.where(t <= a0, np.sqrt(X) * np.cos(t), np.sqrt(Q - Delta * t + k * np.sin(t) ** 2))
    # Best confocal ellipse for this 2-piece table:
    D_star = (X - (Q - Delta * L)) / (2 * (np.sqrt(X) + np.sqrt(Q - Delta * L + k)))
    b_star = np.sqrt(X) - D_star
    h_E = np.sqrt(b_star**2 + k * np.sin(t) ** 2)

    ax2.plot(t, (h - h_E) * 1e2, color="#d62728", lw=2.0, label=r"$(h(t) - h_{E^*}(t))\times 10^2$")
    ax2.axhline(D_star * 1e2, color="#333333", ls="--", lw=1.0, label=r"$\pm D_* \approx \pm 5.335\times 10^{-2}$")
    ax2.axhline(-D_star * 1e2, color="#333333", ls="--", lw=1.0)
    ax2.axvline(a0, color="#2ca02c", ls=":", lw=1.4, label=r"Cosine-to-linear join $a_0 \approx 0.025$")
    ax2.set_xlabel(r"Normal angle $t \in [0, \pi/2]$")
    ax2.set_ylabel(r"Support deviation $(h - h_{E^*})\times 10^2$")
    ax2.set_title(r"(b) Extremal 2-piece deviation ($f=\sqrt{3}, \Delta=1/5$)")
    ax2.set_xlim(0, L)
    ax2.grid(True, alpha=0.25)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig("fig_extremals.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    make_fig_constants()
    make_fig_extremals()
    print("Generated fig_constants.pdf and fig_extremals.pdf")
