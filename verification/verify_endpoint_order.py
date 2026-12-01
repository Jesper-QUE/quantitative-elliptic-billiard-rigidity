"""Compare a concrete odd witness with the local even endpoint at x=3.75812584.

Run verify_valley.js --even-endpoint --geometry --odd-slope --even-strip
for the stationary bracket, derivative bounds, and peak-location checks.
All arithmetic preceding the final diagnostic prints is rational.
"""
from math import isqrt

from verify_f50 import F, floor, machin, sin_sum


pi_lo, pi_hi = machin(24, 25), machin(25, 24)
x = F("3.75812584")
scale = 10**23


def sine(lo, hi):
    assert 0 <= lo <= hi < pi_lo / 2
    return sin_sum(lo, 12), sin_sum(hi, 13)


def height_bounds(s_lo, s_hi):
    def root(s):
        return F(isqrt(floor(scale**2 * (1 + x*x*s*s))), scale)
    return root(s_lo), root(s_hi) + F(1, scale)


t = F(".217136943568418")
s0, s1 = sine(2*t, 2*t)
c0, c1 = sine(pi_lo/2 - 2*t, pi_hi/2 - 2*t)
h1 = height_bounds(*sine(t, t))[1]
h2 = height_bounds(*sine(t + pi_lo/4, t + pi_hi/4))[1]
odd_lower = (t*c0 + (pi_lo/4-t)*s0) / (2*(c1*h1 + s1*h2))

# q = pi/2 - 2a. Choose a rational evaluation point at the bracket midpoint.
anchor = F(".517714398435")
q = (pi_lo+pi_hi)/4 - 2*anchor
error = 2*F("1e-11") + (pi_hi-pi_lo)/4
s0, s1 = sine(q, q)
c0, c1 = 1-s1*s1, 1-s0*s0  # cos(q)^2
h0 = height_bounds(s0, s1)[0]
H0 = height_bounds(1, 1)[0]
even_upper = (q*c1 + (pi_hi/2-q)*s1*s1) / (2*(h0+c0+H0*s0*s0))

# For E=N/D on [0,pi/2], N<=2, |N'|<3, |N''|<8, D>=2,
# |D'|<14, |D''|<42, by h+h''=(1+x*x)/h^3 and |h'|<=x.
# Twice differentiating the quotient gives |E''|<150. E'(q_even)=0.
even_upper += 75*error**2
gap = odd_lower-even_upper
print("odd witness lower (approx.):", float(odd_lower))
print("even endpoint upper (approx.):", float(even_upper))
print("certified gap lower bound (approx.):", float(gap))
assert gap > F("1e-15")


# Height anchor for the monotone strip checked by verify_valley.js.
# Use absolute cofactors and collect their coefficients in the numerator.
a = F(".004")
u = F(".21713991298709254")
b = F(".001898954063605002")
pi_mid = F('3.14159265358979323846264338328')
assert abs(pi_hi-pi_mid)<F('1e-28') and abs(pi_lo-pi_mid)<F('1e-28')
def abs_sine_bounds(y, pad):
    # All arguments are within pad of y. Reflection handles angles beyond pi/2.
    y = abs(y)
    if y > pi_mid/2:
        y = pi_mid-y
    lo, hi = sine(y-pad, y+pad)
    return F(floor(lo*scale),scale), F(-floor(-hi*scale),scale)


def balanced_upper(a,u,b):
    v = u+pi_mid/4
    angles = [a-v,b-u,b+u,a+v]
    gaps = [angles[i+1]-angles[i] for i in range(3)] + [pi_mid+angles[0]-angles[3]]
    pad = F("4e-28")

    numerator_upper = denominator_lower = F(0)
    for i in range(4):
        d, e = gaps[(i+1)%4], gaps[(i+2)%4]
        w_lo = w_hi = F(1)
        for y in (d,e,d+e):
            lo, hi = abs_sine_bounds(y,pad)
            w_lo *= lo
            w_hi *= hi
        coeff = sum((-1)**(i+j)*gaps[j] for j in range(i,4)) + 4*pad
        numerator_upper += coeff*(w_hi if coeff >= 0 else w_lo)
        denominator_lower += 2*w_lo*height_bounds(*abs_sine_bounds(angles[i],pad))[0]

    return numerator_upper/denominator_lower

# Gradient norm < 1.1e-12 and strong concavity > .4 at this section,
# checked by the companion JS anchor test. Completing the square bounds the gain.
peak_upper = balanced_upper(a,u,b) + F("1.1e-12")**2/F(".8")
assert odd_lower-peak_upper > F("2.5e-13")
print("odd witness minus first monotone slice exceeds 2.5e-13")

# The JS even-cap check bounds the centerline second derivative and the
# transverse gain. Endpoint values here use rational arithmetic.
mesh = F("1e-6")
nodes = []
for i in range(-110,111):
    s = i*mesh
    u = F(".267663123461337")+s*(F(".1977")+s*F(".198"))
    b = F(".267620656745782")+s*(F(".60447")+s*F(".265"))
    nodes.append(balanced_upper(F(".51761")+s,u,b))
curved_peak_upper = max(nodes)+F(".001")*mesh**2/8+F("5e-9")**2/F(".2")
print("even-cap gap lower bound (approx.):",float(odd_lower-curved_peak_upper))
assert odd_lower-curved_peak_upper > F("2.6e-15")
