"""Enclose the local odd/even endpoint crossing using integer interval arithmetic.

Run with Python 3, assertions enabled. Angle derivatives refer to t (odd)
and q = pi/2 - 2a (even). Envelope slopes use partial derivatives in x.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import isqrt

from verify_f50 import machin

S = 10**42

@dataclass(frozen=True)
class I:
    lo: int
    hi: int

    def __post_init__(self):
        assert self.lo <= self.hi

    def __add__(self, other):
        other = enc(other)
        return I(self.lo + other.lo, self.hi + other.hi)

    __radd__ = __add__

    def __neg__(self):
        return I(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-enc(other))

    def __rsub__(self, other):
        return enc(other) + (-self)

    def __mul__(self, other):
        other = enc(other)
        vals = [a*b for a in (self.lo,self.hi) for b in (other.lo,other.hi)]
        return I(min(vals)//S, -(-max(vals)//S))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = enc(other)
        assert other.lo*other.hi > 0
        return self * I(S*S//other.hi, -(-S*S//other.lo))

    def sqrt(self):
        assert self.lo > 0
        return I(isqrt(self.lo*S), isqrt(self.hi*S)+1)

    def midpoint(self):
        m = (self.lo+self.hi)//2
        return I(m,m)

    def intersection(self, other):
        return I(max(self.lo,other.lo), min(self.hi,other.hi))

def enc(x, y=None):
    if isinstance(x,I):
        return x
    a, b = Fraction(x)*S, Fraction(x if y is None else y)*S
    return I(a.__floor__(),b.__ceil__())

pi = enc(machin(32,33),machin(33,32))
band = enc("3.758125837","3.758125841")
even_a = enc(".517714397",".517714400")
angles = {"odd":enc(".217136942",".217136945"), "even":pi/2-2*even_a}

def sincos(a):
    m = a.midpoint()
    assert abs(m.lo) <= 2*S
    mm = -m*m
    c, s = enc(1), m
    ct, st = c, s
    for k in range(1,22):
        ct, st = ct*mm/(2*k*(2*k-1)), st*mm/(2*k*(2*k+1))
        c, s = c+ct, s+st
    # 2^44/44! < 1e-40. Both trig functions are 1-Lipschitz.
    err = a.hi-m.lo+100
    return s+I(-err,err), c+I(-err,err)

def profile(kind, t, x):
    s,c = sincos(t)
    def weight(s,c):
        y = x*s
        h = (1+y*y).sqrt()
        return h, x*y*c/h, (1+x*x)/(h*h*h)-h, y*s/h

    h, hp, hpp, hx = weight(s,c)
    if kind == "odd":
        A,B = 1-2*s*s, 2*s*c
        v = pi/4-t
        H, Hp, Hpp, Hx = weight(*sincos(t+pi/4))
        N = t*A+v*B
        Np = A-B-2*t*B+2*v*A
        Npp = -4*(A+B+N)
        D = A*h+B*H
        Dp = 2*(A*H-B*h)+A*hp+B*Hp
        Dpp = -4*D+4*(A*Hp-B*hp)+A*hpp+B*Hpp
        Dx = A*hx+B*Hx
    else:
        H = (1+x*x).sqrt()
        B, Bp, Bpp = s*s, 2*s*c, 2*(1-2*s*s)
        v = pi/2-2*t
        N, Np, Npp = t+v*B, 1-2*B+v*Bp, -4*Bp+v*Bpp
        D = h+1+(H-1)*B
        Dp, Dpp, Dx = hp+(H-1)*Bp, hpp+(H-1)*Bpp, hx+x*B/H
    value = N/(2*D)
    first = (Np-2*value*Dp)/(2*D)
    second = (Npp-2*value*Dpp-4*first*Dp)/(2*D)
    return value, first, second, -value*Dx/D

def prove_global_profiles():
    # Each entire candidate angle domain is covered. Inside the chosen
    # basin the profile is strictly concave. Outside, bound its height
    # by a common rational separator below the central test value.
    for kind, limit, basin in (
        ("odd",pi/8,enc(".20",".235")),
        ("even",pi/2,enc(".51",".56")),
    ):
        threshold=enc(".08501223")
        assert profile(kind,angles[kind].midpoint(),band)[0].lo > threshold.hi
        pieces=[(0,basin.lo,False),(basin.lo,basin.hi,True),(basin.hi,limit.hi,False)]
        count=0
        while pieces:
            l,r,inside=pieces.pop()
            m=(l+r)//2
            if r-l <= S//64:
                val,_,curvature,_=profile(kind,I(l,r),band)
                if (curvature.hi<0 if inside else val.hi<threshold.lo):
                    count+=1
                    continue
            assert r-l>S//10**10
            pieces.extend(((l,m,inside),(m,r,inside)))
        print(kind,"global profile cells",count)

def prove_families():
    for kind,t in angles.items():
        assert profile(kind,t,band)[2].hi < 0
        # Parameter subdivision reduces dependency in the boundary signs.
        for j in range(32):
            x = I(band.lo+(band.hi-band.lo)*j//32,band.lo+(band.hi-band.lo)*(j+1)//32)
            assert profile(kind,I(t.lo,t.lo),x)[1].lo > 0, kind
            assert profile(kind,I(t.hi,t.hi),x)[1].hi < 0, kind
    # For q=pi/2-2a, the symmetric outer angle centers in the graph
    # verifier use exactly even_a. Tighten the converted q bounds to absorb
    # outward rounding in pi and in the two changes of coordinates.
    q = contract("even",band)
    a = pi/4-q/2
    assert even_a.lo < a.lo <= a.hi < even_a.hi
    derivative = profile("odd",angles["odd"],band)[3]-profile("even",angles["even"],band)[3]
    assert derivative.lo > enc("1.2e-6").hi and derivative.hi < enc("1.3e-6").lo
    return derivative

def contract(kind,x):
    t=angles[kind]
    for _ in range(6):
        m=t.midpoint()
        t=t.intersection(m-profile(kind,m,x)[1]/profile(kind,t,x)[2])
    return t

def gap(x):
    heights=[]
    for kind in ("odd","even"):
        t=contract(kind,x)
        m=t.midpoint()
        value=profile(kind,m,x)[0]
        # Integrate the derivative along the final isolating interval.
        heights.append(value+profile(kind,t,x)[1]*(t-m))
    return heights[0]-heights[1]

def main():
    derivative=prove_families()
    prove_global_profiles()
    left,right=I(band.lo,band.lo),I(band.hi,band.hi)
    assert gap(left).hi<0 and gap(right).lo>0
    for _ in range(44):
        m=I(left.lo,right.hi).midpoint()
        g=gap(m)
        if g.hi<0: left=m
        elif g.lo>0: right=m
        else: break
    assert enc("3.7581258376529665857995").hi < left.lo
    assert right.hi < enc("3.7581258376529665857998").lo
    crossing=I(left.lo,right.hi)
    profiles=[profile(kind,contract(kind,crossing),crossing) for kind in ("even","odd")]
    left_slope,right_slope=[values[3] for values in profiles]
    jump=right_slope-left_slope
    for value,l,r in (
        (profiles[0][0],"0.0850122424096056","0.0850122424096058"),
        (left_slope,"-0.0152864570479117","-0.0152864570479115"),
        (right_slope,"-0.0152852273569735","-0.0152852273569733"),
        (jump,"0.0000012296909382026","0.0000012296909382028"),
    ):
        assert enc(l).hi<value.lo<=value.hi<enc(r).lo
    print("one-sided slopes and jump verified",left_slope.lo/S,right_slope.hi/S,jump.lo/S)
    def decimal(n):
        return f'{n//S}.{n%S:042d}'
    print("crossover bracket",decimal(left.lo),decimal(right.hi))
    print("gap derivative",derivative.lo/S,derivative.hi/S)
    t=contract("odd",enc("3.75812584"))
    assert enc(".21713694356").hi < t.lo <= t.hi < enc(".21713694358").lo
    g=gap(enc("3.75812584"))
    print("endpoint gap at reference",g.lo/S,g.hi/S)
    assert g.lo > enc("2.88612e-15").hi and g.hi < enc("2.88613e-15").lo

if __name__=="__main__":
    main()
