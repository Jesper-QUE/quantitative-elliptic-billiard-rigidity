"""Uniform even upper bound with weight sin(t), and a high-eccentricity odd witness."""
from fractions import Fraction
from math import isqrt
from verify_f50 import N, S, ceil, odd, point, term_upper
from functools import lru_cache

@lru_cache(None)
def trig(j):
    _, t_hi, sl_sq, sh_sq, _ = point(j)
    sl, sh = isqrt(sl_sq), isqrt(sh_sq)
    ratio_hi = ceil(Fraction(t_hi*S, sl)) if j else S
    return sl, sh, ratio_hi

def certify_even():
    # For 0<t<=u compare the upper endpoint at u to the lower endpoint at t
    # for the common coefficient of sin^2(t). The reverse sign follows by -H.
    stack = [(0,N,0,N)]
    count = 0
    limit = 21*S//20
    while stack:
        a,b,c,d = stack.pop()
        if a>d:
            continue
        count += 1
        if trig(d)[2]<=limit:
            continue
        first = trig(b)[2]-limit
        second = trig(d)[2]-limit-(2*point(a)[0]*S)//trig(d)[1]
        total = term_upper(trig(c)[0],trig(d)[1],first)
        total += term_upper(trig(a)[0],trig(b)[1],second)
        if total<=0:
            continue
        if b-a>=d-c:
            m=(a+b)//2
            assert a<m<b
            stack.extend([(a,m,c,d),(m,b,c,d)])
        else:
            m=(c+d)//2
            assert c<m<d
            stack.extend([(a,b,c,m),(a,b,m,d)])
    return count

if __name__=='__main__':
    print('even boxes:',certify_even())
    print('scaled odd lower at 2000:',2000*odd(2000,Fraction(1,200),Fraction(5277,10**4*2000)))
