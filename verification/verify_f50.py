"""Rational bounds for even three-point alternation and an odd four-point witness."""
from functools import lru_cache
from fractions import Fraction as F
from math import factorial, isqrt

S = 10**12
# Consecutive decimal bounds on pi (also checked below using Machin's identity).
P = F(3141592653589793, 10**15)
U = P + F(1, 10**15)
def atan_sum(x, n):
    return sum((-1)**j*x**(2*j+1)/(2*j+1) for j in range(n))
def machin(n, m):
    return 16*atan_sum(F(1,5), n)-4*atan_sum(F(1,239), m)
assert P < machin(14,15) < machin(15,14) < U
def floor(x):
    return x.numerator//x.denominator
def ceil(x):
    return -floor(-x)
def sin_sum(x, n):
    return sum((-1)**j*x**(2*j+1)/factorial(2*j+1) for j in range(n))
@lru_cache(None)
def point(j, focal_ratio=50):
    # t=(pi/2)*j/N. Bound sin(t) using monotonicity and Taylor remainders.
    lo, hi = P*j/(2*N), U*j/(2*N)
    sl = max(0,floor(S*sin_sum(lo,10)))
    sh = S if j==N else ceil(S*sin_sum(hi,11))
    return floor(S*lo),ceil(S*hi),sl*sl,sh*sh,isqrt(S*S+focal_ratio**2*sl*sl)
N=2**19
def term_upper(weight_lo, weight_hi, coeff):
    return (weight_hi if coeff>=0 else weight_lo)*coeff
def certify(focal_ratio=50, even_bound=F(964,100000)):
    twice_bound=2*even_bound
    def at(j):
        return point(j, focal_ratio)
    stack=[((0,N),(0,N),(0,N))]
    count=0
    while stack:
        box=stack.pop()
        (a,A),(b,B),(c,C)=box
        if a>B or b>C or a>C: continue
        count+=1
        # Clear the denominator in each gap minus twice_bound*(h_i+h_j).
        left=(at(B)[1]-at(a)[0])*twice_bound.denominator-twice_bound.numerator*(at(a)[4]+at(b)[4])
        right=(at(C)[1]-at(b)[0])*twice_bound.denominator-twice_bound.numerator*(at(b)[4]+at(c)[4])
        def weight(i,I,j,J):
            return max(0,at(j)[2]-at(I)[3]),max(0,at(J)[3]-at(i)[2])
        if term_upper(*weight(b,B,c,C),left)+term_upper(*weight(a,A,b,B),right)<=0: continue
        i=max(range(3),key=lambda n:box[n][1]-box[n][0])
        l,r=box[i]; m=(l+r)//2
        assert l<m<r,box
        for interval in [(l,m),(m,r)]:
            stack.append(box[:i]+(interval,)+box[i+1:])
    return count
def odd(focal_ratio=50, t=F(6,125), threshold=F(96527,10**7)):
    v=U/4+t
    s0,s1=sin_sum(2*t,10),sin_sum(2*t,11)
    # cos(2t) bracket, positive arguments.
    def cos_sum(x,n):
        return sum((-1)**j*x**(2*j)/factorial(2*j) for j in range(n))
    c0,c1=cos_sum(2*t,10),cos_sum(2*t,11)
    def h_upper(x):
        return F(isqrt(ceil(S*S*(1+focal_ratio**2*sin_sum(x,11)**2)))+1,S)
    lower=(c0*t+s0*(P/4-t))/(2*(c1*h_upper(t)+s1*h_upper(v)))
    assert lower>threshold
    return float(lower)
if __name__=='__main__':
    for ratio,t,even,odd_min in [
        (8, F(146,1000), F(48484,10**6), F(48488,10**6)),
        (10,F(128,1000), F(40435,10**6), F(40441,10**6)),
        (20,F(85,1000), F(22288,10**6), F(22302,10**6)),
        (50,F(6,125), F(964,100000), F(96527,10**7)),
        (100,F(30,1000), F(4985,10**6), F(5001,10**6)),
    ]:
        assert odd_min > even
        print(ratio, odd(ratio,t,odd_min), float(even), certify(ratio,even))
