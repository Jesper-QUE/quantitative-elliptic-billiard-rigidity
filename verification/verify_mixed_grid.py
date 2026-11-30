"""Upper bound on the unrestricted fitting constant at x=3.75813."""
from fractions import Fraction as F
from itertools import combinations
from math import isqrt
import numpy as np
from verify_f50 import P, U, sin_sum, floor, ceil

N=128
S=10**8
x=F(375813,100000)
def multiply_lower(a,b):
    return a*b//S
def multiply_upper(a,b):
    return (a*b+S-1)//S

def run(margin=False):
    # All np.int64 products stay below 4.0e16 before division by S.
    def sine(i):
        j=min(i,N-i)
        if j==N//2: return S,S
        return (max(0,floor(S*sin_sum(P*j/N,10))),
                ceil(S*sin_sum(U*j/N,11)))
    sl,sh=(np.array(a,dtype=np.int64) for a in zip(*(sine(i) for i in range(N))))
    h=np.array([isqrt(floor(S*S+x*x*int(y)**2)) for y in sl],dtype=np.int64)
    # Shapes start at zero.  Check every rotation in the denominator.
    shifts=np.arange(N)
    for i in range(1,N-2):
        j,k=np.array(np.triu_indices(N-i-1,1))+i+1
        nodes=np.stack([np.zeros_like(j),np.full_like(j,i),j,k],1)
        gaps=(np.roll(nodes,-1,1)-nodes)%N
        following=np.roll(gaps,-1,1)
        def cof(s,mul):
            return np.roll(mul(mul(s[gaps],s[following]),s[gaps+following]),-1,1)
        lo,hi=cof(sl,multiply_lower),cof(sh,multiply_upper)
        # Enclose partial signed sums. Any partial sum can serve as median trial.
        lower=np.cumsum(np.where([True,False,True,False],lo,-hi),axis=1)
        upper=np.cumsum(np.where([True,False,True,False],hi,-lo),axis=1)
        dist=np.maximum(upper[:,:,None]-lower[:,None,:],upper[:,None,:]-lower[:,:,None])
        cost=np.min(np.sum(dist*gaps[:,:,None],axis=1),axis=1)
        for shift in shifts:
            den=2*np.sum(multiply_lower(lo,h[(nodes+shift)%N]),axis=1)
            # pi < 355/113. Grid upper bound 0.0851.
            if margin:
                # Each absolute cofactor costs an additional 2*0.0042.
                rhs=875*den-84*np.sum(hi,axis=1)
                assert np.all(cost*355*10000 <= 113*N*rhs)
            else:
                assert np.all(cost*355*10000 <= 851*113*N*den)
    print('grid passed, margin mode:',margin,'N=',N)
if __name__=='__main__':
    run()
    from verify_f50 import odd
    odd(x,F(21714,100000),F(8501217,10**8))
    d=F(851,10000)
    step=U/N
    # Half-range of H <= pi/4. Opposite grid samples of the harmonic
    # give amplitude <= (pi/4+2*d*3.9)/cos(pi/N) < 1.46.
    assert 1+x*x<F(39,10)**2
    assert (U/4+2*d*F(39,10))/(1-step**2/2)<F(146,100)
    upper=d+step/4+(4*F(146,100)+2*d*x*x)*step**2/16
    assert upper<F(91547,10**6)
    print('continuous enclosure: 0.08501217 < C < 0.091547')
    # A fractional rotation costs d*x^2*step^2/8 by linear interpolation
    # of the common rotation denominator. Use 4R for the fit curvature.
    run(margin=True)
    rotated_d=F(875,10000)
    reserve=F(42,10000)
    rotation_cost=rotated_d*x*x*step**2/8
    assert rotation_cost<reserve
    assert (U/4+2*rotated_d*F(39,10))/(1-step**2/2)<F(3,2)
    # For four phases the minimum weighted mean of z*(1-z) <= 5/32.
    loss=rotation_cost+F(5,32)*(step+(6+2*rotated_d*x*x)*step**2/4)
    assert loss<reserve
    print('shifted-grid enclosure: 0.08501217 < C < 0.0875')
