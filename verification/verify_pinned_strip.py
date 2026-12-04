"""Complete the near-axis strip outside the analytic switch neighbourhood."""
from itertools import product

import numpy as np

from verify_grid_balance import Box, trig_tables
from verify_pinned_interior import positive, minimum


def survivors(cells, n, table):
    a,b,c = cells.T
    cells = cells[(a<=b)&(b<=c)&(a+c<=n)]
    if not len(cells):
        return cells
    a,b,c = cells.T
    step = Box(3.14159265358979,3.14159265358980)*Box(1/n,1/n)
    def angle(l,h):
        return Box(l,h)*step
    def bounds(i, gap=False):
        l,h = np.maximum(0,i-int(gap)), np.minimum(n,i+1)
        sn = Box(np.maximum(0,np.minimum(table.lo[2*l],table.lo[2*h])),
                 np.where((2*l<=n)&(n<=2*h),1,np.maximum(table.hi[2*l],table.hi[2*h])))
        distance = minimum(angle(l,h),angle(n-h,n-l))
        return sn,distance
    sa,da = bounds(a)
    sb,db = bounds(b)
    sc,dc = bounds(c)
    A,dbc = bounds(c-b,True)
    B,_ = bounds(c-a,True)
    C,dab = bounds(b-a,True)
    # Compare to a fixed rational strictly below 2K away from the switch.
    limit = Box(1.06485870,1.064858701)*(A+B+C)
    r = angle(c-b+a-n//2-1,c-b+a-n//2+2)
    ba = angle(b,b+1)
    local = (ba.lo>=0.65000000000001)&(ba.hi<=0.91999999999999)&(r.lo>=-0.05999999999999)&(r.hi<=0.05999999999999)
    def ratio(d):
        square = d*d
        lower = Box(1,1)-square*Box(1/6-1e-15,1/6+1e-15)
        return Box(np.ones_like(lower.lo),1/lower.lo)
    z = ratio(da)
    small = np.maximum.reduce([da.hi,db.hi,dc.hi])<=0.5
    direct = A*z+B*ratio(db)+C*ratio(dc)
    active = ~local & ~small & (direct.hi>=limit.lo)
    ix = np.flatnonzero(active & (sb.lo>0) & (sc.lo>0))
    if len(ix):
        def take(x):
            return Box(x.lo[ix],x.hi[ix])
        def divide(x,y):
            return take(x)*Box(1/y.hi[ix],1/y.lo[ix])
        p,q = divide(B,sb),divide(C,sc)
        base = take(A)*take(z)
        low = base+minimum(p,q)*take(dbc)+positive(p-q)*take(dab)+positive(q-p)*take(dc)
        high = base+p*(take(dab)-take(da))+q*take(dc)
        feasible = (take(A)-p*take(sa)).lo>=0
        active[ix] &= (low.hi>=limit.lo[ix]) & (~feasible | (high.hi>=limit.lo[ix]))
    return cells[active]


def main():
    n = 64
    cells = np.array([(0,b,c) for b in range(n) for c in range(b,n)])
    offsets = np.array(list(product(range(2),repeat=3)))
    while True:
        table = trig_tables(n)
        left = np.concatenate([survivors(chunk,n,table)
                               for chunk in np.array_split(cells,1+len(cells)//80000)])
        print(n,len(cells),len(left),flush=True)
        if not len(left):
            break
        assert n < 131072, left[:3]
        cells = (2*left[:,None,:]+offsets).reshape(-1,3)
        n *= 2


if __name__ == "__main__":
    main()
