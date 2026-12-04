"""Isolate the loss of saddle curvature of the maximizing odd shape."""
import numpy as np
from verify_postcrossing_order import Box, div, one, pi, point, root, trig, two
from verify_rotated_families import square


U = pi*point(.25)


def quantities(y,t):
    s,c = trig(two*t)
    def weight(z):
        sn,cs = trig(z)
        h = root(square(y)+square(sn))
        hp = div(sn*cs,h)
        return h,hp,div(square(y)*(one+square(y)),h*h*h)-h
    h,hp,hpp = weight(t)
    H,Hp,Hpp = weight(t+U)
    N,D = t*c+(U-t)*s,c*h+s*H
    Nt = c-s-two*t*s+two*(U-t)*c
    Dt = -two*s*h+c*hp+two*c*H+s*Hp
    G = Nt*D-N*Dt
    Gt = -point(4.)*(s+c+N)*D-N*(-point(4.)*D+point(4.)*(c*Hp-s*hp)+c*hpp+s*Hpp)
    hy,Hy = div(y,h),div(y,H)
    Dy = c*hy+s*Hy
    Dty = -two*s*hy+two*c*Hy-c*div(hp*hy,h)-s*div(Hp*Hy,H)
    Gy = Nt*Dy-N*Dty
    return G,Gt,Gy,(s,c,h,hp,hpp,H,Hp,Hpp,N,Nt,D,Dt,Dy)


def isolate():
    # Tile the whole angular domain. Endpoints of neighbouring boxes coincide.
    ys = np.linspace(.24999999999999,.26666666666668,65)
    for l,r,kind in [(0.,.20,1),(.20,.23,0),(.23,.393,-1)]:
        ts = np.linspace(l,r,129)
        Y,T = np.meshgrid(np.arange(64),np.arange(128))
        g,gt,_,_ = quantities(Box(ys[Y],ys[Y+1]),Box(ts[T],ts[T+1]))
        test = gt.hi<0 if kind==0 else (point(kind)*g).lo>0
        assert np.all(test),kind


def odd_angle(y):
    t = Box(np.full_like(y.lo,.20),np.full_like(y.hi,.23))
    for _ in range(6):
        mid = point((t.lo+t.hi)/2)
        g = quantities(y,mid)[0]
        gt = quantities(y,t)[1]
        step = mid+div(g,-gt)
        t = Box(np.maximum(t.lo,step.lo),np.minimum(t.hi,step.hi))
        assert np.all(t.lo<=t.hi)
    return t


def along(y):
    t = odd_angle(y)
    _,gt,gy,terms = quantities(y,t)
    dt = div(gy,-gt)
    s,c,h,hp,hpp,H,Hp,Hpp,N,Nt,D,Dt,Dy = terms
    ds,dc = two*c*dt,-two*s*dt
    f = div(N,D)
    # At stationarity the entire t derivative of f vanishes.
    df = -div(f*Dy,D)
    def derivatives(h,hp,hpp):
        hy = div(y,h)
        dh = hy+hp*dt
        dp = -div(hp*hy,h)+hpp*dt
        dd = div(two*y*(one+two*square(y)),h*h*h)-(point(3.)*div(hpp+h,h)+one)*dh
        return dh,dp,dd
    dh,dp,dd = derivatives(h,hp,hpp)
    dH,dP,dD = derivatives(H,Hp,Hpp)
    c2,s2,sc = square(c),square(s),s*c
    dc2,ds2,dsc = two*c*dc,two*s*ds,c*ds+s*dc
    J = c2*h+s2*H
    dJ = dc2*h+c2*dh+ds2*H+s2*dH
    E = point(4.)*(t*c2+(U-t)*s2+sc-f*J)
    dE = point(4.)*(dt*(c2-s2)+t*dc2+(U-t)*ds2+dsc-df*J-f*dJ)
    v,dv = point(4.)*f*sc,point(4.)*(df*sc+f*dsc)
    P,Q,dP1,dQ = v*hp,v*Hp,dv*hp+v*dp,dv*Hp+v*dP
    k,dk = f*(c+s),df*(c+s)+f*(dc+ds)
    a,b,d = E+P+k*c*hpp,-E+(Q-P)*point(.5),E-Q+k*s*Hpp
    da = dE+dP1+(dk*c+k*dc)*hpp+k*c*dd
    db = -dE+(dQ-dP1)*point(.5)
    de = dE-dQ+(dk*s+k*ds)*Hpp+k*s*dD
    normal = -two*s*(t*H-(U-t)*h)-N*Hp
    assert np.all(a.lo>0) and np.all((D+normal).lo>0) and np.all((D-normal).lo>0)
    return a*d-square(b),da*d+a*de-two*b*db


def even_branch(y,t):
    s,c = trig(t)
    B,Bt = square(s),two*s*c
    v = two*(U-t)
    h,H = root(square(y)+B),root(square(y)+one)
    N = t+v*B
    Nt = one-two*B+v*Bt
    Ntt = -point(4.)*Bt+two*v*(one-two*B)
    D = h+y+(H-y)*B
    Dt = div(s*c,h)+(H-y)*Bt
    Dtt = div(square(y)*(one+square(y)),h*h*h)-h+two*(H-y)*(one-two*B)
    Dy = div(y,h)+one+(div(y,H)-one)*B
    return Nt*D-N*Dt,Ntt*D-N*Dtt,-div(N*Dy,square(D))


def compare_heights():
    # Derivatives of twice the scaled heights along stationary branches.
    edges = np.linspace(.26608,.26666666666668,4097)
    y = Box(edges[:-1],edges[1:])
    lo,hi = .53,.54
    assert np.all(even_branch(y,point(lo))[0].lo>0)
    assert np.all(even_branch(y,point(hi))[0].hi<0)
    q = Box(np.full_like(y.lo,lo),np.full_like(y.hi,hi))
    for _ in range(6):
        gq = even_branch(y,q)[1]
        m = point((q.lo+q.hi)/2)
        update = m+div(even_branch(y,m)[0],-gq)
        q = Box(np.maximum(q.lo,update.lo),np.minimum(q.hi,update.hi))
        assert np.all(q.lo<=q.hi)
    terms = quantities(y,odd_angle(y))[3]
    N,D,Dy = terms[8],terms[10],terms[12]
    derivative = -div(N*Dy,square(D))-even_branch(y,q)[2]
    assert np.all(derivative.hi<0),np.max(derivative.hi)


def main():
    isolate()
    edges = np.linspace(.24999999999999,.26666666666668,257)
    lo,hi = edges[:-1],edges[1:]
    visited = 0
    for _ in range(20):
        visited += len(lo)
        keep = np.concatenate([along(Box(lo[idx],hi[idx]))[1].hi>=0
                               for idx in np.array_split(np.arange(len(lo)),1+len(lo)//5000)])
        lo,hi = lo[keep],hi[keep]
        if not len(lo):
            break
        mid = (lo+hi)/2
        lo,hi = np.r_[lo,mid],np.r_[mid,hi]
    assert not len(lo)
    for x,sign in [(3.75660670,-1),(3.75660675,1)]:
        det,_ = along(div(one,point(x)))
        assert (point(sign)*det).lo>0,(x,det.lo,det.hi)
    compare_heights()
    print("Unique crossing in (3.75660670,3.75660675); derivative boxes:",visited)


if __name__=="__main__":
    main()
