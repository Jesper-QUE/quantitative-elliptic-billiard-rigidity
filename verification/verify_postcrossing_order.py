"""Cover the rational parameter interval from the crossing band to 20."""
import numpy as np
from verify_grid_balance import Box


def point(x):
    return Box(x,x)


one, two = point(1.), point(2.)
pi = Box(3.141592653589793,3.141592653589794)


def div(x,y):
    assert np.all(y.lo>0)
    return x*Box(1/y.hi,1/y.lo)


def root(x):
    assert np.all(x.lo>0)
    return Box(np.sqrt(x.lo),np.sqrt(x.hi))


def trig(t):
    # Point Taylor sums with a Lagrange remainder, then Lipschitz extension.
    m = (t.lo+t.hi)/2
    assert np.max(np.abs(m))<1.6
    rad = (t-point(m)).hi
    rad = np.maximum(rad, (point(m)-t).hi)
    z = -point(m)*point(m)
    s, c = point(m), one
    st, ct = s,c
    for j in range(1,12):
        st = st*z*point(1/((2*j)*(2*j+1)))
        ct = ct*z*point(1/((2*j)*(2*j-1)))
        s,c = s+st,c+ct
    # 1.6^23/23! < 2.1e-18
    err = (point(rad)+point(3e-18)).hi
    return s+Box(-err,err),c+Box(-err,err)


def weight(s,x):
    h = root(one+(x*s)*(x*s))
    return h,div(x*s*s,h)


def odd(t,x):
    s,c = trig(two*t)
    a,_ = trig(t)
    b,_ = trig(t+pi*point(.25))
    h,hx = weight(a,x)
    H,Hx = weight(b,x)
    den = c*h+s*H
    val = div(t*c+(pi*point(.25)-t)*s,two*den)
    return val,-div(val*(c*hx+s*Hx),den)


def even(t,x):
    s,c = trig(t)
    h,hx = weight(s,x)
    H,Hx = weight(one,x)
    v = pi*point(.5)-two*t
    ss = s*s
    den = h+one+(H-one)*ss
    val = div(t+v*ss,two*den)
    dt = div(one-two*ss+two*v*s*c-two*val*s*c*(div(x*x,h)+two*(H-one)),two*den)
    return val,dt,-div(val*(hx+Hx*ss),den)


def witness(x):
    # Proposal only. Each resulting binary64 angle is used as a constant.
    l,r = np.zeros_like(x),np.full_like(x,np.pi/8)
    def score(t):
        s,c = np.sin(2*t),np.cos(2*t)
        return (t*c+(np.pi/4-t)*s)/(c*np.hypot(1,x*np.sin(t))+s*np.hypot(1,x*np.sin(t+np.pi/4)))
    for _ in range(45):
        a,b = (2*l+r)/3,(l+2*r)/3
        left = score(a)>score(b)
        l,r = np.where(left,l,a),np.where(left,b,r)
    angle = point((l+r)/2)
    assert np.all(angle.lo>0) and np.all(angle.hi<(pi*point(.125)).lo)
    return angle


def main():
    # Even numerator is invariant under t -> pi/2-t and its denominator
    # increases in t. 0.786 covers [0,pi/4].
    boxes = np.array([[np.nextafter(3.758125841,-np.inf),20.,0.,.786]])
    visited = 0
    for depth in range(60):
        l,r,a,b = boxes.T
        visited += len(l)
        m,n = (l+r)/2,(a+b)/2
        if depth>=7:
            x,t = Box(l,r),Box(a,b)
            w = witness(m)
            base = odd(w,point(m))[0]-even(point(n),point(m))[0]
            _,dt,dx = even(t,x)
            change = (odd(w,x)[1]-dx)*(x-point(m))-dt*(t-point(n))
            keep = (base+change).lo<=0
            l,r,a,b,m,n = (z[keep] for z in (l,r,a,b,m,n))
            if not len(l):
                print("Certified odd > even on [3.758125841,20]:",visited,"boxes")
                return
        split_x = (r-l) > 7*(b-a)
        boxes = np.vstack((np.column_stack((l,np.where(split_x,m,r),a,np.where(split_x,b,n))),
                           np.column_stack((np.where(split_x,m,l),r,np.where(split_x,a,n),b))))
    raise AssertionError(boxes[:4])


if __name__=="__main__":
    main()
