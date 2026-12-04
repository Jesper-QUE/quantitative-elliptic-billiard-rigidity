"""Strict transverse curvature at competitive stationary odd configurations."""
import numpy as np
from verify_postcrossing_order import Box, div, one, pi, point, root, trig, two
from verify_rotated_families import square


def check(boxes, saddle):
    yl,yh,tl,th = boxes.T
    y,t = Box(yl,yh),Box(tl,th)
    U = pi*point(.25)
    s,c = trig(two*t)
    def weight(z):
        sn,cs = trig(z)
        h = root(square(y)+square(sn))
        return h,div(sn*cs,h),div(square(y)*(one+square(y)),h*h*h)-h
    h,hp,hpp = weight(t)
    H,Hp,Hpp = weight(t+U)
    N,D = t*c+(U-t)*s,c*h+s*H
    nprime = c-s-two*t*s+two*(U-t)*c
    dprime = -two*s*h+c*hp+two*c*H+s*Hp
    slope = nprime*D-N*dprime
    # If strictly decreasing, the right endpoint cannot maximize either.
    excluded = (slope.hi<0) | ((slope.lo>0)&(th<(pi*point(.125)).lo))
    if np.any(D.lo<=0):
        return boxes[~excluded]
    f = div(N,D)
    four = point(4.)
    E = four*(t*square(c)+(U-t)*square(s)+s*c-f*(square(c)*h+square(s)*H))
    P,Q = four*f*s*c*hp,four*f*s*c*Hp
    aa = E+P+f*c*(s+c)*hpp
    ab = -E+(Q-P)*point(.5)
    bb = E-Q+f*s*(s+c)*Hpp
    common = -two*s*(t*H-(U-t)*h)-N*Hp
    inward = ((common+D).lo>0)&((common-D).hi<0)
    determinant = aa*bb-square(ab)
    passed = determinant.hi<0 if saddle else inward & (aa.lo>0) & (determinant.lo>0)
    return boxes[~(excluded | passed)]


def main():
    # Decimal rational witness and constants used for the collision bound.
    from verify_endpoint_crossing import enc, pi as exact_pi, sincos
    t,x = enc(".217"),enc("3.75")
    s,c = sincos(2*t)
    h = lambda z: (1+(x*sincos(z)[0])*(x*sincos(z)[0])).sqrt()
    val = x*(t*c+(exact_pi/4-t)*s)/(2*(c*h(t)+s*h(t+exact_pi/4)))
    assert val.lo > enc(".319").hi
    assert (enc(".28")*(enc(".5")+exact_pi*exact_pi/16)).hi < val.lo
    cover(.2666666666666666,.2666666666666668,True)
    cover(.00999999999999,.25000000000001,False)


def cover(ylo,yhi,saddle):
    boxes = np.array([[ylo,yhi,0.,.393]])
    visited = 0
    for _ in range(64):
        visited += len(boxes)
        boxes = np.concatenate([check(chunk,saddle) for chunk in
                                np.array_split(boxes,1+len(boxes)//10000)])
        if not len(boxes):
            print("Verified", "negative determinant" if saddle else "normal signs and positive Hessian",
                  "on reciprocal interval",ylo,yhi,"in",visited,"boxes",flush=True)
            return
        j = 2*np.argmax(boxes[:,1::2]-boxes[:,::2],axis=1)
        i = np.arange(len(boxes))
        m = (boxes[i,j]+boxes[i,j+1])/2
        other = boxes.copy()
        boxes[i,j+1],other[i,j] = m,m
        boxes = np.vstack((boxes,other))
    raise AssertionError(boxes[:4])


if __name__=="__main__":
    main()

