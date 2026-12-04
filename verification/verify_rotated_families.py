"""Certify rotations of both balanced reflection-symmetric families."""
import numpy as np
from verify_postcrossing_order import Box, div, one, pi, point, root, trig, two, witness


def square(z):
    product = z*z
    return Box(np.maximum(0,product.lo),product.hi)


def screen(boxes,kind):
    yl,yh,tl,th,pl,ph = boxes.T
    y,t,p = Box(yl,yh),Box(tl,th),Box(pl,ph)
    v = t+pi*point(.25)
    s,c = trig(two*t)
    st,ct = trig(t)
    sv,cv = trig(v)
    y2 = square(y)
    def height(z):
        return root(y2+square(z))
    def pair(sn,cs,sp,cp):
        return height(sp*cs+cp*sn),height(sp*cs-cp*sn)
    def terms(sp,cp):
        h1,h2 = pair(st,ct,sp,cp)
        if kind=="even":
            return ((one,h1),(one,h2),(two*square(ct),height(sp)),(two*square(st),height(cp)))
        h3,h4 = pair(sv,cv,sp,cp)
        return ((c,h1),(c,h2),(s,h3),(s,h4))
    def total(parts,fn):
        result = point(0.)
        for weight,h in parts:
            result = result+weight*fn(h)
        return result
    rotated = total(terms(*trig(p)),lambda h:h)
    if kind=="even":
        centered = two*(height(st)+square(ct)*y+square(st)*height(one))
    else:
        centered = two*(c*height(st)+s*height(sv))
    wins = rotated.lo>centered.hi
    # Convexity all the way from the centered shape; D'(0)=0 by parity.
    sp,cp = trig(Box(np.zeros_like(ph),ph))
    def curvature(h):
        return div(y2*(one+y2),h*h*h)-h
    curv = total(terms(sp,cp),curvature)
    wins |= curv.lo>0
    # An independent admissible centered witness at every y of this box.
    w = witness(2/(yl+yh))
    sw,cw = trig(two*w)
    Nw = w*cw+(pi*point(.25)-w)*sw
    Dw = two*(cw*height(trig(w)[0])+sw*height(trig(w+pi*point(.25))[0]))
    N = (t*square(ct)+(pi*point(.5)-t)*square(st) if kind=="even"
         else t*c+(pi*point(.25)-t)*s)
    wins |= (Nw*rotated-N*Dw).lo>0
    return boxes[~wins]


def certify(kind):
    top = .786 if kind=="even" else .393
    boxes = np.array([[.00999999999999,.26666666666668,0.,top,0.,1.571]])
    visited = 0
    for _ in range(65):
        visited += len(boxes)
        boxes = np.concatenate([screen(chunk,kind) for chunk in
                                np.array_split(boxes,1+len(boxes)//16000)])
        if not len(boxes):
            print("Certified",kind,"family rotations on [3.75,100]:",visited,"boxes")
            return
        axes = 2*np.argmax(boxes[:,1::2]-boxes[:,::2],axis=1)
        rows = np.arange(len(boxes))
        mid = (boxes[rows,axes]+boxes[rows,axes+1])/2
        other = boxes.copy()
        boxes[rows,axes+1],other[rows,axes] = mid,mid
        boxes = np.vstack((boxes,other))
    raise AssertionError(boxes[:4])


if __name__=="__main__":
    for family in ("odd","even"):
        certify(family)


