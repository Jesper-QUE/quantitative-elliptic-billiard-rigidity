"""Interval cover of reflected pairs, allowing independent angular gaps."""
import numpy as np
from verify_postcrossing_order import Box, div, one, pi, point, root, trig, two, witness
from verify_rotated_families import square


def screen(boxes):
    yl,yh,tl,th,vl,vh,pl,ph = boxes.T
    y,t,v,p = Box(yl,yh),Box(tl,th),Box(vl,vh),Box(pl,ph)
    half,quarter = pi*point(.5),pi*point(.25)
    wins = (tl>vh) | ((t+v).lo>half.hi)
    sp,cp = trig(p)
    def height(s):
        return root(square(y)+square(s))
    def pair(s,c):
        plus,minus = sp*c+cp*s,sp*c-cp*s
        hp,hm = height(plus),height(minus)
        derivative = div(plus*(cp*c-sp*s),hp)-div(minus*(cp*c+sp*s),hm)
        return hp+hm,derivative
    st,ct = trig(t)
    B = two*st*ct
    Pt,_ = pair(st,ct)
    sv,cv = trig(v)
    A = two*sv*cv
    Pv,_ = pair(sv,cv)
    left,right = v-two*t,half-v
    g = Box(np.minimum(left.lo,right.lo),np.minimum(left.hi,right.hi))
    N = A*t+B*g
    den = A*Pt+B*Pv
    w = witness(2/(yl+yh))
    sw,cw = trig(two*w)
    nw = w*cw+(quarter-w)*sw
    dw = two*(cw*height(trig(w)[0])+sw*height(trig(w+quarter)[0]))
    wins |= (nw*den-N*dw).lo>0
    # Direct distance bound also covers simultaneous endpoint collisions.
    d = np.maximum(th,np.minimum(vh,(half-v).hi))
    wins |= (point(d)*dw-two*y*nw).hi<0

    peak = t+quarter
    for sign in (1,-1):
        possible = (v.lo<=peak.hi) if sign==1 else (v.hi>=peak.lo)
        ext = (Box(np.minimum(v.lo,peak.lo),peak.hi) if sign==1
               else Box(peak.lo,np.maximum(v.hi,peak.hi)))
        s,c = trig(ext)
        a,ap = two*s*c,two*(square(c)-square(s))
        P,Pp = pair(s,c)
        g = ext-two*t if sign==1 else half-ext
        # Sign of the quotient derivative after removing the positive B.
        derivative = ap*(t*P-g*Pt)+point(sign)*(a*Pt+B*P)-(a*t+B*g)*Pp
        ok = ~possible | ((point(sign)*derivative).lo>0)
        if sign==1:
            both = ok
        else:
            wins |= both & ok
    return boxes[~wins]


def main():
    boxes = np.array([[.00999999999999,.26666666666668,0.,.786,0.,1.571,0.,1.571]])
    visited = 0
    for depth in range(64):
        visited += len(boxes)
        boxes = np.concatenate([screen(block) for block in
                                np.array_split(boxes,1+len(boxes)//12000)])
        if not len(boxes):
            print("Certified independent reflected pairs on [3.75,100]:",visited,"boxes")
            return
        axes = 2*np.argmax(boxes[:,1::2]-boxes[:,::2],axis=1)
        rows = np.arange(len(boxes))
        mid = (boxes[rows,axes]+boxes[rows,axes+1])/2
        other = boxes.copy()
        boxes[rows,axes+1],other[rows,axes] = mid,mid
        boxes = np.vstack((boxes,other))
    raise AssertionError(boxes[:4])


if __name__=="__main__":
    main()

