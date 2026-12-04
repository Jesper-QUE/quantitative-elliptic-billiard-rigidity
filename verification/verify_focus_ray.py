"""Certify a connected ray using monotonicity of the scaled minimax constants."""
from math import cos, hypot, pi, sin, isqrt
from fractions import Fraction as F
from functools import lru_cache
import verify_f50 as cert
from verify_large_focus import certify_even

# Reuse the angular enclosures at every endpoint.  A floor before isqrt
# gives the same lower integer square root for rational squared weights.
base = cert.point
@lru_cache(None)
def at(j, ratio=50):
    lo, hi, zlo, zhi, _ = base(j)
    square = cert.S**2 + ratio**2*zlo
    return lo, hi, zlo, zhi, isqrt(square.numerator//square.denominator)

def witness(x):
    # Floating point chooses an angle and a rational threshold only.
    def score(i):
        t=i/10000
        s,c=sin(2*t),cos(2*t)
        return (c*t+s*(pi/4-t))/(2*(c*hypot(1/x,sin(t))+s*hypot(1/x,sin(t+pi/4))))
    i=max(range(1,2001),key=score)
    threshold=F(int(score(i)*10**8)-1,10**8)
    cert.odd(x,F(i,10000),threshold/x)
    return threshold, F(i,10000)

def run(start):
    rows=[]
    assert certify_even()>0
    cert.point=at
    a=F(start); count=boxes=0
    while True:
        limit,angle=witness(a)
        if limit>F(525,1000):
            print('tail',a,limit,'intervals',count,'boxes',boxes,flush=True)
            from pathlib import Path
            import csv
            with Path(__file__).with_name("focus_ray.csv").open("w",newline="") as stream:
                writer=csv.writer(stream)
                writer.writerow(("left","right","angle","scaled_separator","boxes"))
                writer.writerows(rows)
                writer.writerow((a,"infinity",angle,limit,"uniform"))
            break
        step=max(1,int(float(a)**2/9)) # units of 1/100
        while step:
            b=a+F(step,100)
            at.cache_clear()
            try:
                visited=cert.certify(b,limit/b)
                rows.append((a,b,angle,limit,visited))
                break
            except AssertionError:
                step//=2
        if not step:
            raise RuntimeError(('no certified step',a))
        count+=1;boxes+=visited
        if count%20==0 or count==1:
            print('reached',b,'after',count,flush=True)
        a=b

if __name__=='__main__':
    run(20)
