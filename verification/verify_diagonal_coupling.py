"""Bound the diagonal angle and minimum gap on the certified crossing band."""
from fractions import Fraction
from verify_endpoint_crossing import I, S, enc, pi, sincos

root2 = enc(2).sqrt()
offset = pi/8 + enc(1)/2 - root2/2
threshold = enc(".08501223")

def upper(p, cosine_lower):
    # Use monotonicity in cos(phi), with all p in the input cell.
    h = I(cosine_lower.lo, cosine_lower.lo)
    assert 0 < h.lo <= h.hi < S
    var = 1-p*p
    z = p*((1-h)/(2*var)).sqrt()
    factor = (1+z*z).sqrt()+z
    moment = var*(1-h/(factor*factor))/2
    return (offset+root2*moment)/(4*(1+enc("1.444445")*(1-p)))

def main():
    _, angular_cosine = sincos(pi*123/360)
    gap_sine, gap_cosine = sincos(enc(".1635"))
    worst = [0,0]
    for j in range(9300,80300):
        p = enc(Fraction(j,100000),Fraction(j+1,100000))
        tangent = gap_sine/(gap_cosine-p)
        gap_bound = (1-tangent*tangent)/(1+tangent*tangent)
        for i,h in enumerate((angular_cosine,gap_bound)):
            result = upper(p,h)
            assert result.hi < threshold.lo, (j,i)
            worst[i] = max(worst[i],result.hi)
    print("upper bounds (outward to 9 decimal places):",
          [(-(-v*10**9//S))/10**9 for v in worst])

if __name__=="__main__":
    main()
