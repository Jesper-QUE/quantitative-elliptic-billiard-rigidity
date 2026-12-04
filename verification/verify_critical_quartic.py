"""Quartic sign at the certified odd-branch stability switch. Python + mpmath."""
from mpmath import iv

iv.dps = 60
I = iv.mpf
U = iv.pi/4


def data(x, t):
    y = 1/x
    s, c = iv.sin(2*t), iv.cos(2*t)
    def height(z):
        h = iv.sqrt(y*y + iv.sin(z)**2)
        return h, iv.sin(z)*iv.cos(z)/h, y*y*(1+y*y)/h**3-h
    h, p, j = height(t)
    H, P, J = height(U+t)
    N, D = t*c+(U-t)*s, c*h+s*H
    f = N/D
    G = (c-s-2*t*s+2*(U-t)*c)*D-N*(-2*s*h+c*p+2*c*H+s*P)
    E = 4*(t*c*c+(U-t)*s*s+s*c-f*(c*c*h+s*s*H))
    l, r = 4*f*s*c*p, 4*f*s*c*P
    a, b, d = E+l+f*c*(c+s)*j, -E+(r-l)/2, E-r+f*s*(c+s)*J
    return G, f, a, b, a*d-b*b


# Formal coefficients through degree four, with outward interval arithmetic.
def mul(a,b):
    return [sum(a[j]*b[i-j] for j in range(i+1)) for i in range(5)]


def scale(a,k):
    return [k*z for z in a]


def add(a,b):
    return [u+v for u,v in zip(a,b)]


def sub(a,b):
    return add(a,scale(b,-1))


def trig(a):
    s,c = [iv.sin(a[0])],[iv.cos(a[0])]
    for i in range(1,5):
        s.append(sum(j*a[j]*c[i-j] for j in range(1,i+1))/i)
        c.append(-sum(j*a[j]*s[i-j] for j in range(1,i+1))/i)
    return s,c


def const(x):
    return [I(x),I(0),I(0),I(0),I(0)]


def height(a,x):
    s,_ = trig(a)
    q = add(mul(s,s),const(1/x**2))
    h = [iv.sqrt(q[0])]
    for i in range(1,5):
        h.append((q[i]-sum(h[j]*h[i-j] for j in range(1,i)))/(2*h[0]))
    return h


def coefficient(x,t,bend):
    _,f,a,b,_ = data(x,t)
    assert a>0
    T,m,n = const(t),const(0),const(0)
    T[2],m[1],n[1] = I(bend),-b/a,I(1)
    V,d = add(T,const(U)),sub(n,m)
    s,c = trig(scale(T,2))
    def weights(e):
        _,cosine = trig(scale(sub(e,T),2))
        sine,_ = trig(scale(sub(T,e),2))
        return scale(mul(c,add(cosine,s)),I('0.5')),scale(mul(s,add(c,sine)),I('0.5'))
    w0,w2 = weights(d)
    w1,w3 = weights(scale(d,-1))
    D = const(0)
    for w,angle in zip((w0,w1,w2,w3),(sub(m,T),add(m,T),add(n,V),sub(n,V))):
        D = add(D,mul(w,height(angle,x)))
    N = add(add(mul(T,add(w0,w1)),mul(sub(const(U),T),add(w2,w3))),mul(d,sub(w2,w3)))
    return sub(scale(D,f),N)[4]


def main():
    # Uniqueness and monotonicity on [3.75,4] are inputs from the stability proof.
    left,right = '3.756606721304','3.756606721305'
    for end,sign in [(left,-1),(right,1)]:
        x = I(end)
        # Refine the stationary angle at a fixed rational endpoint.
        lo,hi = I('.217'),I('.218')
        assert data(x,lo)[0]>0 and data(x,hi)[0]<0
        for _ in range(125):
            m = (lo+hi)/2
            G = data(x,m)[0]
            if G>0: lo=m
            elif G<0: hi=m
            else: break
        assert sign*data(x,I([lo.a,hi.b]))[4]>0
    x = I([left,right])
    # Uniform signs on the x slab; widen the bracket to absorb dependency.
    t = I(['.21717897803','.21717897804'])
    assert data(x,t.a)[0]>0 and data(x,t.b)[0]<0
    straight,bent = coefficient(x,t,0),coefficient(x,t,'.18557')
    print('straight:',straight,'bent:',bent)
    assert straight>I('.149') and straight<I('.150')
    assert bent>I('-0.00000094') and bent<I('-0.00000092')


if __name__ == '__main__':
    main()
