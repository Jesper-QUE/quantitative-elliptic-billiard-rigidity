"""Test inward derivatives on closed four-direction cells saved by the phase verifier."""
from itertools import combinations
import numpy as np
from verify_endpoint_crossing import pi, sincos, S


class Box:
    def __init__(self, lo, hi):
        self.lo=np.nextafter(lo,-np.inf)
        self.hi=np.nextafter(hi,np.inf)

    def __add__(self, other):
        return Box(self.lo+other.lo,self.hi+other.hi)

    def __neg__(self):
        return Box(-self.hi,-self.lo)

    def __sub__(self, other):
        return self+(-other)

    def __mul__(self, other):
        v=[self.lo*other.lo,self.lo*other.hi,self.hi*other.lo,self.hi*other.hi]
        return Box(np.minimum.reduce(v),np.maximum.reduce(v))

    def pick(self, i):
        return Box(self.lo[:,i],self.hi[:,i])


def trig_tables(N):
    scale=10**12
    first=[sincos(pi*j/(2*N))[0] for j in range(N+1)]
    lo=np.array([x.lo*scale//S for x in first])/scale
    hi=np.array([-(-x.hi*scale//S) for x in first])/scale
    j=np.arange(4*N)
    i=np.minimum(j%(2*N),2*N-j%(2*N))
    return Box(np.where(j<=2*N,lo[i],-hi[i]),np.where(j<=2*N,hi[i],-lo[i]))


def normal_test(cells,N,table,tangent=False):
    # Center coordinates in half-mesh units; the common rotation cancels in gaps.
    width=np.array([0,1,1,1])
    nodes=2*cells[:,:4]+width
    halfmesh=Box(3.14159265358979/(2*N),3.14159265358980/(2*N))
    def trig(center,radius,cosine=False):
        idx=(center+(N if cosine else 0))%(4*N)
        pad=Box(radius,radius)*halfmesh
        return Box(table.lo[idx]-pad.hi,table.hi[idx]+pad.hi)
    gaps=np.roll(nodes,-1,axis=1)-nodes
    gaps[:,-1]+=2*N
    radii=width+np.roll(width,-1)
    assert np.all(gaps-radii>0) and np.all(gaps+radii<N)
    g=Box(gaps-radii,gaps+radii)*halfmesh
    # Heights and their angular derivatives at all four nodes.
    abs_center=nodes+2*cells[:,4:5]+1
    sn=trig(abs_center,width+1)
    cs=trig(abs_center,width+1,True)
    x=Box(3.7581258369,3.7581258411)
    y=x*sn
    square=Box(1.,1.)+y*y
    h=Box(np.sqrt(square.lo),np.sqrt(square.hi))
    hp=x*x*sn*cs*Box(1/h.hi,1/h.lo)
    zero=Box(0.,0.)
    sine={}
    for i,j in combinations(range(4),2):
        sine[i,j]=trig(nodes[:,j]-nodes[:,i],width[i]+width[j])
    w=[]; deriv=[]
    for omit in range(4):
        i,j,k=[p for p in range(4) if p!=omit]
        w.append(sine[i,j]*sine[j,k]*sine[i,k])
        d=[zero]*4
        for p,q,r,factor,sign in ((i,j,k,sine[j,k],-1),(j,i,k,sine[i,k],1),
                                   (k,i,j,sine[i,j],-1)):
            val=factor*trig(nodes[:,q]+nodes[:,r]-2*nodes[:,p],
                            width[q]+width[r]+2*width[p])
            d[p]=val if sign==1 else -val
        deriv.append(d)
    D=sum((w[i]*h.pick(i) for i in range(4)),zero)
    A=[w[0],w[0]-w[1],w[3],zero]
    G=[g.pick(i) if i%2==0 else -g.pick(i) for i in range(4)]
    alternated=sum((G[i]*A[i] for i in range(4)),zero)
    if tangent:
        # On balance the median term vanishes identically. The four
        # signed partial numerators must coincide at a constrained extremum.
        signed=[]
        for p in range(4):
            dw=[d[p] for d in deriv]
            dA=[dw[0],dw[0]-dw[1],dw[3],zero]
            dD=sum((dw[i]*h.pick(i) for i in range(4)),w[p]*hp.pick(p))
            gap_term=A[(p-1)%4]+A[p]
            dnum=sum((G[i]*dA[i] for i in range(4)),gap_term if p%2 else -gap_term)
            derivative=dnum*D-alternated*dD
            signed.append(derivative if p%2 else -derivative)
        return np.maximum.reduce([v.lo for v in signed])<=np.minimum.reduce([v.hi for v in signed])
    twice_eps=Box(2*(gaps[:,0]+gaps[:,2]-N-radii[0]-radii[2]),
                  2*(gaps[:,0]+gaps[:,2]-N+radii[0]+radii[2]))*halfmesh
    side_tests=[]
    for side,pair in ((1,(0,2)),(-1,(1,3))):
        may_exist=twice_eps.hi>0 if side==1 else twice_eps.lo<0
        success=~may_exist
        for p in (3,1,0,2):
            if np.all(success):
                break
            # Derivatives with respect to increasing t_p. d epsilon/d t_p = sigma.
            sigma=1 if p%2 else -1
            dw=[d[p] for d in deriv]
            dA=[dw[0],dw[0]-dw[1],dw[3],zero]
            dD=sum((dw[i]*h.pick(i) for i in range(4)),w[p]*hp.pick(p))
            prev=(p-1)%4
            gap_term=A[prev]+A[p]
            dbase=sum((G[i]*dA[i] for i in range(4)),gap_term if sigma==1 else -gap_term)
            passed=np.ones(len(cells),dtype=bool)
            for m in pair:
                M=A[m]
                num=alternated-twice_eps*M
                deriv_num=dbase-(M+M if sigma==1 else -(M+M))-twice_eps*dA[m]
                test=deriv_num*D-num*dD
                passed &= test.hi<0 if side*sigma==1 else test.lo>0
            success |= passed
        side_tests.append(success)
    lo=gaps[:,0]+gaps[:,2]-N-radii[0]-radii[2]
    hi=gaps[:,0]+gaps[:,2]-N+radii[0]+radii[2]
    balanced=(lo<=0)&(hi>=0)
    return (side_tests[0]|(hi<=0))&(side_tests[1]|(lo>=0)),balanced


def check_balance(cells,N,finish=False):
    table=trig_tables(N)
    totals=np.zeros((2,2),dtype=np.int64)
    for chunk in np.array_split(cells,1+len(cells)//8192):
        ok,cross=normal_test(chunk,N,table)
        np.add.at(totals,(ok.astype(int),cross.astype(int)),1)
    assert totals.sum()==len(cells)
    print("rows uncertified/certified, columns disjoint/intersect balance:",totals.tolist())
    projected=project_balanced(cells,N,table)
    if finish:
        assert N==2048 and totals[0].sum()==0 and len(projected)==214251
        for level,count in [(4096,35991),(8192,30614),(16384,0)]:
            projected=refine_projected(projected,level)
            assert len(projected)==count
    return totals


def project_balanced(cells,N,table):
    j,k,l,r=cells[:,1:].T
    q=j+l-k-N//2
    crossing=cells[(q>=-2)&(q<=1)]
    kept=[]
    for chunk in np.array_split(crossing,1+len(crossing)//8192):
        kept.append(chunk[normal_test(chunk,N,table,tangent=True)])
    kept=np.concatenate(kept)
    j,k,l,r=kept[:,1:].T
    projected=np.unique(np.column_stack((j,k,r)),axis=0)
    print("balanced cells / tangent survivors / distinct projected cells",
          len(crossing),len(kept),len(projected),flush=True)
    return projected


def extended_balanced_tube(cells,N):
    """Use odd reflection and the concave continuation past the even maximum."""
    from verify_rotation_boxes import branch_samples
    z=np.asarray(branch_samples(35))
    grid=np.arange(35)/64
    m=3.141592653589793/N
    assert np.max(abs(64*np.diff(z,axis=0)))<1
    passed=np.zeros(len(cells),dtype=bool)
    for sign in (1,-1):
        for start in range(4):
            nodes=sign*(cells[:,:4]+cells[:,4:5]+[.5,1,1,1])*m
            t=nodes[:,start]
            j=(start+sign)%4
            h=(start+2*sign)%4
            u=((nodes[:,h]-nodes[:,j])%np.pi)/2
            a=t+u+np.pi/4
            b=t+(nodes[:,j]-t)%np.pi+u
            lift=np.floor(a/np.pi+.5)*np.pi
            a-=lift
            b-=lift
            # Each lifted interpolant is 1-Lipschitz, up to the possible
            # jump of size 2|P_b(0)| at the odd reflection seam.
            du=abs(u-np.interp(abs(a),grid,z[:,0]))+2*m
            db=abs(b-np.sign(a)*np.interp(abs(a),grid,z[:,1]))+2.5*m+2*abs(z[0,1])
            passed |= (abs(a)+1.5*m+1e-9<=133/256)&(np.maximum(du,db)+1e-9<3/256)
    return passed


def refine_projected(parents,N):
    from itertools import product
    from verify_rotation_boxes import joint_branch_radius
    table=trig_tables(N)
    offsets=np.array(list(product((0,1),repeat=3)))
    kept=[]
    for block in np.array_split(parents,1+len(parents)//512):
        children=(2*block[:,None,:]+offsets).reshape(-1,3)
        j,k,r=children.T
        # t3 is fixed by t1,t2. These two CLOSED lifts cover also the
        # endpoints of the attainable t3 range on each closed square.
        for shift in (-1,0):
            cells=np.column_stack((0*j,j,k,N//2+k-j+shift,r))
            kept.append(cells[normal_test(cells,N,table,tangent=True)])
    kept=np.concatenate(kept)
    project=lambda rows: np.unique(rows[:,[1,2,4]],axis=0)
    print("N / all 3D children / tangent survivors",N,8*len(parents),len(project(kept)),flush=True)
    if not len(kept):
        return np.empty((0,3),dtype=np.int64)
    unresolved=joint_branch_radius(N,kept,collect_pending=True)
    if N>=16384 and len(unresolved):
        unresolved=unresolved[~extended_balanced_tube(unresolved,N)]
    pending=project(unresolved)
    print("remaining 3D boxes",len(pending),flush=True)
    return pending


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cells")
    parser.add_argument("N",type=int)
    parser.add_argument("--refine-to",type=int,help="finest dyadic mesh on the balanced slice")
    args=parser.parse_args()
    cells=np.load(args.cells,allow_pickle=False)
    if args.refine_to:
        N=args.N
        assert args.refine_to>=N and args.refine_to%N==0
        factor=args.refine_to//N
        assert factor & (factor-1)==0
        p=project_balanced(cells,N,trig_tables(N))
        while N<args.refine_to and len(p):
            N*=2
            p=refine_projected(p,N)
    else:
        check_balance(cells,args.N)
