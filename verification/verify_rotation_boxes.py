"""Cover labeled shapes by boxes in three relative angles and enclose every rotation."""
from math import isqrt
import numpy as np
from verify_endpoint_crossing import band, enc, pi, sincos, S as BIG

S=10**6
# Nodes and rotations use units pi/N. sin(pi*t) is concave on [0,1].
def product(a,b,up):
    return (a*b+(S-1 if up else 0))//S
def rotation_slopes(N):
    # Tabulate h'/x^2 on whole rotation cells, including node uncertainty.
    low=np.empty((N,2),dtype=np.int64)
    high=np.empty_like(low)
    for j in range(N):
        start=j if 2*j<N else j-N
        for extra in (0,1):
            angle=(enc(start,start+1+extra)*pi)/N
            sn,cs=sincos(angle)
            y=band*sn
            slope=sn*cs/(1+y*y).sqrt()
            low[j,extra]=slope.lo*S//BIG
            high[j,extra]=-(-slope.hi*S//BIG)
    return low,high

def coupled_margin_test(gap_upper, heights, low, high, N, fine=False):
    # Upper bound each signed median cost minus twice the target times height.
    # Use 0.085012 on the fine grid, below the 0.08501223 witness.
    unit,numer=(355000000,85012) if fine else (355000,85)
    if fine and N==2048:
        unit//=4
        numer//=4
    if fine:
        # Each shifted coefficient is bounded by twice the absolute bound
        # on an unshifted one. The final dot product has four weights <= S.
        assert N in (1024,2048)
        assert np.all(gap_upper<=N) and np.all(heights<=4*S) and np.all(high<=S)
        assert 8*S*(2*unit*N+2*numer*113*N*4)<2**63
    penalty=(2*numer*113*N*heights)//S
    allowed=np.ones(len(heights),dtype=bool)
    signs=np.array([1,-1,1,-1])
    for anchor in range(4):
        ix=np.flatnonzero(allowed)
        if not len(ix):
            break
        b,c,d=[(anchor+j)%4 for j in (1,2,3)]
        base=-penalty[ix].copy()
        base[:,b]+=unit*gap_upper[ix,b]
        base[:,anchor]+=unit*gap_upper[ix,d]
        delta=unit*gap_upper[ix,c]
        for left,right in [(b,c),(anchor,d)]:
            possible=np.zeros(len(ix),dtype=bool)
            for sign in (-1,1):
                coeff=base.copy()
                coeff[:,left]+=sign*delta
                coeff[:,right]-=sign*delta
                upper=(np.where(coeff>=0,high[ix],low[ix])*coeff).sum(axis=1)
                if fine:
                    # The alternating sum of the four exact cofactors is zero.
                    # Subtracting a multiple of it leaves the margin unchanged.
                    # The box maximum is convex piecewise linear in that
                    # multiple, with breakpoints at the four signed coefficients.
                    for pivot in range(4):
                        adjusted=coeff-(coeff[:,pivot]*signs[pivot])[:,None]*signs
                        cost=(np.where(adjusted>=0,high[ix],low[ix])*adjusted).sum(axis=1)
                        upper=np.minimum(upper,cost)
                possible |= upper>=0
            allowed[ix] &= possible
    return allowed

def run(N=256,parents=None,orientation=False,stationary=False,coupled=False,phase=False,refine_phase=False):
    if refine_phase:
        assert phase and N==512
    if phase:
        assert coupled
        phase_cells=[]
    if coupled:
        assert stationary
    if stationary:
        assert orientation
        slope_lo,slope_hi=rotation_slopes(N)
    sl=[]; sh=[]
    for j in range(N+1):
        y=sincos(pi*min(j,N-j)/N)[0]
        sl.append(max(0,y.lo*S//BIG))
        sh.append(min(S,-(-y.hi*S//BIG)))
    sl=np.array(sl,dtype=np.int64); sh=np.array(sh,dtype=np.int64)
    height=np.array([isqrt(S*S+(3758125*int(y)//10**6)**2) for y in sl])
    def sine(l,r):
        return np.minimum(sl[l],sl[r]),np.where((2*l<=N)&(2*r>=N),S,np.maximum(sh[l],sh[r]))
    survivors=[]

    before=after=filtered_shapes=0
    total=0
    example=None
    for i in range(N):
        spread=np.array([0,1,1,1])
        if parents is None:
            j,k=np.triu_indices(N-i)
            j=j+i; k=k+i
            nodes=np.array([0*j,0*j+i,j,k]).T[(j>i)&(k>j)]
        else:
            base=parents[i//2]*2
            nodes=np.concatenate([base+[0,i%2,j,k] for j in range(2) for k in range(2)])
        survivors.append(np.empty((0,4),dtype=np.int64))
        if not len(nodes): continue
        def arc(a,b):
            g=nodes[:,b]-nodes[:,a]+(N if b<a else 0)
            return g-spread[a],g+spread[b]
        gaps=[arc(a,(a+1)%4) for a in range(4)]
        ok=np.logical_and.reduce([r*355000>163*113*N for _,r in gaps])
        l,r=gaps[0]; L,R=gaps[2]
        ok &= ((r+R)*360>123*N)&((l+L)*360<237*N)
        if not np.any(ok): continue
        w=[]; W=[]
        for a in range(4):
            b,c,d=[(a+h)%4 for h in (1,2,3)]
            factors=[sine(*arc(f,t)) for f,t in [(b,c),(c,d),(b,d)]]
            w.append(product(product(factors[0][0],factors[1][0],False),factors[2][0],False))
            W.append(product(product(factors[0][1],factors[1][1],True),factors[2][1],True))
        # Differences between cumulative sums: one jump or two opposite jumps.
        costs=[]
        for a in range(4):
            b,c,d=[(a+h)%4 for h in (1,2,3)]
            diff=np.minimum(np.maximum(W[b]-w[c],W[c]-w[b]),np.maximum(W[a]-w[d],W[d]-w[a]))
            costs.append(gaps[b][1]*W[b]+gaps[c][1]*diff+gaps[d][1]*W[a])
        cost=np.min(costs,axis=0)[ok]
        n=nodes[ok]; weights=np.array(w).T[ok]
        den=np.full(len(n),10**15,dtype=np.int64)
        full_cells=parents is None or orientation
        stride=1 if full_cells else N//128
        if orientation:
            assert N%2==0
            wh=np.array(W).T[ok]
            pmin=np.full(len(n),93000)
            for first,last in [(0,2),(1,3)]:
                lo,hi=arc(first,last)
                distance=np.maximum.reduce([lo-N//2,N//2-hi,0*lo])
                pmin=np.maximum(pmin,sl[distance[ok]])
            # Rounded outward from the two numerator bounds at T=0.08501223.
            re_min=np.maximum(93311,-125144+(1439*pmin*pmin)//(1000*S))
            retained=np.zeros(len(n),dtype=bool)
        for rot in range(0,N,stride):
            a=(n+rot)%N; b=(a+spread+full_cells)%N
            h=np.where(b<a,S,np.minimum(height[a],height[b]))
            lower=np.sum(weights*h//S,axis=1)
            den=np.minimum(den,lower)
            if orientation:
                passed=cost*355*1000>=85*2*113*N*lower
                # Upper cos(2t) from the lower bound on |sin(t)|.
                y=np.where(b<a,0,np.minimum(sl[a],sl[b]))
                cos_upper=S-2*y*y//S
                # Each diagonal measure separately has barycenter P.
                allowed=passed.copy()
                for pair in (slice(0,4,2),slice(1,4,2)):
                    coeff=cos_upper[:,pair]-re_min[:,None]
                    allowed &= np.sum(np.where(coeff>=0,wh[:,pair],weights[:,pair])*coeff,axis=1)>0
                if stationary:
                    lo=slope_lo[a,spread]
                    hi=slope_hi[a,spread]
                    allowed &= (np.where(lo<0,wh,weights)*lo).sum(axis=1)<=0
                    allowed &= (np.where(hi>0,wh,weights)*hi).sum(axis=1)>=0
                if coupled and np.any(allowed):
                    # Compare cost and height with the same cofactor in both.
                    ix=np.flatnonzero(allowed)
                    gap_upper=np.column_stack([r[ok][ix] for _,r in gaps])
                    allowed[ix] &= coupled_margin_test(gap_upper,h[ix],weights[ix],wh[ix],N)
                before+=np.count_nonzero(passed)
                after+=np.count_nonzero(allowed)
                retained |= allowed
                if phase and np.any(allowed):
                    phase_cells.append(np.column_stack((n[allowed],np.full(allowed.sum(),rot))))
        if orientation:
            filtered_shapes+=np.count_nonzero(retained)
        if not full_cells:
            # For the reduced focal ratio x=3.758125, h'' <= x^2 < 15.
            # Linear interpolation of the common rotation costs at most
            # 15*(pi/128)^2/8 per unit weight (< .00113).
            den-=(np.sum(weights,axis=1)*113+99999)//100000
        # Compare with 0.085 using pi<355/113. Integer products below 2^63.
        keep=cost*355*1000>=85*2*113*N*den
        total+=np.count_nonzero(keep)
        survivors[-1]=n[retained if orientation else keep]
        if parents is None and N==256 and i==38:
            ix=np.where((n[:,2]==98)&(n[:,3]==168))[0]
            if ix.size:
                t=ix[0];example=(int(cost[t]),int(den[t]))
    if orientation:
        print('orientation counts: shapes before/after, pairs before/after',total,filtered_shapes,before,after)
    if parents is None and N==256:
        assert total<=183044 and example is not None
        assert example[0]*355*1000 < 82*2*113*N*example[1]
    remaining=filtered_shapes if orientation else total
    print("remaining boxes",remaining,"fraction upper",6*remaining/N**3,"example",example)
    extrema=[]
    for rows in survivors:
        if len(rows):
            a,b,c=rows[:,1],rows[:,2],rows[:,3]
            # Opposite-gap sum = t1 + t3 - t2 in relative angles.
            opposite=a+c-b
            gap_lo=np.minimum.reduce([a,b-a-1,c-b-1,N-c-1])
            gap_hi=np.maximum.reduce([a+1,b-a+1,c-b+1,N-c])
            extrema.append([opposite.min()-1,opposite.max()+2,gap_lo.min(),gap_hi.max()])
    print("opposite sum and individual gap bounds (units pi/N)",
          [min(x[0] for x in extrema),max(x[1] for x in extrema),
           min(x[2] for x in extrema),max(x[3] for x in extrema)])
    if phase:
        cells=np.concatenate(phase_cells)
        joint_branch_radius(N,cells)
        if refine_phase:
            pending=refine_phase_grid(cells,1024)
            if refine_phase in (2048,16384):
                pending=refine_phase_grid(pending,2048)
                from verify_grid_balance import check_balance
                check_balance(pending,2048,finish=refine_phase==16384)
    return survivors

def refine_phase_grid(parents,N):
    """Bisect the supplied parent cells and return unresolved children."""
    from itertools import product as cartesian
    sl=[]; sh=[]
    for j in range(N+1):
        value=sincos(pi*min(j,N-j)/N)[0]
        sl.append(max(0,value.lo*S//BIG))
        sh.append(min(S,-(-value.hi*S//BIG)))
    height=np.array([isqrt(S*S+(3758125*y//S)**2) for y in sl])
    sl,sh=np.array(sl),np.array(sh)
    slope_lo,slope_hi=rotation_slopes(N)
    spread=np.array([0,1,1,1])
    offsets=np.array([(0,*t) for t in cartesian((0,1),repeat=4)])
    survivors=[]
    stationary_count=0
    for chunk in np.array_split(parents,1+len(parents)//1024):
        cells=(2*chunk[:,None,:]+offsets).reshape(-1,5)
        nodes=cells[:,:4]
        def arc(i,j):
            distance=nodes[:,j]-nodes[:,i]+(N if j<i else 0)
            return distance-spread[i],distance+spread[j]
        low=np.full(nodes.shape,S)
        high=low.copy()
        for anchor in range(4):
            b,c,d=[(anchor+k)%4 for k in (1,2,3)]
            for i,j in ((b,c),(c,d),(b,d)):
                l,r=arc(i,j)
                assert l.min()>=0 and r.max()<=N
                lower=np.minimum(sl[l],sl[r])
                upper=np.where((2*l<=N)&(2*r>=N),S,np.maximum(sh[l],sh[r]))
                low[:,anchor]=product(low[:,anchor],lower,False)
                high[:,anchor]=product(high[:,anchor],upper,True)
        a=(nodes+cells[:,4:5])%N
        b=(a+1+spread)%N
        heights=np.where(b<a,S,np.minimum(height[a],height[b]))
        lo=slope_lo[a,spread]
        hi=slope_hi[a,spread]
        ok=((np.where(lo<0,high,low)*lo).sum(axis=1)<=0)&((np.where(hi>0,high,low)*hi).sum(axis=1)>=0)
        stationary_count+=ok.sum()
        gap_upper=np.column_stack([arc(i,(i+1)%4)[1] for i in range(4)])
        ix=np.flatnonzero(ok)
        keep=coupled_margin_test(gap_upper[ix],heights[ix],low[ix],high[ix],N,True)
        survivors.append(cells[ix[keep]])
    kept=np.concatenate(survivors)
    print("four-dimensional children / stationary / margin survivors",
          16*len(parents),stationary_count,len(kept),flush=True)
    return joint_branch_radius(N,kept,collect_pending=True)
def symmetry_volume(rows):
    """Count open mesh tetrahedra surviving all cyclic labels and reflections."""
    from itertools import permutations
    N=len(rows)
    def keys(a,b,c):
        return (a*N+b)*N+c
    nodes=np.concatenate(rows)
    index=np.sort(keys(*nodes[:,1:].T))
    index=np.append(index,N**3)
    count=0
    for ranks in permutations((1,2,3)):
        rank=(0,)+ranks
        live=nodes
        for sign in (1,-1):
            for base in range(4):
                if base==0 and sign==1:
                    continue
                coords=[]
                for step in (1,2,3):
                    j=(base+sign*step)%4
                    # Floor of the signed difference on this open tetrahedron.
                    borrow=int(sign*(rank[j]-rank[base])<0)
                    coords.append((sign*(live[:,j]-live[:,base])-borrow)%N)
                target=keys(*coords)
                live=live[index[np.searchsorted(index,target)]==target]
        count+=len(live)
    print("symmetry tetrahedra",count,"of",N**3,"fraction",count/N**3,flush=True)
    return count

def closed_symmetry_extrema(rows):
    """Linear extrema on the closed intersection of the eight mesh covers.

    A choice of one closed box per labeling imposes integer upper and
    lower bounds on coordinate differences (t0=0, in mesh units).
    At a vertex the tight differences connect all nodes to t0:
    otherwise a disconnected component can translate in both directions.
    All vertices are therefore integral, including lower-dimensional faces.
    """
    from itertools import product
    N=len(rows)
    nodes=np.concatenate(rows)[:,1:]
    assert np.all(nodes[:,0]>0) and np.all(nodes[:,2]+1<N)
    assert np.all(np.diff(nodes,axis=1)>1)
    keys=(nodes[:,0]*N+nodes[:,1])*N+nodes[:,2]
    offsets=[(a*N+b)*N+c for a,b,c in product((0,1),repeat=3)]
    vertex=np.unique(np.concatenate([keys+d for d in offsets]))
    index=np.append(vertex,N**3)
    live=np.stack([vertex*0,vertex//N**2,vertex//N%N,vertex%N],axis=1)
    for sign in (1,-1):
        for base in range(4):
            coords=[(sign*(live[:,(base+sign*j)%4]-live[:,base]))%N
                    for j in (1,2,3)]
            target=(coords[0]*N+coords[1])*N+coords[2]
            live=live[index[np.searchsorted(index,target)]==target]
    gaps=np.diff(live,axis=1,append=np.full((len(live),1),N))
    opposite=gaps[:,0]+gaps[:,2]
    print("closed symmetry vertices",len(live),"opposite and gap extrema",
          opposite.min(),opposite.max(),gaps.min(),gaps.max(),flush=True)
    return live

def branch_samples(count=34):
    import json
    import subprocess
    from pathlib import Path
    js="const {propose}=require('./verify_valley.js'); console.log(JSON.stringify(Array.from({length:Number(process.argv[1])},(_,k)=>propose(k/64))))"
    return json.loads(subprocess.check_output(["node","-e",js,str(count)],cwd=Path(__file__).parent))

def joint_branch_radius(N,cells,collect_pending=False):
    """Match the same lift, labeling and branch sample in (a,u,b)."""
    extended=np.asarray(branch_samples(35))
    extended_grid=np.arange(35)/64
    assert np.all((np.diff(extended,axis=0)>=0)&(64*np.diff(extended,axis=0)<1))
    samples=extended[:-1]
    # pi0 is below pi by less than 1e-12. All lifted angles use < 5 periods.
    pi0=3.141592653589
    mesh=pi0/N
    worst=0
    grid=np.arange(len(samples))/64
    values=np.asarray(samples)
    assert np.all(np.diff(values,axis=0)>=0)
    assert np.all(64*np.diff(values,axis=0)<1)
    certified=np.zeros(2,dtype=int)
    disjoint_count=0
    pending=[]
    actual_bound=np.zeros(2)
    interior_count=0
    for chunk in np.array_split(cells,1+len(cells)//4096):
        nodes=(chunk[:,:4]+chunk[:,4:5]+[.5,1,1,1])*mesh
        best=np.full(len(chunk),10.)
        transverse=np.full(len(chunk),np.inf)
        overhang=np.full(len(chunk),np.inf)
        inside=np.zeros((2,len(chunk)),dtype=bool)
        may_touch=np.zeros(len(chunk),dtype=bool)
        for sign in (1,-1):
            for start in range(4):
                t=sign*nodes[:,start]
                j=(start+sign)%4
                h=(start+2*sign)%4
                g0=(sign*(nodes[:,j]-nodes[:,start]))%pi0
                u=((sign*(nodes[:,h]-nodes[:,j]))%pi0)/2
                a=t+u+pi0/4
                b=t+g0+u
                lift=np.floor((a-.25)/pi0+.5)*pi0
                a=a-lift
                b=b-lift
                left=a-1.5*mesh-1e-9
                right=a+1.5*mesh+1e-9
                outside=np.maximum.reduce([-left,right-grid[-1],0*left])
                # np.interp clamps at the two endpoints. Both predictor
                # components are monotone, so the endpoint range suffices.
                error=np.zeros(len(chunk))
                for i,(center,width) in enumerate([(u,.5*mesh),(b,mesh)]):
                    small=np.interp(left,grid,values[:,i])
                    large=np.interp(right,grid,values[:,i])
                    error=np.maximum(error,np.maximum(center-small,large-center)+width+1e-9)
                # Independent signed displacements in the common rotation
                # and the three relative nodes; the reference node is fixed.
                half=mesh/2
                rs,rj,rh=[half*int(i!=0) for i in (start,j,h)]
                aradius=half+rs+(rj+rh)/2
                in_domain=(a-aradius>=1e-9)&(a+aradius<=grid[-1]-1e-9)
                fourth=(start+3*sign)%4
                g2=(sign*(nodes[:,fourth]-nodes[:,h]))%pi0
                normal=abs(g0+g2-pi0/2)+1.5*mesh+1e-9<=21/256
                available=.0108-(1/256-.003)
                inside[0] |= in_domain & normal & (error<=available)
                # Both interpolant slopes lie in [0,1]. For residual u-Pu,
                # maximizing signs in (rotation,start,j,h) are (-,-,-,+);
                # for b-Pb they are (+,-,+,+). Minima use reversed signs.
                correlated=np.zeros(len(chunk))
                # Use an outer endpoint bound for the opposite, disjointness
                # test, including the last partial segment beyond 33/64.
                possible=(a+aradius>=-1e-9)&(a-aradius<=.517714400+1e-9)
                possible &= abs(g0+g2-pi0/2)<=21/256+1.5*mesh+1e-9
                for i,(center,increment,ashift) in enumerate((
                        (u,(rj+rh)/2,-half-rs+(rh+rj)/2),
                        (b,half+(rj+rh)/2,half-rs+(rh-rj)/2))):
                    upper=center+increment-np.interp(a+ashift,grid,values[:,i])
                    lower=center-increment-np.interp(a-ashift,grid,values[:,i])
                    correlated=np.maximum(correlated,np.maximum(upper,-lower)+1e-9)
                    outer=.0108+(1/256-.003)+1e-9
                    upper_ext=center+increment-np.interp(a+ashift,extended_grid,extended[:,i])
                    lower_ext=center-increment-np.interp(a-ashift,extended_grid,extended[:,i])
                    possible &= (upper_ext>=-outer)&(lower_ext<=outer)
                may_touch |= possible
                inside[1] |= in_domain & normal & (correlated<=available)
                # Prefer the least endpoint overhang among representations
                # meeting this transverse cutoff; break ties by distance.
                cutoff=.125
                select=((transverse>cutoff)&(error<transverse)) | (
                    (error<=cutoff)&((outside<overhang)|((outside==overhang)&(error<transverse))))
                overhang[select]=outside[select]
                transverse[select]=error[select]
                for k,(uk,bk) in enumerate(samples):
                    # Common rotation contributes half a mesh. Relative nodes
                    # contribute at most half a mesh each. b is a midpoint.
                    dist=np.maximum.reduce([abs(a-k/64)+1.5*mesh,
                                            abs(u-uk)+.5*mesh,abs(b-bk)+mesh])
                    best=np.minimum(best,dist)
        worst=max(worst,best.max())
        assert np.isfinite(transverse).all()
        actual_bound=np.maximum(actual_bound,[overhang.max(),transverse.max()])
        interior_count+=np.count_nonzero(overhang==0)
        assert np.all(~inside[0]|inside[1])
        assert np.all(~inside[1]|may_touch)
        disjoint_count+=np.count_nonzero(~may_touch)
        certified+=inside.sum(axis=1)
        if collect_pending:
            pending.append(chunk[~inside[1]])
    print("whole cells in local tube: independent / correlated",certified,"of",len(cells))
    print("certified disjoint from full tube in every labeling",disjoint_count,flush=True)
    print("clamped parameter: overhang and predictor distance (microradians)",
          np.ceil(actual_bound*S).astype(int),"fully interior cells",interior_count,"of",len(cells))
    microradians=int(np.ceil((worst+1e-9)*S))
    print("joint predictor radius in microradians",microradians,"cells",len(cells))
    if collect_pending:
        remaining=np.concatenate(pending)
        assert len(remaining)+certified[1]==len(cells)
        return remaining
    return microradians

def projected_branch_radius(rows):
    """Enclose (u,b-a) distances to predictor samples, allowing relabeling."""
    samples=branch_samples()
    N=len(rows)
    bound=0
    for boxes in rows:
        if not len(boxes):
            continue
        upper=boxes+[0,1,1,1]
        lo=np.roll(boxes,-1,axis=1)-upper
        hi=np.roll(upper,-1,axis=1)-boxes
        lo[:,-1]+=N
        hi[:,-1]+=N
        assert np.all(lo>=0)
        # Integer microradians, outward rounded using 3.141592 < pi < 3.141593.
        low=lo*3141592//N
        high=-(-hi*3141593//N)
        best=np.full(len(boxes),10**7)
        for k,(u,b) in enumerate(samples):
            U=round(u*S)
            B=round((b-k/64)*S)
            # g1=2u, g0=pi/4+b-a. Either neighboring gap can precede g1.
            du=np.maximum(U-low//2,(high+1)//2-U)
            db=np.maximum(B+785399-low,high-785398-B)
            neighbor=np.minimum(np.roll(db,1,axis=1),np.roll(db,-1,axis=1))
            best=np.minimum(best,np.max([du,neighbor],axis=0).min(axis=1))
        bound=max(bound,int(best.max()))
    # Two microradians cover rounding of the sampled predictor coordinates.
    print("projected predictor distance (microradians)",bound+2,flush=True)
    return bound+2

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symmetry",action="store_true",
                        help="refine the coupled cover and intersect all eight labelings")
    parser.add_argument("--phase",action="store_true",
                        help="match actual rotation and transverse shape at N=128 and 256")
    parser.add_argument("--phase-512",action="store_true",
                        help="extend the coupled phase and local tube checks through N=512")
    parser.add_argument("--phase-1024",action="store_true",
                        help="refine surviving four-dimensional cells through N=1024")
    parser.add_argument("--phase-2048",action="store_true",
                        help="bisect only unresolved N=1024 cells and check all their children")
    parser.add_argument("--crossing-proof",action="store_true",
                        help="verify the crossing-interval cover through balanced mesh 16384")
    options=parser.parse_args()
    fine_level=2048 if options.phase_2048 else 1024 if options.phase_1024 else 0
    if options.crossing_proof:
        fine_level=16384
    if options.phase or options.phase_512 or fine_level:
        tests=dict(orientation=True,stationary=True,coupled=True,phase=True)
        parents=run(128,**tests)
        parents=run(256,parents,**tests)
        if options.phase_512 or fine_level:
            run(512,parents,refine_phase=fine_level,**tests)
        if not options.symmetry:
            raise SystemExit
    if options.symmetry:
        coarse=run(128,orientation=True,stationary=True,coupled=True)
        symmetry_volume(coarse)
        coarse=run(256,coarse)
    else:
        coarse=run()
    fine=run(512,coarse)
    final=run(1024,fine)
    if options.symmetry:
        symmetry_volume(final)
        closed_symmetry_extrema(final)
        projected_branch_radius(final)

