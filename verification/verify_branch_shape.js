/* Certify the stationary points of the balanced transverse branch at
 * x=3.75812584. Run with Node.js and no external packages.
 * Coefficients are normalized multivariate Taylor derivatives in (s,p,q).
 * p and q translate the two shape coordinates away from a cubic predictor.
 */
'use strict';
const assert = require('node:assert/strict');
const { propose, ratios, stripLine } = require('./verify_valley.js');

// Widen each rounded result by more than one ulp in this bounded calculation.
const zero = [0,0], one = [1,1], exact = x => [x,x];
function outward(a,b=a) {
  assert(Number.isFinite(a) && Number.isFinite(b) && a<=b);
  return [a-(Math.abs(a)*5e-16+1e-300),b+(Math.abs(b)*5e-16+1e-300)];
}
const add = (a,b) => outward(a[0]+b[0],a[1]+b[1]);
const neg = a => [-a[1],-a[0]];
function mul(a,b) {
  const x=a[0]*b[0], y=a[0]*b[1], z=a[1]*b[0], w=a[1]*b[1];
  return outward(Math.min(x,y,z,w),Math.max(x,y,z,w));
}
const inv = a => { assert(a[0]>0); return outward(1/a[1],1/a[0]); };
const mag = a => Math.max(-a[0],a[1]);
const mid = a => (a[0]+a[1])/2;
const sym = x => [-x,x];
function trig(a,cos) {
  const m=mid(a), c=exact(m), x2=neg(mul(c,c));
  assert(Math.abs(m)<3.2);
  let t=cos?one:c, sum=t;
  for(let n=1;n<=17;n++) {
    const k=2*n+(cos?0:1);
    t=mul(t,mul(x2,outward(1/(k*(k-1)))));
    sum=add(sum,t);
  }
  // Taylor remainder at the center, then the Lipschitz extension to a.
  const radius=add(outward(Math.max(m-a[0],a[1]-m)),exact(1e-20))[1];
  return add(sum,sym(radius));
}

const degree=5, indices=[], ids=new Map(), products=[];
const id=(i,j,k)=>ids.get([i,j,k].join(','));
for(let d=0;d<=degree;d++) for(let i=0;i<=d;i++) for(let j=0;j<=d-i;j++) {
  const k=d-i-j;
  if(j+k>3) continue;
  ids.set([i,j,k].join(','),indices.length);
  indices.push([i,j,k]);
}
for(const [i,j,k] of indices) {
  const terms=[];
  for(let l=0;l<=i;l++) for(let m=0;m<=j;m++) for(let n=0;n<=k;n++)
    terms.push([id(l,m,n),id(i-l,j-m,k-n)]);
  products.push(terms);
}
const constant = v => {const a=Array(indices.length).fill(zero); a[0]=v; return a;};
const C = x => constant(exact(x));
const plus = (a,b) => a.map((v,i)=>add(v,b[i]));
const minus = (a,b) => a.map((v,i)=>add(v,neg(b[i])));
const scale = (a,c) => a.map(v=>mul(v,c));
function times(a,b) {
  return products.map(terms=>{
    let t=zero;
    for(const [l,r] of terms) if(a[l]!==zero && b[r]!==zero) t=add(t,mul(a[l],b[r]));
    return t;
  });
}
// The constant coefficient of d vanishes exactly. The truncated power series
// is the derivative composition rule even for an interval of base points.
function compose(a,coeff) {
  const d=a.slice(); d[0]=zero;
  let out=constant(coeff[degree]);
  for(let k=degree-1;k>=0;k--) {
    out=times(out,d); out[0]=coeff[k];
  }
  return out;
}
function sin(a) {
  const s=trig(a[0],false), c=trig(a[0],true);
  return compose(a,[s,c,mul(neg(s),exact(.5)),mul(neg(c),outward(1/6)),
    mul(s,outward(1/24)),mul(c,outward(1/120))]);
}
function sqrt(a) {
  assert(a[0][0]>0);
  const bounds=outward(Math.sqrt(a[0][0]),Math.sqrt(a[0][1]));
  assert(bounds[0]>0 && mul(exact(bounds[0]),exact(bounds[0]))[1]<=a[0][0]);
  assert(mul(exact(bounds[1]),exact(bounds[1]))[0]>=a[0][1]);
  const coeff=[bounds], v=inv(a[0]);
  for(let j=1;j<=degree;j++)
    coeff.push(mul(coeff[j-1],mul(v,outward((1.5-j)/j))));
  return compose(a,coeff);
}
function ratio(num,den) {
  const out=[], v=inv(den[0]);
  for(let i=0;i<products.length;i++) {
    let r=num[i];
    for(const [j,k] of products[i]) if(j!==0) r=add(r,neg(mul(den[j],out[k])));
    out.push(mul(r,v));
  }
  return out;
}

const focus0=outward(3.75812584);
function evaluate(a,line,sRange,radius,focus=focus0) {
  const s=constant(sRange); s[id(1,0,0)]=one;
  function coordinate(poly,p,q) {
    let z=C(poly[3]);
    for(let j=2;j>=0;j--) z=plus(C(poly[j]),times(s,z));
    z[0]=add(z[0],sym(radius)); z[id(0,p,q)]=one;
    return z;
  }
  const u=coordinate(line[0],1,0), b=coordinate(line[1],0,1);
  const pi4=constant(outward(Math.PI/4)), aJet=plus(C(a),s), v=plus(u,pi4);
  const d=minus(b,aJet);
  const gaps=[plus(pi4,d),scale(u,exact(2)),minus(pi4,d),scale(minus(pi4,u),exact(2))];
  const angles=[minus(aJet,v),minus(b,u),plus(b,u),plus(aJet,v)];
  for(const g of gaps) assert(g[0][0]>0 && g[0][1]<1.57);
  const sg=gaps.map(sin);
  let partial=C(0),num=C(0),den=C(0);
  for(let i=0;i<4;i++) {
    const j=(i+1)%4, k=(i+2)%4;
    const w=times(times(sg[j],sg[k]),sin(plus(gaps[j],gaps[k])));
    if(i<3) {
      partial=i%2?minus(partial,w):plus(partial,w);
      const term=times(gaps[i],partial);
      num=i%2?minus(num,term):plus(num,term);
    }
    const y=scale(sin(angles[i]),focus);
    den=plus(den,times(w,sqrt(plus(C(1),times(y,y)))));
  }
  return ratio(num,scale(den,exact(2)));
}

// Shape proposals have no evidentiary role. Cancel successive coefficients of
// the transverse gradient by solving with the same point Hessian each time.
function predictor(a) {
  const line=propose(a).map(x=>[x,0,0,0]);
  for(let d=1;d<=3;d++) {
    const r=evaluate(a,line,zero,0);
    const U=2*mid(r[id(0,2,0)]), W=2*mid(r[id(0,0,2)]), B=mid(r[id(0,1,1)]);
    const m=mid(r[id(d,1,0)]), n=mid(r[id(d,0,1)]), det=U*W-B*B;
    line[0][d]=(B*n-W*m)/det;
    line[1][d]=(B*m-U*n)/det;
  }
  return line;
}
const fac=[1,1,2,6,24,120];
function certify(lo,hi,focus,radius) {
  const a=(lo+hi)/2, h=(hi-lo)/2, s=sym(h);
  assert(a-h===lo && a+h===hi); // dyadic subdivision
  const line=predictor(a), point=evaluate(a,line,zero,0,focus), box=evaluate(a,line,s,radius,focus);
  // Enclose a derivative on the centerline by Taylor's theorem in s.
  function along(i,j,k) {
    const last=degree-j-k;
    function coefficient(r,l) {
      return mul(exact(fac[l]/fac[l-i]*fac[j]*fac[k]),r[id(l,j,k)]);
    }
    let z=coefficient(box,last);
    for(let l=last-1;l>=i;l--) z=add(coefficient(point,l),mul(s,z));
    return z;
  }
  function raw(i,j,k) {return mul(exact(fac[i]*fac[j]*fac[k]),box[id(i,j,k)]);}
  function tube(i,j,k) {
    const lipschitz=add(exact(mag(raw(i,j+1,k))),exact(mag(raw(i,j,k+1))))[1];
    return add(along(i,j,k),sym(mul(exact(radius),exact(lipschitz))[1]));
  }
  // Gershgorin and the 1-norm upper bound give conservative Euclidean bounds.
  const mu=add(exact(-Math.max(raw(0,2,0)[1],raw(0,0,2)[1])),exact(-mag(raw(0,1,1))))[0];
  const gradient=add(exact(mag(along(0,1,0))),exact(mag(along(0,0,1))))[1];
  if(mu<=0 || gradient>=mul(exact(mu),exact(radius/4))[0]) return null;
  const mixed=add(exact(mag(tube(1,1,0))),exact(mag(tube(1,0,1))))[1];
  const slope=add(along(1,0,0),sym(mul(exact(radius),exact(mixed))[1]));
  const rss=tube(2,0,0);
  const curvature=add(rss,[0,mul(mul(exact(mixed),exact(mixed)),inv(exact(mu)))[1]]);
  return {lo,hi,line,radius,mu,gradient,slope,curvature,focus};
}
function at(line,s) {
  return line.map(poly=>poly.reduceRight((acc,c)=>add(mul(acc,s),exact(c)),zero));
}
function offsets(cell,a) {
  const center=(cell.lo+cell.hi)/2;
  return at(cell.line,add(exact(a),exact(-center)));
}
function join(left,right) {
  assert(left.hi===right.lo);
  const l=offsets(left,left.hi), r=offsets(right,right.lo);
  for(let j=0;j<2;j++)
    assert(mag(add(l[j],neg(r[j]))) < right.radius/2);
}
function peakAt(cell,a) {
  assert(cell.lo<=a && a<=cell.hi);
  const s=add(exact(a),exact(-(cell.lo+cell.hi)/2));
  const p=evaluate((cell.lo+cell.hi)/2,cell.line,s,0,cell.focus);
  const mixed=evaluate((cell.lo+cell.hi)/2,cell.line,s,cell.radius,cell.focus);
  const m=add(exact(mag(mixed[id(1,1,0)])),exact(mag(mixed[id(1,0,1)])));
  const g=add(exact(mag(p[id(0,1,0)])),exact(mag(p[id(0,0,1)])));
  const gain=mul(mul(g,g),inv(mul(exact(2),exact(cell.mu))))[1];
  return {slope:add(p[id(1,0,0)],sym(mul(exact(cell.radius),m)[1])),
    height:add(p[0],[0,gain])};
}
function verifyBranch(focus,radius,ae,band=false) {
  const zones=[
    [0,1/32,'curvature',-1,2.0e-8], [1/32,1/4,'slope',-1,3.8e-10],
    [1/4,9/32,'curvature',1,2.8e-8], [9/32,31/64,'slope',1,3.9e-10],
    [31/64,133/256,'curvature',-1,3.1e-8]
  ];
  const cells=[];
  for(const [left,right,key,sign,margin] of zones) {
    let worst=Infinity, count=0;
    function visit(lo,hi) {
      const cell=certify(lo,hi,focus,radius);
      const bound=cell && (sign>0 ? cell[key][0] : -cell[key][1]);
      if(!cell || bound<=0) {
        assert(hi-lo>2**-20,'refinement exhausted');
        const mid=(lo+hi)/2;
        visit(lo,mid); visit(mid,hi); return;
      }
      if(cells.length) join(cells[cells.length-1],cell);
      cells.push(cell); count++; worst=Math.min(worst,bound);
    }
    for(let i=left*256;i<right*256;i++) visit(i/256,(i+1)/256);
    assert(worst>outward(margin)[1]);
    console.log({left,right,key,sign,count,margin:worst});
  }
  const find=a=>cells.find(c=>c.lo<=a && a<=c.hi);
  // Identify the odd peak by reflection and uniqueness. On the first slice
  // the reflected stationary point stays in the same strictly concave box.
  const start=cells[0], [centerU,centerB]=offsets(start,0);
  const odd=band ? outward(.217136942,.217136945) : outward(.21713694356,.21713694358);
  assert(mag(add(centerU,neg(odd)))<start.radius);
  assert(2*mag(centerB)<start.radius/2);
  // The pre-existing even fixed critical bracket has u=b=pi/4-a.
  const end=find(ae[0]);
  assert(ae[1]<end.hi);
  const s=add(ae,exact(-(end.lo+end.hi)/2));
  const fixed=add(outward(Math.PI/4),neg(ae));
  for(const z of at(end.line,s)) assert(mag(add(z,neg(fixed)))<end.radius);
  if(band) {
    let count=0, minLoss=Infinity, minDet=Infinity;
    const radius=outward(.00500001)[1], epsilon=outward(.001)[1];
    assert(add(outward(.005),exact(cells[0].radius/4))[1]<radius);
    for(const cell of cells) {
      const a=(cell.lo+cell.hi)/2, half=(cell.hi-cell.lo)/2;
      // Enclose the true transverse peak in the full normal-strip coordinates.
      const coarse=stripLine(Math.floor(64*a));
      assert(cell.lo>=coarse.a && cell.hi<=coarse.a+1/64);
      for(const [j,key] of ['u','b'].entries()) {
        const [v,d,e,f]=cell.line[j], [c,b]=coarse[key];
        const intercept=add(add(exact(v),neg(exact(c))),neg(mul(exact(a-coarse.a),exact(b))));
        const slope=add(exact(d),neg(exact(b)));
        const delta=add(intercept,mul(sym(half),add(slope,mul(sym(half),add(exact(e),mul(sym(half),exact(f)))))));
        assert(add(add(exact(mag(delta)),exact(cell.radius/4)),outward(.003))[1]<1/256);
      }
      function visit(lo,hi) {
        const r=neighborhood(a,lo,hi,cell.line,radius,epsilon,focus);
        if(!r.concave || r.loss<=outward(.01)[1]) {
          assert(hi-lo>2**-17,'wide tube refinement exhausted');
          const m=(hi+lo)/2;
          visit(lo,m); visit(m,hi); return;
        }
        count++; minLoss=Math.min(minLoss,r.loss); minDet=Math.min(minDet,r.det);
      }
      visit(-half,half);
    }
    console.log({wideTubeCells:count,minLoss,minDet});
    return;
  }
  const test=a=>peakAt(find(a),a);
  const left=test(.265), right=test(.267);
  assert(left.slope[1]<0 && right.slope[0]>0);
  let l=.265, r=.267;
  for(let i=0;i<16;i++) {
    const a=(l+r)/2, d=test(a).slope;
    if(d[1]<0) l=a;
    else if(d[0]>0) r=a;
    else break;
  }
  // Any point in the final bracket is within its width of the minimum.
  let maxSlope=0;
  for(const c of cells) if(c.lo<=r && l<=c.hi) maxSlope=Math.max(maxSlope,mag(c.slope));
  const height=test(l).height;
  const minHeight=add(height,[-mul(outward(r-l),exact(maxSlope))[1],0]);
  const depth=add(test(0).height,neg(minHeight));
  console.log({cells:cells.length, minimumBracket:[l,r],minHeight,oddToMinimum:depth});
  assert(l>=.265625 && r<outward(.265629)[0]);
  assert(depth[0]>outward(4.7358e-10)[1] && depth[1]<outward(4.7366e-10)[0]);
}
// Centered bounds for a wider box in the original shape coordinates.
function neighborhood(a,lo,hi,line,radius,epsilon,focus,balancedOnly=false) {
  const slab=[lo,hi], h=mag(slab), center=evaluate(a,line,slab,0,focus);
  const box=evaluate(a,line,slab,radius,focus);
  function hessian(j,k) {
    const c=mul(exact(fac[j]*fac[k]),center[id(0,j,k)]);
    const p=mul(exact(fac[j+1]*fac[k]),box[id(0,j+1,k)]);
    const q=mul(exact(fac[j]*fac[k+1]),box[id(0,j,k+1)]);
    return add(c,sym(mul(exact(radius),add(exact(mag(p)),exact(mag(q))))[1]));
  }
  const U=hessian(2,0), B=hessian(1,1), W=hessian(0,2);
  const mu=.05;
  const det=add(mul(add(U,exact(mu)),add(W,exact(mu))),neg(mul(B,B)));
  const concave=add(U,exact(mu))[1]<0 && det[0]>0;
  if(balancedOnly) return {concave,det:det[0]};
  // The normal jets use the older quadratic evaluator. Absorb the omitted
  // cubic predictor term into its coordinate radius on the full cell.
  const quadratic={a,u:line[0].slice(0,3),b:line[1].slice(0,3)};
  const cubic=mul(exact(Math.max(...line.map(p=>Math.abs(p[3])))),
    mul(exact(h),mul(exact(h),exact(h))))[1];
  const width=add(exact(radius),exact(cubic))[1];
  let loss=Infinity;
  for(const side of [-1,1]) {
    const central=ratios(lo,hi,0,side,quadratic,focus,0,true);
    const wide=ratios(lo,hi,width,side,quadratic,focus,epsilon,true);
    for(let i=0;i<2;i++) {
      const r=wide[i], variation=add(mul(exact(epsilon),exact(mag(r[4]))),
        mul(exact(width),add(exact(mag(r[5])),exact(mag(r[6])))));
      const base=side<0 ? central[i][1][0] : -central[i][1][1];
      loss=Math.min(loss,add(exact(base),neg(variation))[0]);
    }
  }
  return {concave,loss,det:det[0]};
}
module.exports={neighborhood};
if(require.main===module) {
  verifyBranch(focus0,5e-11,outward(.517714398425,.517714398445));
  verifyBranch(outward(3.758125837,3.758125841),2e-8,
    outward(.517714397,.517714400),true);
}
