// Run with Node.js: node verify_valley.js. Interval jets use binary64
// arithmetic with outward padding exceeding round-to-nearest error here.
'use strict';
const assert = require('node:assert/strict');
function interval(lo, hi = lo) {
  assert(Number.isFinite(lo) && Number.isFinite(hi) && lo <= hi);
  return [lo - 5e-16*(1+Math.abs(lo)), hi + 5e-16*(1+Math.abs(hi))];
}
const add = (x,y) => interval(x[0]+y[0], x[1]+y[1]);
const neg = x => [-x[1], -x[0]];
function mul(x,y) {
  const values = x.flatMap(a => y.map(b => a*b));
  return interval(Math.min(...values), Math.max(...values));
}
function inverse(x) {
  assert(x[0]>0);
  return interval(1/x[1], 1/x[0]);
}
const absMax = x => Math.max(-x[0], x[1]);
function trig(x, cosine) {
  const m=(x[0]+x[1])/2;
  assert(Math.abs(m)<3.2);
  let term=cosine ? interval(1) : interval(m), sum=term;
  for(let n=1;n<=17;n++) {
    const k=2*n+(cosine ? 0 : 1);
    term=mul(term,mul(neg(mul(interval(m),interval(m))),interval(1/(k*(k-1)))));
    sum=add(sum,term);
  }
  // Both remainders are at most 3.2^36/36! < 1e-20.
  const radius=Math.max(m-x[0],x[1]-m)+1e-16;
  return interval(sum[0]-radius,sum[1]+radius);
}
// Entries: value, three first derivatives, then the row-major Hessian.
// Coordinates are centerline displacement s and transverse offsets u,b.
// For the normal check coordinate 0 instead differentiates epsilon.
const zero=[0,0];
const constant=x=>[x,...Array(12).fill(zero)];
const C=x=>constant(interval(x));
const plus=(x,y)=>x.map((v,i)=>add(v,y[i]));
const minus=x=>x.map(neg);
function product(x,y) {
  const z=[mul(x[0],y[0])];
  for(let j=1;j<=3;j++) z.push(add(mul(x[j],y[0]),mul(x[0],y[j])));
  for(let j=1;j<=3;j++) for(let k=1;k<=3;k++) {
    const i=4+3*(j-1)+k-1;
    z.push(add(add(mul(x[i],y[0]),mul(x[0],y[i])),add(mul(x[j],y[k]),mul(x[k],y[j]))));
  }
  return z;
}
const scale=(x,c)=>x.map(v=>mul(v,interval(c)));
function compose(x,value,first,second) {
  return x.map((v,i)=>i===0 ? value : i<4 ? mul(first,v) :
    add(mul(first,v),mul(second,mul(x[1+Math.floor((i-4)/3)],x[1+(i-4)%3]))));
}
function sine(x) {
  const v=trig(x[0],false);
  return compose(x,v,trig(x[0],true),neg(v));
}
function reciprocal(x) {
  const v=inverse(x[0]), sq=mul(v,v);
  return compose(x,v,neg(sq),mul(interval(2),mul(v,sq)));
}
function root(x) {
  assert(x[0][0]>0);
  const v=interval(Math.sqrt(x[0][0]),Math.sqrt(x[0][1]));
  const first=mul(interval(.5),inverse(v));
  return compose(x,v,first,neg(mul(first,mul(interval(.5),inverse(x[0])))));
}
const originalLine={a:.264,u:[.230134196,.098916,.1905],b:[.128166682,.507140,.1244]};
function ratios(lo,hi,radius,side=0,line=originalLine,focus=interval(3.75812584),normalWidth=.0001,allMedians=false,normalStart=0) {
  const s=constant(interval(lo,hi)), eps=constant(side>0 ? interval(normalStart,normalWidth) :
    side<0 ? interval(-normalWidth,-normalStart) : zero);
  (side ? eps : s)[1]=[1,1];
  function center(base,linear,quadratic,index) {
    const z=plus(C(base),product(s,plus(C(linear),scale(s,quadratic))));
    z[0]=add(z[0],interval(-radius,radius)); z[index]=[1,1];
    return z;
  }
  const a=plus(C(line.a),s),u=center(...line.u,2);
  const b=center(...line.b,3), pi=C(Math.PI),v=plus(u,scale(pi,.25));
  const t=[plus(a,minus(v)),plus(b,minus(u)),plus(b,u),plus(plus(a,v),eps)];
  const gaps=t.map((z,i)=>plus(i<3?t[i+1]:plus(t[0],pi),minus(z)));
  let total=C(0),numerator=C(0),denominator=C(0);
  const partial=[];
  for(let i=0;i<4;i++) {
    assert(gaps[i][0][0]>0 && gaps[i][0][1]<1.57);
    const d=gaps[(i+1)%4], f=gaps[(i+2)%4];
    const w=product(sine(d),product(sine(f),sine(plus(d,f))));
    total=i===3 ? C(0) : plus(total,i%2 ? minus(w) : w);
    partial.push(total);
    numerator=plus(numerator,product(gaps[i],i%2 ? minus(total) : total));
    const y=sine(t[i]).map(v=>mul(v,focus));
    denominator=plus(denominator,scale(product(w,root(plus(C(1),product(y,y)))),2));
  }
  const factor=reciprocal(denominator);
  if(!side) return [product(numerator,factor)];
  const pair=side>0 ? [partial[0],partial[2]] : [partial[1],partial[3]];
  return pair.filter((z,i)=>allMedians || (side>0 ? z[0][0]<=pair[1-i][0][1] :
    z[0][1]>=pair[1-i][0][0])).map(m=>
    product(plus(numerator,minus(scale(product(eps,m),2))),factor));
}
// Continue the same predictor through a wider tube. Strict concavity and
// the center gradient bound locate the peak within each transverse slice.
function verifyExtendedTube(line=originalLine,count=1500,geometryOnly=false) {
  const halfWidth=0.00004, step=geometryOnly ? .0001 : .00002;
  let gradient=0, curvature=-Infinity, value=-Infinity;
  let left=Infinity, right=-Infinity;
  for(let i=-count;i<count;i++) {
    const mid=(i+0.5)*step, h=step/2+1e-16;
    const [point]=ratios(mid,mid,0,0,line);
    const [cell]=ratios(mid-h,mid+h,halfWidth,0,line);
    const bound=j=>absMax(point[j])+h*absMax(cell[4+j-1]);
    gradient=Math.max(gradient,Math.hypot(bound(2),bound(3)));
    curvature=Math.max(curvature,Math.max(cell[8][1],cell[12][1])+absMax(cell[9]));
    value=Math.max(value,point[0][1]+h*absMax(point[1])+h*h*absMax(cell[4])/2);
  }
  for(let i=-Math.round(count*step/.0001);i<Math.round(count*step/.0001);i++) {
    const lo=i*0.0001-1e-16, hi=(i+1)*0.0001+1e-16;
    for(const r of ratios(lo,hi,halfWidth,-1,line)) left=Math.min(left,r[1][0]);
    for(const r of ratios(lo,hi,halfWidth,1,line)) right=Math.max(right,r[1][1]);
  }
  const mu=-curvature;
  console.log({a:line.a,gradient,mu,upper:value+gradient**2/(2*mu)+1e-15,left,right});
  assert(mu>.05 && gradient/mu < halfWidth/2);
  if(!geometryOnly) assert(value+gradient**2/(2*mu)+1e-15 < 0.08501224237);
  assert(left>0 && right<0);
}
// Newton iterates propose centers only. All assertions use interval jets.
function propose(a) {
  const line={a,u:[.217+.19*a*a,0,0],b:[.48*a,0,0]};
  const mid=x=>(x[0]+x[1])/2;
  for(let n=0;n<6;n++) {
    const [jet]=ratios(0,0,0,0,line);
    const [g,h,U,V,W]=[2,3,8,9,12].map(i=>mid(jet[i]));
    const det=U*W-V*V;
    line.u[0]-=(W*g-V*h)/det;
    line.b[0]-=(U*h-V*g)/det;
  }
  return [line.u[0],line.b[0]];
}
function verifyJoinedTubes(geometryOnly=false) {
  let previous;
  for(let k=geometryOnly ? -5 : 0;k<(geometryOnly ? 22 : 18);k++) {
    const a=(94+20*k)/1000, h=.01;
    const left=propose(a-h), center=propose(a), right=propose(a+h);
    const coefficients=i=>[center[i],(right[i]-left[i])/(2*h),
      (right[i]+left[i]-2*center[i])/(2*h*h)];
    const line={a,u:coefficients(0),b:coefficients(1)};
    if(process.argv.includes('--odd-slope') && geometryOnly && (k===-4 || k===-3)) {
      if(k===-4) {
        const u=.21713991298709254, b=.001898954063605002;
        const anchor={a:.004,u:[u,0,0],b:[b,0,0]};
        const [point]=ratios(0,0,1e-15,0,anchor);
        assert(Math.hypot(absMax(point[2]),absMax(point[3]))<1.1e-12);
        for(const [key,z] of [['u',u],['b',b]]) {
          const q=line[key];
          assert(Math.abs(q[0]-.01*(q[1]-.01*q[2])-z)<1e-8);
        }
        const [cell]=ratios(-.01-1e-16,-.01+1e-16,.00004,0,line);
        assert(Math.max(cell[8][1],cell[12][1])+absMax(cell[9])<-.4);
      }
      verifySlope(line,-.01,k===-4 ? .01 : -.0099,false);
    }
    if(process.argv.includes('--even-strip') && geometryOnly && (k===20 || k===21)) {
      // Recenter near the nearly stationary end to sharpen the mixed
      // derivative correction. Certify inclusion in the original shape tube.
      const pieces=k===20 ? 4 : 3;
      for(let j=0;j<pieces;j++) {
        const l=-.01+j*.005, r=Math.min(l+.005,k===20 ? .01 : .003501);
        const m=(l+r)/2, w=(r-l)/2;
        const zl=propose(a+l), zm=propose(a+m), zr=propose(a+r);
        const fine={a:a+m};
        for(const [i,key] of ['u','b'].entries()) {
          const q=line[key], f=[zm[i],(zr[i]-zl[i])/(2*w),(zr[i]+zl[i]-2*zm[i])/(2*w*w)];
          fine[key]=f;
          assert(Math.abs(q[0]+m*(q[1]+m*q[2])-f[0])
            +w*Math.abs(q[1]+2*m*q[2]-f[1])+w*w*Math.abs(q[2]-f[2])+1e-12 < 1e-5);
        }
        verifySlope(fine,-w-3e-16,w+3e-16,true);
      }
      if(k===21) verifyEvenCap(line);
    }
    if(previous) {
      // At the common decimal endpoint, the peak in the first box
      // lies in the second by the half-width distance check.
      for(const key of ['u','b']) {
        const endpoint=(p,s)=>p[0]+s*(p[1]+s*p[2]);
        assert(Math.abs(endpoint(previous[key],h)-endpoint(line[key],-h))<1e-8);
      }
    }
    if(geometryOnly) {
      // Identify the tracked peaks with the endpoint certificates.
      for(const anchor of [0,.517714398435]) {
        if(Math.abs(anchor-a)>h) continue;
        const s=anchor-a, fixed= Math.PI/4-anchor;
        const reference=anchor===0 ? [propose(0)[0],0] : [fixed,fixed];
        for(const [j,key] of ['u','b'].entries()) {
          const q=line[key];
          assert(Math.abs(q[0]+s*(q[1]+s*q[2])-reference[j])<1e-6);
          assert(Math.abs(q[1])+2*h*Math.abs(q[2])<2);
        }
      }
    }
    verifyExtendedTube(line,geometryOnly ? 100 : 500,geometryOnly);
    previous=line;
  }
}
// A short rational mesh closes the last part where V' vanishes.
function verifyEvenCap(parent) {
  const line={a:.51761,u:[.267663123461337,.1977,.198],
    b:[.267620656745782,.60447,.265]};
  let gradient=0, mu=Infinity, second=0;
  for(let i=-110;i<110;i++) {
    const mid=(i+.5)*1e-6, half=.500000001e-6;
    const [p]=ratios(mid,mid,0,0,line);
    const [r]=ratios(mid-half,mid+half,2e-7,0,line);
    const derivative=j=>absMax(p[j])+half*absMax(r[4+j-1]);
    gradient=Math.max(gradient,Math.hypot(derivative(2),derivative(3)));
    mu=Math.min(mu,-Math.max(r[8][1],r[12][1])-absMax(r[9]));
    second=Math.max(second,absMax(r[4]));
    for(const key of ['u','b']) {
      const at=(poly,s)=>poly[0]+s*(poly[1]+s*poly[2]);
      const delta=line.a-parent.a+mid;
      assert(Math.abs(at(line[key],mid)-at(parent[key],delta))<1e-6);
      assert(Math.abs(line[key][1])+2*.01*Math.abs(line[key][2])<2);
      assert(Math.abs(parent[key][1])+2*.01*Math.abs(parent[key][2])<2);
    }
  }
  console.log({evenCap:true,gradient,mu,second});
  assert(mu>.1 && gradient<5e-9 && second<.001);
}
// Bound the envelope derivative by the centerline derivative and
// the transverse mixed derivative times the distance to the peak.
function verifySlope(line,start,stop,increasing) {
  const radius=increasing ? 3e-8 : 3e-7;
  const stack=[[start,stop]];
  let worst=-Infinity, boxes=0;
  while(stack.length) {
    const [lo,hi]=stack.pop(), mid=(lo+hi)/2, h=(hi-lo)/2+2e-16;
    const [p]=ratios(mid,mid,0,0,line);
    const [r]=ratios(mid-h,mid+h,radius,0,line);
    const mu=-Math.max(r[8][1],r[12][1])-absMax(r[9]);
    if(mu<=0) { assert(h>1e-10); stack.push([lo,mid],[mid,hi]); continue; }
    const grad=Math.hypot(absMax(p[2])+h*absMax(r[5]),absMax(p[3])+h*absMax(r[6]));
    const distance=grad/mu+1e-16;
    const upper=(increasing ? -p[1][0] : p[1][1])+h*absMax(r[4])+distance*Math.hypot(absMax(r[5]),absMax(r[6]))+1e-16;
    if(distance<radius && upper<0) {
      worst=Math.max(worst,upper);
      boxes++;
    } else {
      assert(h>1e-10);
      stack.push([lo,mid],[mid,hi]);
    }
  }
  console.log({slopeAnchor:line.a,increasing,boxes,worst});
}
function verifyEndpointCurvature(line,lo,hi,radius,verbose=true) {
  const mid=(lo+hi)/2;
  const end=Math.max(mid-lo,hi-mid)+1e-18;
  const [p]=ratios(mid,mid,0,0,line);
  const [r]=ratios(lo,hi,radius,0,line);
  const mu=-Math.max(r[8][1],r[12][1])-absMax(r[9]);
  const gradient=Math.hypot(absMax(p[2])+end*absMax(r[5]),absMax(p[3])+end*absMax(r[6]));
  const det=add(mul(r[8],r[12]),neg(mul(r[9],r[9])));
  const m=r[5], n=r[6];
  const adj=add(add(mul(r[12],mul(m,m)),mul(r[8],mul(n,n))),neg(mul(interval(2),mul(r[9],mul(m,n)))));
  const curvature=add(r[4],neg(mul(adj,inverse(det))));
  if(verbose) console.log({anchor:line.a,lo,hi,radius,mu,gradient,curvature});
  assert(mu>0 && gradient<mu*radius && curvature[1]<0);
  return curvature;
}
function verifyOddEndpoint() {
  const [u]=propose(0);
  verifyEndpointCurvature({a:0,u:[u,0,.1856],b:[0,.474736,0]},0,2e-10,5e-11);
}
function verifyEvenEndpoint() {
  const a=.517714398435, fixed=Math.PI/4-a;
  const bracket=1e-11, radius=5e-11;
  // Along the reflection-fixed family u=b=pi/4-a. Enlarge the
  // rounded intercept explicitly when checking the derivative signs.
  const axis={a,u:[fixed,-1,0],b:[fixed,-1,0]};
  const [left]=ratios(-bracket,-bracket,1e-15,0,axis);
  const [right]=ratios(bracket,bracket,1e-15,0,axis);
  assert(left[1][0]>0 && right[1][1]<0);
  console.log({fixedLeft:left[1],fixedRight:right[1]});
  const line={a,u:[fixed,.20,0],b:[fixed,.61,0]};
  // The fixed critical point is in the transverse box for this line.
  assert(1.61*bracket+1e-15 < radius);
  verifyEndpointCurvature(line,-2e-10,2e-10,radius);
}
// Shared predictor across cells; overlap ensures uniqueness glues the peaks.
function continueEndpoint(even) {
  const a=even ? .517714398435 : 0;
  const fixed=even ? Math.PI/4-a : propose(0)[0];
  const line={a,u:[fixed,0,0],b:[even ? fixed : 0,0,0]};
  const [jet]=ratios(0,0,0,0,line);
  const midpoint=v=>(v[0]+v[1])/2;
  const [m,n,U,V,W]=[5,6,8,9,12].map(i=>midpoint(jet[i]));
  const det=U*W-V*V;
  line.u[1]=(V*n-W*m)/det;
  line.b[1]=(V*m-U*n)/det;
  const radius=6e-11, step=1e-9, count=1000;
  // Enclose the reflection-fixed stationary point at the even end.
  assert(!even || (1+Math.max(Math.abs(line.u[1]),Math.abs(line.b[1])))*1e-11+1e-15<radius);
  let upper=-Infinity;
  for(let k=0;k<count;k++) {
    const lo=(even ? -k-1 : k)*step-1e-16;
    const hi=(even ? -k : k+1)*step+1e-16+(even && k===0 ? 1e-11 : 0);
    upper=Math.max(upper,verifyEndpointCurvature(line,lo,hi,radius,false)[1]);
  }
  console.log({endpoint:even?'even':'odd',length:step*count,upper});
}
function stripLine(k) {
  const a=k/64, l=propose(a), r=propose(a+1/64);
  const coeff=j=>[l[j],64*(r[j]-l[j]),0];
  return {a,u:coeff(0),b:coeff(1)};
}
module.exports = { propose, ratios, stripLine };

if (require.main === module) {
  if(process.argv.includes('--continue-endpoints')) {
    verifyEvenEndpoint();
    continueEndpoint(false);
    continueEndpoint(true);
  }
  if(process.argv.includes('--even-endpoint')) verifyEvenEndpoint();
  if(process.argv.includes('--odd-endpoint')) verifyOddEndpoint();
  if(process.argv.includes('--geometry')) verifyJoinedTubes(true);
  if(process.argv.includes('--joined')) verifyJoinedTubes();
  if(process.argv.includes('--extended')) verifyExtendedTube();
  let gradient=0, curvature=-Infinity, value=-Infinity;
  for(let i=0;i<500;i++) {
    const mid=(i-249.5)*.000008, h=.000004000000001;
    const [point]=ratios(mid,mid,0), [cell]=ratios(mid-h,mid+h,.000008);
    const upperDerivative=j=>absMax(point[j])+h*absMax(cell[4+j-1]);
    gradient=Math.max(gradient,Math.hypot(upperDerivative(2),upperDerivative(3)));
    curvature=Math.max(curvature,Math.max(cell[8][1],cell[12][1])+absMax(cell[9]));
    value=Math.max(value,point[0][1]+h*absMax(point[1])+h*h*absMax(cell[4])/2);
  }
  assert(gradient<1e-8 && curvature<-.25);
  assert(value+1e-16+.5e-16/.25 < .08501224237);
  const normal=[];
  for(const side of [-1,1]) {
    let lo=Infinity, hi=-Infinity;
    for(let i=0;i<100;i++) {
      for(const r of ratios((i-50)*.00004-1e-16,(i-49)*.00004+1e-16,.000008,side)) {
        lo=Math.min(lo,r[1][0]); hi=Math.max(hi,r[1][1]);
      }
    }
    assert(side<0 ? lo>.0282 : hi<-.0403);
    normal.push([lo,hi]);
  }
  console.log({gradient,curvature,centerlineUpper:value,normal});
}
