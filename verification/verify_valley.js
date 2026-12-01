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
function ratios(lo,hi,radius,side=0) {
  const s=constant(interval(lo,hi)), eps=constant(side>0 ? interval(0,.0001) :
    side<0 ? interval(-.0001,0) : zero);
  (side ? eps : s)[1]=[1,1];
  function center(base,linear,quadratic,index) {
    const z=plus(C(base),product(s,plus(C(linear),scale(s,quadratic))));
    z[0]=add(z[0],interval(-radius,radius)); z[index]=[1,1];
    return z;
  }
  const a=plus(C(.264),s),u=center(.230134196,.098916,.1905,2);
  const b=center(.128166682,.507140,.1244,3), pi=C(Math.PI),v=plus(u,scale(pi,.25));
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
    const y=scale(sine(t[i]),3.75812584);
    denominator=plus(denominator,scale(product(w,root(plus(C(1),product(y,y)))),2));
  }
  const factor=reciprocal(denominator);
  if(!side) return [product(numerator,factor)];
  const pair=side>0 ? [partial[0],partial[2]] : [partial[1],partial[3]];
  return pair.filter((z,i)=>side>0 ? z[0][0]<=pair[1-i][0][1] :
    z[0][1]>=pair[1-i][0][0]).map(m=>
    product(plus(numerator,minus(scale(product(eps,m),2))),factor));
}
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
