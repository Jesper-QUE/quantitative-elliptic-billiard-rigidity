/* Full normal strip along the balanced branch. */
'use strict';
const assert=require('node:assert/strict');
const {ratios,stripLine}=require('./verify_valley.js');
const focus=[3.7581258369,3.7581258411];
const mag=v=>Math.max(-v[0],v[1]);
let loss=Infinity, boxes=0;
function check(lo,hi,line,radius,l,r,side) {
  const mid=(l+r)/2;
  const center=ratios(lo,hi,0,side,line,focus,mid,true,mid);
  const wide=ratios(lo,hi,radius,side,line,focus,r,true,l);
  let lower=Infinity;
  for(let j=0;j<2;j++) {
    const jet=wide[j], base=center[j][1];
    const error=(r-l)/2*mag(jet[4])+radius*(mag(jet[5])+mag(jet[6]));
    lower=Math.min(lower,(side<0?base[0]:-base[1])-error-1e-12);
  }
  if(lower>.005) {loss=Math.min(loss,lower); boxes++; return;}
  if(r-l>1/512 && r-l>2*(hi-lo)) {
    check(lo,hi,line,radius,l,mid,side);check(lo,hi,line,radius,mid,r,side);
  } else {
    assert(hi-lo>1/8192);
    const m=(lo+hi)/2;
    check(lo,m,line,radius,l,r,side);check(m,hi,line,radius,l,r,side);
  }
}
const step=1/64, radius=1/256;
const expanded=process.argv.includes('--expanded');
const shifts=expanded ? [-1/128,0,1/128] : [0];
const {neighborhood}=require('./verify_branch_shape.js');
let balancedBoxes=0;
function balanced(lo,hi,line,width) {
  const polynomial=[line.u,line.b].map(p=>[...p,0]);
  if(neighborhood(line.a,lo,hi,polynomial,width,0,focus,true).concave) {
    balancedBoxes++; return;
  }
  assert(hi-lo>1/8192,'balanced refinement exhausted');
  const m=(lo+hi)/2;
  balanced(lo,m,line,width); balanced(m,hi,line,width);
}
for(let k=0;k<34;k++) {
  const base=stripLine(k);
  for(const du of shifts) for(const db of shifts) {
    const line={a:base.a,u:base.u.slice(),b:base.b.slice()};
    line.u[0]+=du; line.b[0]+=db;
    // Overlap to absorb the rounding of translated intercepts.
    const width=expanded ? radius+1e-14 : radius;
    if(expanded) balanced(0,step,line,width);
    for(const side of [-1,1]) check(0,step,line,width,0,21/256,side);
  }
}
console.log({boxes,loss,balancedBoxes});
