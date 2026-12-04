"""Draw the branch profile and endpoint crossing for the certified focal band."""
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "code"))
from verify_endpoint_crossing import S, enc, gap

# Display the midpoint of a floating interval evaluation at Newton proposals.
# The sign and stationary-point proofs use the separate branch verifier.
script = """
const {propose,ratios}=require('./code/verify_valley.js');
const rows=[];
for(let i=0;i<=100;i++) {
  const a=.517714398435*i/100,[u,b]=propose(a);
  const [jet]=ratios(0,0,0,0,{a,u:[u,0,0],b:[b,0,0]});
  rows.push([a,(jet[0][0]+jet[0][1])/2]);
}
console.log(JSON.stringify(rows));
"""
rows = subprocess.check_output(["node","-e",script], cwd=root, text=True)
angles, heights = np.array(json.loads(rows)).T
displacements = np.linspace(-3,1,25)
gaps = []
for d in displacements:
    x = enc("3.75812584")+enc(str(d))*enc("1e-9")
    g = gap(x)
    gaps.append((g.lo+g.hi)/(2*S)*1e15)

plt.rcParams.update({"font.family":"serif","font.size":9,"pdf.fonttype":42})
fig, (branch, crossing) = plt.subplots(1,2,figsize=(8.2,2.9),layout="constrained")
blue, orange = "#264f70", "#a65728"
branch.plot(angles, (heights-heights[0])*1e10,color=blue,lw=1.8)
branch.scatter([0,angles[-1]],[0,(heights[-1]-heights[0])*1e10],s=17,color=blue)
branch.scatter([.265627],[-4.7362],s=15,color=orange,zorder=4)
branch.annotate("minimum",(.265627,-4.7362),xytext=(0,9),textcoords="offset points",ha="center")
branch.set(xlabel=r"Branch coordinate $a$",ylabel=r"$10^{10}[V(a)-V(0)]$",
           title=r"(a) Profile at $x_0=3.75812584$",xlim=(-.015,.535),ylim=(-5.1,.32))
crossing.axhline(0,color="#888888",lw=.8)
crossing.plot(displacements,gaps,color=blue,lw=1.8)
crossing.scatter([-2.3470334142,0],[0,2.886125724],color=[orange,blue],s=19,zorder=4)
crossing.annotate("equal heights",(-2.3470334142,0),xytext=(-8,12),
                  textcoords="offset points",ha="left")
crossing.set(xlabel=r"$10^9(x-x_0)$",ylabel=r"$10^{15}(C_{\rm odd}-C_{\rm axis,even})$",
             title="(b) Order of the two endpoints",xticks=[-3,-2,-1,0,1])
for ax in (branch,crossing):
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",alpha=.16)
fig.savefig(root/"figures"/"fig_branch.pdf",bbox_inches="tight")
