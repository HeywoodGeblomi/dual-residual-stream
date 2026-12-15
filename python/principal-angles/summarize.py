import os
HERE = os.path.dirname(os.path.abspath(__file__))
import json, math
D=json.load(open(os.path.join(HERE, "raw.json"))); rows=D["rows"]
subs=["PCA k=1","PCA k=4","PCA k=16","NX diff-means"]
trs=list(dict.fromkeys(r["transform"] for r in rows))
kind={r["transform"]:r["kind"] for r in rows}
T=math.degrees(D["stable_threshold_rad"])
def fmt(x): return ("%.1e"%x) if x<1 else ("%.1f"%x)
L=[]
L.append("# Principal angles under dual-residual-stream frame changes\n")
L.append("Model SmolLM2-135M, float64, CPU, repo prompt (64 tokens) for PCA; own 61-token instruction+data prompt for the NX-style direction (20 instruction tokens, 41 data tokens). Layers (0-indexed outputs) %s. Seed 20261203. Every cell is the WORST of the 5 layers. Angles in degrees; Grassmann distance sqrt(sum theta^2) in radians. 'Stable' means max angle < %.1e deg (1e-6 rad).\n"%(D["layers"],T))
L.append("Columns: **covariant** = angles between M*U0 (original subspace pushed through the frame change; M=I when the change leaves the residual stream's frame alone) and the subspace recomputed from the transformed model's activations. **naive** = U0 vs recomputed with no mapping (do the raw coordinates stay put). **random ctrl** = random rotation of the same-dim subspace vs recomputed (max angle, should be ~90).\n")
L.append("| transform | kind | subspace | cov max | cov mean | cov Grassmann | naive max | random ctrl max | verdict |\n|---|---|---|---|---|---|---|---|---|")
for t in trs:
    for s in subs:
        rs=[r for r in rows if r["transform"]==t and r["subspace"]==s]
        cm=max(r["covariant"]["max_deg"] for r in rs); cmean=max(r["covariant"]["mean_deg"] for r in rs)
        cg=max(r["covariant"]["grassmann_rad"] for r in rs); nv=max(r["naive"]["max_deg"] for r in rs); rc=max(r["random_ctrl"]["max_deg"] for r in rs)
        ok=cm<T
        okn=nv<T
        if kind[t]=="control": v="floor"
        elif ok and okn: v="STABLE (frame untouched)"
        elif ok: v="STABLE covariantly; coordinates move"
        else: v="NOT stable"
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |"%(t,kind[t],s,fmt(cm),fmt(cmean),fmt(cg),fmt(nv),fmt(rc),v))
L.append("\n## Per layer: NX diff-means direction (covariant max angle, deg)\n")
L.append("| transform | "+" | ".join("L%d"%l for l in D["layers"])+" |\n|---|"+"---|"*len(D["layers"]))
for t in trs:
    L.append("| %s | "%t+" | ".join(fmt(next(r for r in rows if r["transform"]==t and r["subspace"]=="NX diff-means" and r["layer"]==l)["covariant"]["max_deg"]) for l in D["layers"])+" |")
L.append("\n## Per layer: PCA k=16 (covariant max angle, deg) and eigengap lambda_k/lambda_k+1\n")
L.append("| transform | "+" | ".join("L%d"%l for l in D["layers"])+" |\n|---|"+"---|"*len(D["layers"]))
for t in ["gauge R","gauge all","NOT gauge: cross-group head swap","post-hoc G in GL(d) on activations (not a symmetry; RMSNorm not rescaled)"]:
    L.append("| %s | "%t+" | ".join(fmt(next(r for r in rows if r["transform"]==t and r["subspace"]=="PCA k=16" and r["layer"]==l)["covariant"]["max_deg"]) for l in D["layers"])+" |")
L.append("| eigengap k=16 | "+" | ".join("%.3f"%next(r for r in rows if r["transform"]=="gauge R" and r["subspace"]=="PCA k=16" and r["layer"]==l)["eig_gap"] for l in D["layers"])+" |")
open(os.path.join(HERE, "TABLE.md"),"w").write("\n".join(L)+"\n")
print("\n".join(L[-12:]))
