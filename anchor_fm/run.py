"""Region interior reliability in the bidirectional FM trajectory."""
import argparse
import copy
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"local_fm"))
import run_local as fm
from run_local import np,torch
from functools import lru_cache
from scipy.spatial import cKDTree

@lru_cache(maxsize=96)
def region_tree(shape,region):
    data=shape.data
    indices=np.flatnonzero(data.region_labels[data.v2s]==region)
    return indices,cKDTree(data.mesh_vertices[indices])

def local_candidates(d,original,seed_regions=None):
    target=d.codomain.data
    regions=target.region_labels[target.v2s]
    assigned=np.full(len(d.initial),-1)
    assigned[original.pin.cpu().numpy()]=regions[original.pinned.cpu().numpy()]
    if seed_regions is not None:
        mask=seed_regions>=0
        assigned[mask]=seed_regions[mask]
    assigned=assigned[d.free.cpu().numpy()]
    groups=[(r,np.flatnonzero(assigned==r)) for r in np.unique(assigned)]
    def nearest(points):
        ids=np.empty((len(points),50),dtype=np.int64)
        for region,selection in groups:
            if region==-1:
                ids[selection]=fm.geometry_tree(d.codomain).query(points[selection],k=50,workers=1)[1]
            else:
                pool,tree=region_tree(d.codomain,int(region))
                k=min(len(pool),50)
                near=pool[tree.query(points[selection],k=k,workers=1)[1]].reshape(len(selection),k)
                ids[selection]=np.pad(near,((0,0),(0,50-k)),mode="edge")
        return ids
    return nearest

def initialize_regions(d,reverse,fit,gpu):
    dom=d.domain.data
    cod=d.codomain.data
    left=dom.region_labels[dom.v2s]
    right=cod.region_labels[cod.v2s]
    a,b=fit
    assigned=np.full(len(left),-1)
    initial=d.initial.cpu().numpy().copy()
    k=len(d.initial_c)
    phi=d.domain.phi[:,:k]
    psi=d.codomain.phi[:,:k]
    q=torch.cat((phi@d.initial_c,phi*d.initial_ratio**.5),1)
    c=torch.cat((psi,(psi@reverse.initial_c)*d.initial_ratio**.5),1)
    for region in np.unique(left[a]):
        hits=right[b[left[a]==region]]
        values,counts=np.unique(hits,return_counts=True)
        idx=counts.argmax()
        if counts[idx]<3 or counts[idx]<.7*len(hits):
            continue
        target=values[idx]
        assigned[left==region]=target
        vertices=np.flatnonzero((left==region)&(right[initial]!=target))
        if len(vertices):
            pool=np.flatnonzero(right==target)
            ids=gpu.nearest(q[vertices],c[pool]).ravel().cpu().numpy()
            initial[vertices]=pool[ids]
    d.initial=torch.as_tensor(initial,device=d.initial.device)
    return assigned,right

def fixed_mask(d,reverse_initial,mode):
    ids=d.pin
    if mode=="fixed":
        return torch.ones_like(ids,dtype=torch.bool)
    back=reverse_initial[d.pinned]
    if mode=="mutual":
        return back==ids
    i,j=fm.graph_edges(d.domain)
    x=d.domain.data.mesh_vertices
    edges=np.linalg.norm(x[i]-x[j],axis=1)
    radius=np.median(edges[edges>0])
    return (d.domain.xyz[ids]-d.domain.xyz[back]).norm(dim=1)<=radius

def run(pair,names,gpu,out,distributed=False):
    record={}
    maps={}
    tx,ls,_,_,cut=fm.evaluation_mesh(pair[0])
    _,lt,edges,_,_=fm.evaluation_mesh(pair[1])
    if distributed:
        from initialization import build
    else:
        build=fm.build
    for arm,base,extra in build(pair,gpu):
        for name in names:
            ds=[copy.copy(d) for d in base]
            fits=[]
            for i,d in enumerate(ds):
                # Existing dense semantic seed provides the fallback orientation
                # on collapsed edges. Sparse DINO matches only initialize C.
                fits.append((d.pin.cpu().numpy(),d.pinned.cpu().numpy()) if len(d.pin) else
                    (np.arange(len(d.initial)),d.initial.cpu().numpy()))
                keep=fixed_mask(d,base[1-i].initial,{"region":"local","region_length":"local","region_040":"local","region_seed":"local","region_mutual":"mutual"}.get(name,name))
                assignment=None
                if name=="region_seed":
                    fit=d.sparse_seed if hasattr(d,"sparse_seed") else extra[i]
                    assignment,right=initialize_regions(d,base[1-i],fit,gpu)
                    target=assignment[d.pin.cpu().numpy()]
                    keep &= torch.as_tensor((target<0)|(target==right[d.pinned.cpu().numpy()]),device=keep.device)
                d.pin,d.pinned=d.pin[keep],d.pinned[keep]
                d.free=torch.ones_like(d.initial,dtype=torch.bool)
                d.free[d.pin]=False
                if name.startswith("region"):
                    d.candidate_ids=local_candidates(d,base[i],assignment)
            key=name+":"+arm+"+B"
            p=fm.solve(ds,fits,name,gpu)
            d=base[0]
            idx=d.pin.cpu().numpy()
            wrong=ls[d.pinned.cpu().numpy()]!=lt[idx]
            record[key]=dict(scores=fm.score(p,tx,ls,lt,edges,cut)[0].tolist(),
                total=len(p),old_pins=len(idx),retained=len(ds[0].pin),
                old_pin_errors=int(wrong.sum()),retained_errors=int((ls[ds[0].pinned.cpu().numpy()]!=lt[ds[0].pin.cpu().numpy()]).sum()))
            maps[key]=p
            if distributed and arm=="P+A":
                stock_key=name+":P+A"
                maps[stock_key]=extra
                record[stock_key]=dict(scores=fm.score(extra,tx,ls,lt,edges,cut)[0].tolist())
    stem="__".join(pair)
    np.savez_compressed(out/(stem+".npz"),**maps)
    tmp=out/(stem+".tmp")
    tmp.write_text(json.dumps(record),encoding="utf8")
    tmp.replace(out/(stem+".json"))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("split",choices=("dev","cal","full"))
    ap.add_argument("names",nargs="+",choices=("fixed","mutual","local","region","region_length","region_mutual","region_seed","region_040"))
    ap.add_argument("--distributed",action="store_true")
    args=ap.parse_args()
    fm.limit_resources()
    fm.local_pair.SNAPSHOT=fm.ARCHIVE/"snapshot"
    gpu=fm.local_pair.gpu_helpers()
    torch.cuda.set_per_process_memory_fraction(.64)
    fm.packed_chamfer.install(gpu)
    for name in args.names:
        fm.SETTINGS[name]=(30,10,0,1e4)
        fm.HUBER[name]=1.
        fm.REST[name]={"region_length":.5,"region_seed":.5,"region_040":.4}.get(name,.22)
    ref=fm.cohort()
    pairs={"dev":fm.development,"cal":fm.calibration,"full":sorted}[args.split](ref)
    out=HERE/(args.split+"_"+"_".join(args.names)+("_distributed" if args.distributed else ""))
    out.mkdir(exist_ok=True)
    for k,pair in enumerate(pairs,1):
        key="__".join(pair)
        output=out/(key+".json")
        if args.split=="full" and len(args.names)==1 and args.distributed and not output.exists():
            mode=args.names[0]
            group="region_seed" if mode=="region_seed" else "region_region_length"
            for split in ("dev","cal"):
                cached=HERE/(split+"_"+group+"_distributed")/(key+".json")
                if cached.exists():
                    data=json.loads(cached.read_text())
                    entries={k:v for k,v in data.items() if k.startswith(mode+":")}
                    if not entries:continue
                    with np.load(cached.with_suffix(".npz")) as archive:
                        np.savez_compressed(output.with_suffix(".npz"),**{k:archive[k] for k in entries})
                    output.write_text(json.dumps(entries))
                    break
        if not output.exists():
            run(pair,args.names,gpu,out,args.distributed)
        if k%10==0: print(k,len(pairs),flush=True)
    rows=[json.loads((out/("__".join(p)+".json")).read_text()) for p in pairs]
    for key in rows[0]:
        print(key,np.mean([r[key]["scores"] for r in rows],0),flush=True)
if __name__=="__main__":
    with torch.no_grad(): main()
