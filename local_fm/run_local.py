"""Local FM ablation; keep map estimation independent of evaluation."""
import argparse
import hashlib
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from functools import lru_cache
from types import SimpleNamespace
from scipy.sparse import diags,coo_matrix
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from fm_runtime import (FULL, cohort, development, evaluation_mesh, initial_directions,
                        limit_resources, score, shape, weighted_map, weighted_nn)
from run_ablation import ARCHIVE, local_pair, np, packed_chamfer, prepare_anchors, torch
from solver import Direction, GAMMAS


def anchors(pair,template,obs,gpu):
    folder=ROOT/"anchors"
    scratch=folder/"scratch"
    scratch.mkdir(parents=True,exist_ok=True)
    path=folder/("__".join(pair)+".npz")
    if not path.exists():
        with torch.enable_grad(),redirect_stdout(io.StringIO()):
            fd,_,rd,rf,_=prepare_anchors(template,obs,gpu,scratch)
        np.savez_compressed(path,fd0=fd[0],fd1=fd[1],rd0=rd[0],rd1=rd[1],rf0=rf[0],rf1=rf[1])
    with np.load(path) as z:
        return tuple((z[k+"0"],z[k+"1"]) for k in ("fd","rd","rf"))


def cont_bound(d, xyz, edges, cutoff,gpu):
    # Unavoidable failures are exactly those edges whose two candidate sets
    # have no pair of points within the official threshold. Edge choices here
    # can disagree at shared vertices, so this is only an upper bound.
    ids=d.initial[:,None].expand(-1,d.ids.shape[1]).clone()
    ids[d.free]=d.ids
    x=gpu.tensor(xyz)
    e=torch.as_tensor(edges,device=x.device)
    bad=((x[d.initial[e[:,0]]]-x[d.initial[e[:,1]]]).norm(dim=1)>cutoff)
    bad_edges=e[bad]
    impossible=(~d.free[bad_edges]).all(1)
    count=int(impossible.sum())
    for block in bad_edges[~impossible].split(64):
        if len(block):
            left,right=x[ids[block[:,0]]],x[ids[block[:,1]]]
            count+=int((torch.cdist(left,right).amin((1,2))>cutoff).sum())
    return 1-count/len(edges)


def build(pair,gpu,fixed_candidates=False):
    template,obs=[shape(n,"full") for n in pair]
    fd,rd,rf=anchors(pair,template,obs,gpu)
    with np.load(FULL/"maps"/("__".join(pair)+".npz")) as z:
        ff=z["pinned_target"],z["pinned_source"]
        for front,base in (("native","P"),("dino","P+A")):
            ft,fs=z[front+"_fit_target"],z[front+"_fit_source"]
            ds=(fit_direction(obs,template,ft,fs,ff),fit_direction(template,obs,fs,ft,rf))
            yield base,initial_directions(ds,(fd,rd),None,gpu,fixed_candidates),((ft,fs),(fs,ft))


def fit_direction(domain,codomain,points,targets,fixed,rank=None):
    # The bidirectional seed replaces the original single-direction global NN.
    # Only the original sparse fit and the frozen domain mask are needed here.
    if rank is None:
        rank=min(30,len(points)//2)
    assert 1<=rank and rank+25<=min(domain.phi.shape[1],codomain.phi.shape[1])
    transform=torch.linalg.pinv(domain.phi[points,:rank])@codomain.phi[targets,:rank]
    pin,pinned=(torch.as_tensor(x,device=domain.xyz.device,dtype=torch.long) for x in fixed)
    free=torch.ones(len(domain.xyz),device=domain.xyz.device,dtype=torch.bool)
    free[pin]=False
    return SimpleNamespace(domain=domain,codomain=codomain,initial_c=transform,pin=pin,pinned=pinned,free=free)


@lru_cache(maxsize=8)
def geometry_tree(codomain):
    return cKDTree(codomain.data.mesh_vertices)


@lru_cache(maxsize=8)
def graph_edges(domain):
    f=domain.data.faces
    edges=np.unique(np.sort(np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1),axis=0)
    return edges[edges[:,0]!=edges[:,1]].T


def weighted_graph(domain,weights):
    i,j=graph_edges(domain)
    n=len(domain.xyz)
    adj=coo_matrix((np.tile(weights,2),(np.r_[i,j],np.r_[j,i])),shape=(n,n)).tocsc()
    return diags(np.asarray(adj.sum(1)).ravel(),format="csc")-adj


@lru_cache(maxsize=8)
def graph_stiffness(domain):
    return weighted_graph(domain,np.ones(len(graph_edges(domain)[0])))


@lru_cache(maxsize=8)
def triangle_data(domain):
    f=domain.data.faces
    pts=domain.data.mesh_vertices[f]
    u,v=pts[:,1]-pts[:,0],pts[:,2]-pts[:,0]
    da=np.linalg.norm(np.cross(u,v),axis=1)
    valid=da>0
    f,u,v,da=f[valid],u[valid],v[valid],da[valid]
    uu=(u*u).sum(1); vv=(v*v).sum(1); uv=(u*v).sum(1)
    cot=np.column_stack((uv,uu-uv,vv-uv))/(2*da[:,None])
    i,j,k=f.T
    left=np.column_stack((j,k,i)).ravel(); right=np.column_stack((k,i,j)).ravel()
    return f,uu,vv,uv,da,cot,np.r_[left,right],np.r_[right,left]


def surface_huber(domain,mapped,delta):
    f,uu,vv,uv,da,cot,left,right=triangle_data(domain)
    p=mapped[f]
    a,b=p[:,1]-p[:,0],p[:,2]-p[:,0]
    # Orthonormal tangent frame avoids subtracting nearly equal gradient norms.
    first=a/np.sqrt(uu[:,None])
    second=(uu[:,None]*b-uv[:,None]*a)/(da*np.sqrt(uu))[:,None]
    stretch=np.sqrt((first*first+second*second).sum(1))
    weight=delta/np.maximum(stretch,delta)
    values=(weight[:,None]*cot).ravel()
    n=len(mapped)
    adj=coo_matrix((np.tile(values,2),(left,right)),shape=(n,n)).tocsc()
    return diags(np.asarray(adj.sum(1)).ravel(),format="csc")-adj


def landmark_similarity(domain_xyz,target_xyz,fit):
    source,target=domain_xyz[fit[0]],target_xyz[fit[1]]
    src=source-source.mean(0)
    dst=target-target.mean(0)
    u,s,vh=np.linalg.svd(src.T@dst)
    sign=np.array([1.,1.,np.linalg.det(u@vh)])
    scale=(s@sign)/max(float((src*src).sum()),1e-15)
    return (domain_xyz-source.mean(0))@((u*sign)@vh)*scale+target.mean(0)


class AttachedCoordinates:
    def __init__(self,d,fit,beta,reverse_weight,landmark_weight,name):
        points,targets=fit
        stiff,mass=d.domain.geometry
        self.huber=HUBER.get(name)
        self.surface_delta=SURFACE_HUBER.get(name)
        self.d=d
        if name.startswith("graph") or self.huber: stiff=graph_stiffness(d.domain)
        self.free=d.free.cpu().numpy()
        fixed=~self.free
        self.x=d.codomain.data.mesh_vertices
        self.m=beta*mass
        self.other=reverse_weight*d.codomain.geometry[1]
        # Each sparse correspondence gets an equal share of the landmark term.
        w=landmark_weight*mass.sum()/len(points)
        attached=np.bincount(points,minlength=len(mass))*w
        rhs=np.zeros((len(mass),3))
        np.add.at(rhs,points,w*self.x[targets])
        self.y=self.x[d.initial.cpu().numpy()].copy()
        self.diagonal=self.m+attached
        self.reference=None
        if name in REFERENCE:
            differential,attachment=REFERENCE[name]
            reference=landmark_similarity(d.domain.data.mesh_vertices,self.x,fit)
            self.diagonal+=attachment*mass
            self.reference=differential*reference
            rhs+=attachment*mass[:,None]*reference
        self.landmark_rhs=rhs[self.free].copy()
        self.rest_fraction=REST.get(name,0.)
        if self.rest_fraction:
            i,j=graph_edges(d.domain)
            source=d.domain.data.mesh_vertices
            fitted=landmark_similarity(source,self.x,fit)
            self.rest_fallback=fitted[i]-fitted[j]
            self.rest_length=np.linalg.norm(source[i]-source[j],axis=1)
            source_radius=np.linalg.norm(source-source.mean(0),axis=1).mean()
            target_radius=np.linalg.norm(self.x-self.x.mean(0),axis=1).mean()
            self.rest_length*=target_radius/max(source_radius,1e-12)
        if self.reference is not None:
            rhs+=stiff@self.reference
        if self.huber:
            left,right=graph_edges(d.codomain)
            lengths=np.linalg.norm(self.x[left]-self.x[right],axis=1)
            self.delta=self.huber*np.median(lengths[lengths>0])
        self.constant=rhs[self.free]-stiff[self.free][:,fixed]@self.y[fixed]
        self.matrix=(stiff+diags(self.diagonal,format="csc"))[self.free][:,self.free].tocsc()

    def solve(self,p,q,gpu):
        if self.free.any():
            mapped=self.x[p.cpu().numpy()]
            if self.huber or self.surface_delta:
                if self.surface_delta:
                    stiff=surface_huber(self.d.domain,mapped,self.surface_delta)
                else:
                    i,j=graph_edges(self.d.domain)
                    length=np.linalg.norm(mapped[i]-mapped[j],axis=1)
                    weight=self.delta/np.maximum(length,self.delta)
                    stiff=weighted_graph(self.d.domain,weight)
                fixed=~self.free
                self.constant=self.landmark_rhs-stiff[self.free][:,fixed]@self.y[fixed]
                if self.rest_fraction:
                    # Project the current edge differential to its rest length.
                    # At a collapsed edge use the previous continuous direction,
                    # then the sparse-fit similarity direction if both vanish.
                    diff=mapped[i]-mapped[j]
                    zero=length<1e-12
                    diff[zero]=self.y[i[zero]]-self.y[j[zero]]
                    zero=np.linalg.norm(diff,axis=1)<1e-12
                    diff[zero]=self.rest_fallback[zero]
                    factor=self.rest_fraction*weight*self.rest_length/np.maximum(np.linalg.norm(diff,axis=1),1e-12)
                    edge_rhs=factor[:,None]*diff
                    n=len(mapped)
                    for axis in range(3):
                        net=np.bincount(i,edge_rhs[:,axis],minlength=n)-np.bincount(j,edge_rhs[:,axis],minlength=n)
                        self.constant[:,axis]+=net[self.free]
                if self.reference is not None:
                    self.constant+=(stiff@self.reference)[self.free]
                self.matrix=(stiff+diags(self.diagonal,format="csc"))[self.free][:,self.free].tocsc()
            reverse=q.cpu().numpy()
            n=len(self.y)
            m=np.bincount(reverse,weights=self.other,minlength=n)[self.free]
            rhs=self.constant+self.m[self.free,None]*mapped[self.free]
            for j in range(3):
                rhs[:,j]+=np.bincount(reverse,weights=self.other*self.x[:,j],minlength=n)[self.free]
            system=self.matrix+diags(m,format="csc")
            self.y[self.free]=splu(system).solve(rhs)
            assert np.all(abs(system@self.y[self.free]-rhs)<=1e-8*(abs(system)@abs(self.y[self.free])+abs(rhs))+1e-12)
        return gpu.tensor(self.y)


# forward and reverse attachment, sparse attachment, terminal XYZ weight
SETTINGS={"local":(1000,10000,1000,1000),"diffuse":(100,100,100,10000),
          "harmonic":(10,10,100,10000),"moderate":(100,1000,100,3000),
          "surface":(100,100,1000,1e6),"surface_soft":(10,1,1000,1e6),
          "surface_near":(1000,100,1000,1e6),
          "graph":(100,100,1000,1e6),"graph_soft":(10,1,1000,1e6),
          "graph_near":(1000,100,1000,1e6),"graph_balanced":(100,100,1000,10000)}
SETTINGS.update({"soft_landmarks":(10,1,1,1e5),"soft_attachment":(1,.1,1,1e5),
                 "gentle":(10,1,10,1e4),"gentle_spectral":(10,1,1,3000)})
HUBER={"huber":1., "huber_fine":.1,"huber_weak":.1,"huber_tight":.01}
HUBER.update({"spread":1., "spread_spatial":1., "spread_reverse":1., "spread_wide":2.})
SETTINGS.update({"spread":(30,10,10,1e4),"spread_spatial":(30,1,10,5000),
                 "spread_reverse":(30,50,10,3e4),"spread_wide":(30,30,10,3e4)})
REST={"elastic_light":.25,"elastic_mid":.5,"elastic_strong":.8}
ELASTIC_GRID=tuple(REST)
REST["elastic_022"]=.22
for name in REST:
    HUBER[name]=HUBER["spread"]
    SETTINGS[name]=SETTINGS["spread"]
SURFACE_HUBER={"strain":1., "strain_soft":.25, "strain_small":.1,"strain_spectral":.25}
REFERENCE={"detail":(.15,0.),"detail_mid":(.4,0.),"reference":(.15,30.),"reference_soft":(.3,5.)}
for name in REFERENCE: SETTINGS[name]=(3,.5,1,1e5)
for name,detail,attachment in (("guided",.2,0.),("guided_mid",.5,0.),("guided_pose",.2,10.)):
    REFERENCE[name]=(detail,attachment)
    HUBER[name]=1.
    SETTINGS[name]=(30,1,10,3e4)
SETTINGS.update({"strain":(10,1,10,3e4),"strain_soft":(5,.5,3,3e4),
                 "strain_small":(5,.5,3,1e5),"strain_spectral":(5,.5,3,5000)})
SETTINGS.update({"huber":(30,1,10,1e5),"huber_fine":(30,1,10,1e5),
                 "huber_weak":(3,.1,1,1e5),"huber_tight":(3,.1,1,1e5)})


def solve(ds,fits,name,gpu):
    beta,back,landmark,spatial=SETTINGS[name]
    ys=[AttachedCoordinates(d,fit,beta,back,landmark,name) for d,fit in zip(ds,fits)]
    maps=[d.initial for d in ds]
    transforms=[d.initial_c for d in ds]
    for step,gamma in enumerate(GAMMAS):
        if step:
            rank=len(ds[0].initial_c)+step*5
            transforms=[weighted_map(d,maps[i],maps[1-i],rank,1.) for i,d in enumerate(ds)]
        updated=[]
        for i,d in enumerate(ds):
            y=ys[i].solve(maps[i],maps[1-i],gpu)
            points=ys[i].y[ys[i].free]
            ids=(d.candidate_ids(points) if hasattr(d,"candidate_ids") else
                 geometry_tree(d.codomain).query(points,k=50,workers=1)[1])
            d.ids=torch.as_tensor(ids,device=y.device)
            m=weighted_nn(d,transforms[i],transforms[1-i],y,gamma*spatial,1.)
            assert torch.equal(m[d.pin],d.pinned) and (m[d.free,None]==d.ids).any(1).all()
            updated.append(m)
        maps=updated
    return maps[0].cpu().numpy()

def calibration(pairs):
    # Sample by observation, stratified by category. Never use metric values.
    used={p[1] for p in development(pairs)}
    by_class={}
    for source,target in pairs:
        if target not in used:
            by_class.setdefault(target.split("_")[0],set()).add(target)
    def order(key):
        return hashlib.sha256(("semancorr-local-elastic/"+key).encode("utf8")).digest()
    selected=set()
    for objects in by_class.values():
        if len(objects)>1:
            selected.update(sorted(objects,key=order)[:max(1,round(len(objects)/5))])
    out=[]
    for target in sorted(selected):
        eligible=[p for p in pairs if p[1]==target]
        out.extend(sorted(eligible,key=lambda p:order("__".join(p)))[:3])
    return sorted(out)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("split",choices=("dev","cal","full"))
    ap.add_argument("names",nargs="+")
    args=ap.parse_args()
    limit_resources()
    local_pair.SNAPSHOT=ARCHIVE/"snapshot"
    gpu=local_pair.gpu_helpers()
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.64)
    packed_chamfer.install(gpu)
    ref=cohort()
    if args.split=="dev":
        pairs=development(ref)
    elif args.split=="cal":
        pairs=calibration(ref)
    else:
        pairs=sorted(ref,key=lambda pair:hashlib.sha256(
            ("local-fm-full-order/"+"__".join(pair)).encode("utf8")).digest())
    out=ROOT/(args.split+"_"+"_".join(args.names))
    out.mkdir(exist_ok=True)
    caches=[]
    if args.split=="full" and len(args.names)==1 and args.names[0] in ELASTIC_GRID:
        for split in ("dev","cal"):
            caches.append(ROOT/(split+"_"+"_".join(ELASTIC_GRID)))
    for index,pair in enumerate(pairs,1):
        key="__".join(pair)
        file=out/(key+".json")
        if not file.exists():
            for cache in caches:
                archived=cache/file.name
                if archived.exists():
                    labels=[args.names[0]+":"+arm for arm in ("P+B","P+A+B")]
                    record=json.loads(archived.read_text())
                    with np.load(archived.with_suffix(".npz")) as pack:
                        np.savez_compressed(file.with_suffix(".npz"),**{k:pack[k] for k in labels})
                    temp=file.with_suffix(".tmp")
                    temp.write_text(json.dumps({k:record[k] for k in labels}),encoding="utf8")
                    temp.replace(file)
                    break
        if not file.exists():
            rec,maps={},{}
            for base,ds,fits in build(pair,gpu,"bounds" in args.names):
                x,ls,_,_,cut=evaluation_mesh(pair[0])
                _,lt,edges,_,_=evaluation_mesh(pair[1])
                for name in args.names:
                    label=name+":"+base+"+B"
                    if name=="bounds":
                        rec[label]=cont_bound(ds[0],x,edges,cut,gpu)
                    else:
                        p=solve(ds,fits,name,gpu)
                        maps[label]=p
                        rec[label]=score(p,x,ls,lt,edges,cut)[0].tolist()
            if maps: np.savez_compressed(out/(key+".npz"),**maps)
            tmp=file.with_suffix(".tmp")
            tmp.write_text(json.dumps(rec),encoding="utf8")
            tmp.replace(file)
        if index%16==0 or index==len(pairs):
            print(index,len(pairs),flush=True)
    rows=[json.loads((out/("__".join(p)+".json")).read_text()) for p in pairs]
    for k in rows[0]: print(k,np.mean([r[k] for r in rows],axis=0),flush=True)


if __name__=="__main__":
    with torch.no_grad():
        main()
