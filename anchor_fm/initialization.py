"""Spatially distributed sparse DINO mutual matches for the initial FM fit."""
from functools import lru_cache
from pathlib import Path
from scipy.spatial import cKDTree
import run_local as fm
from run_local import torch,np
from solver import zoomout

@lru_cache(maxsize=4)
def features(name):
    with np.load(fm.ARCHIVE/"inputs"/(name+".npz")) as file:
        raw=file["dino_features"]
    return torch.nn.functional.normalize(torch.as_tensor(raw,device="cuda",dtype=torch.float32),dim=1)

def sparse(pair,src,obs):
    with np.load(fm.ARCHIVE/"results"/("P+A__"+"__".join(pair)+".npz")) as packet:
        eligible=packet["fit_eligible"]
        rank=min(30,len(packet["fit_target"])//2)
    source,target=map(features,pair)
    values=[(chunk@source.T).max(1) for chunk in target[eligible].split(256)]
    match=torch.cat([v.indices for v in values]).cpu().numpy()
    confidence=torch.cat([v.values for v in values]).cpu().numpy()
    def centered(x):
        return (x-x.mean(0))/max(np.linalg.norm(np.ptp(x,axis=0)),1e-12)
    coords=np.column_stack((centered(obs.data.points)[eligible],centered(src.data.points)[match]))
    count=min(96,len(match))
    chosen=[]
    selected=np.zeros(len(match),dtype=bool)
    dist=np.full(len(match),np.inf)
    index=int(confidence.argmax())
    for _ in range(count):
        chosen.append(index)
        selected[index]=True
        dist=np.minimum(dist,((coords-coords[index])**2).sum(1))
        index=int(np.where(selected,-1,dist).argmax())
    source_vertices=cKDTree(src.data.vertices).query(src.data.points[match[chosen]])[1]
    target_vertices=cKDTree(obs.data.vertices).query(obs.data.points[eligible[chosen]])[1]
    return target_vertices,source_vertices,rank

def build(pair,gpu):
    # Keep the native branch identical to the region-only experiment.
    yield next(fm.build(pair,gpu))
    src,obs=[fm.shape(n,"full") for n in pair]
    fd,rd,rf=fm.anchors(pair,src,obs,gpu)
    with np.load(fm.FULL/"maps"/("__".join(pair)+".npz")) as z:
        ff=z["pinned_target"],z["pinned_source"]
    ft,fs,k=sparse(pair,src,obs)
    cached=Path(__file__).resolve().parent/"full_region_length_distributed"/("__".join(pair)+".npz")
    if cached.exists():
        with np.load(cached) as archive:
            stock=archive["region_length:P+A"]
        ds=(fm.fit_direction(obs,src,ft,fs,ff,k),fm.fit_direction(src,obs,fs,ft,rf,k))
    else:
        ds=(fm.Direction(obs,src,ft,fs,fd,ff,gpu,k),fm.Direction(src,obs,fs,ft,rd,rf,gpu,k))
        _,stock=zoomout(*ds,False,False,gpu)
        stock=stock.cpu().numpy()
    init=fm.initial_directions(ds,(fd,rd),None,gpu,False)
    for d,fit in zip(init,((ft,fs),(fs,ft))):
        d.sparse_seed=fit
    yield "P+A",init,stock
