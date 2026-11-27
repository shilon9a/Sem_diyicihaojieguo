"""Shared inference helpers for the local and region-anchored FM solvers."""

import copy
import csv
import hashlib
from functools import lru_cache
from types import SimpleNamespace

import psutil

from report import evaluation_mesh
from run_ablation import ARCHIVE, HERE, SCORES, local_pair, np, torch
from solver import Shape


FULL = HERE / "factorial" / "full"
METHODS = ("P", "P+A", "P+B", "P+A+B")
DEV_CLASSES = ("Bottle", "Eyeglasses", "Stapler")


def limit_resources():
    """Leave the interactive desktop and the foreground apps CPU time."""
    process = psutil.Process()
    process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    process.cpu_affinity(process.cpu_affinity()[-1:])
    torch.set_num_threads(1)


@lru_cache(maxsize=6)
def shape(name, level):
    assert level == "full"
    with np.load(ARCHIVE / "inputs" / f"{name}.npz", allow_pickle=False) as archive:
        data = SimpleNamespace(**{k: archive[k] for k in (*local_pair.FIELDS, "labels")})
    return Shape(data, local_pair.gpu_helpers())


def cohort():
    with (FULL.parent / "full_no_tail" / "pair_scores.csv").open(encoding="utf8", newline="") as f:
        pairs = {}
        for row in csv.DictReader(f):
            key = row["source"], row["target"]
            pairs.setdefault(key, {})[row["method"]] = {k: float(row[k]) for k in SCORES}
    assert len(pairs) == 500 and all(set(row) == set(METHODS) for row in pairs.values())
    return pairs


def group(pair):
    source, target = (name.split("_", 1)[0] for name in pair)
    assert source == target
    return target


def development(pairs):
    def order(pair):
        return hashlib.sha256(("semancorr-b-v1/" + "__".join(pair)).encode("ascii")).digest()
    return sorted(pair for name in DEV_CLASSES
                  for pair in sorted((p for p in pairs if group(p) == name), key=order)[:8])


def initial_directions(ds, dense, weight, gpu, fixed_candidates=True):
    result=[]
    for i,original in enumerate(ds):
        d=copy.copy(original)
        k=len(d.initial_c)
        phi,psi=d.domain.phi[:,:k], d.codomain.phi[:,:k]
        predicted=phi@d.initial_c
        back_predicted=psi@ds[1-i].initial_c
        ratio = weight
        if weight is None:
            if len(d.pin):
                area=d.domain.area[d.pin]
                fwd=(area*(predicted[d.pin]-psi[d.pinned]).square().sum(1)).sum()
                back=(area*(back_predicted[d.pinned]-phi[d.pin]).square().sum(1)).sum()
                # A relative numerical floor handles exact fits in either direction.
                eps=torch.finfo(phi.dtype).eps*torch.maximum(fwd,back).clamp_min(1.)
                ratio=float((fwd+eps)/(back+eps))
            else:
                ratio=1.
        d.initial_ratio=ratio
        query=torch.cat((predicted, ratio**.5*phi),1)
        candidate=torch.cat((psi, ratio**.5*back_predicted),1)
        d.initial=gpu.nearest(query,candidate).ravel()
        ix,jx=dense[i]
        d.initial[ix]=torch.as_tensor(jx,device=query.device,dtype=torch.long)
        d.initial[d.pin]=d.pinned
        if fixed_candidates:
            d.ids=gpu.nearest(d.codomain.xyz[d.initial[d.free]],d.codomain.xyz,k=50)
        result.append(d)
    return result


def weighted_map(d, mapping, reverse, rank, weight):
    phi, psi = d.domain.phi[:, :rank], d.codomain.phi[:, :rank]
    a = phi.T * d.domain.area
    back = phi[reverse]
    b = back.T * d.codomain.area
    return torch.linalg.solve(.1 * (a @ phi) + weight * (b @ back),
                              .1 * (a @ psi[mapping]) + weight * (b @ psi))


def weighted_nn(d, c, rev, y, spatial, weight):
    rank = len(c)
    phi, psi = d.domain.phi[d.free, :rank], d.codomain.phi[:, :rank]
    distances = .1 * (psi[d.ids] - (phi @ c)[:, None]).square().sum(-1)
    distances += weight * ((psi @ rev)[d.ids] - phi[:, None]).square().sum(-1)
    distances += spatial * (d.codomain.xyz[d.ids] - y[d.free, None]).square().sum(-1)
    result = d.initial.clone()
    result[d.free] = d.ids.gather(1, distances.argmin(1,keepdim=True)).ravel()
    return result


def score(mapping, template, source_labels, target_labels, edge, cutoff):
    assert len(mapping) == len(target_labels) and mapping.min() >= 0 and mapping.max() < len(template)
    left, right = mapping[edge].T
    continuous = np.linalg.norm(template[left] - template[right], axis=1) <= cutoff
    cov = len(np.unique(mapping)) / len(template)
    cont = continuous.mean()
    sacc = (source_labels[mapping] == target_labels).mean() * 100
    return np.array([sacc, cont, cov, 2 * cont * cov / (cont + cov)]), int((left == right).sum())
