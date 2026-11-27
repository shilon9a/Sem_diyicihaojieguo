"""Magnet Eq. (4), (7) and SemAnCorr's local, pinned ZoomOut schedule."""

from functools import cached_property
from types import SimpleNamespace

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import factorized
import torch


# Supplement §5: spectral coupling 0.1, spectral bijectivity 1.
COUPLE = 0.1
BIJECTIVE = 1.0
# Exact Dirichlet preset in the author's release 0.1, with unit-area meshes.
BETA = 1000.0
GAMMAS = np.geomspace(0.1, 1.0, 6)
ARMS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}


def face_double_areas(vertices, faces):
    triangles = vertices[faces]
    return np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                   triangles[:, 2] - triangles[:, 0]), axis=1)


def cotangent_operator(vertices, faces, fallback_mass=None):
    """Piecewise-linear FEM stiffness and lumped vertex areas on the input mesh."""
    triangles = vertices[faces]
    u, v = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    double_area = np.linalg.norm(np.cross(u, v), axis=1)
    if not np.isfinite(double_area).all():
        raise ValueError("Nonfinite triangle area")
    support = double_area > 0
    if not support.any():
        raise ValueError("No triangles with positive surface area")
    # A degenerate triangle has no two-dimensional surface support.
    faces, u, v, double_area = faces[support], u[support], v[support], double_area[support]
    i, j, k = faces.T
    cot = np.column_stack((
        np.sum(u * v, axis=1),
        np.sum(-u * (v - u), axis=1),
        np.sum(-v * (u - v), axis=1),
    )) / (2 * double_area[:, None])
    left, right = np.column_stack((j, k, i)).ravel(), np.column_stack((k, i, j)).ravel()
    values = cot.ravel()
    shape = (len(vertices), len(vertices))
    weight = coo_matrix((np.r_[values, values], (np.r_[left, right], np.r_[right, left])),
                        shape=shape).tocsr()
    mass = np.bincount(faces.ravel(), np.repeat(double_area / 6, 3), minlength=len(vertices))
    unsupported = mass == 0
    if unsupported.any() and fallback_mass is not None:
        # Keep the frozen vertex index with zero stiffness and its cached mass.
        mass[unsupported] = fallback_mass[unsupported]
    if not np.all(mass > 0):
        raise ValueError("Dirichlet operator requires positive vertex areas")
    return (diags(np.asarray(weight.sum(axis=1)).ravel()) - weight).tocsc(), mass


class Shape:
    def __init__(self, obj, gpu):
        self.data = obj
        self.xyz = gpu.tensor(obj.mesh_vertices)
        self.phi = gpu.tensor(obj.basis)
        self.area = gpu.tensor(obj.area)
        self.mesh = SimpleNamespace(vertices=obj.mesh_vertices, n_vertices=len(obj.mesh_vertices),
                                    triangles=obj.faces)

    @cached_property
    def geometry(self):
        return cotangent_operator(self.data.mesh_vertices, self.data.faces, self.data.area)

    @cached_property
    def dirichlet(self):
        stiffness, mass = self.geometry
        system = stiffness + BETA * diags(mass, format="csc")
        return system, abs(system), BETA * mass, factorized(system)

    @cached_property
    def adjacency(self):
        i, j, k = self.data.faces.T
        rows = np.concatenate((i, j, k, j, k, i))
        cols = np.concatenate((j, k, i, i, j, k))
        device = self.xyz.device
        ij = torch.as_tensor(np.stack((rows, cols)), device=device)
        weights = torch.ones(len(rows), device=device, dtype=self.xyz.dtype)
        n = len(self.xyz)
        adjacency = torch.sparse_coo_tensor(ij, weights, (n, n)).coalesce()
        return adjacency, torch.sparse.sum(adjacency, dim=1).to_dense()


def smooth_coordinates(domain, codomain, p2p, gpu):
    system, absolute_system, mass, solve = domain.dirichlet
    rhs = mass[:, None] * codomain.data.mesh_vertices[p2p.cpu().numpy()]
    y = solve(rhs)
    scale = absolute_system @ abs(y) + abs(rhs)
    if not np.isfinite(y).all() or np.any(abs(system @ y - rhs) > 1e-8 * scale + 1e-12):
        raise ValueError("Dirichlet coordinate solve failed its residual check")
    return gpu.tensor(y)


def functional_map(domain, codomain, p2p, reverse, rank):
    """Eq. (4) in the row-vector convention domain.phi @ C."""
    phi, psi = domain.phi[:, :rank], codomain.phi[:, :rank]
    weighted = phi.T * domain.area
    rhs = phi.T @ (domain.area[:, None] * psi[p2p])
    if reverse is None:
        return rhs
    rows = phi[reverse]
    weighted_reverse = rows.T * codomain.area
    normal = COUPLE * (weighted @ phi) + BIJECTIVE * (weighted_reverse @ rows)
    target = COUPLE * rhs + BIJECTIVE * (weighted_reverse @ psi)
    return torch.linalg.solve(normal, target)


class Direction:
    def __init__(self, domain, codomain, fit_domain, fit_codomain, dense, fixed, gpu, initial_rank=None):
        self.domain, self.codomain = domain, codomain
        self.pin, self.pinned = (torch.as_tensor(x, device=domain.xyz.device, dtype=torch.long) for x in fixed)
        rank = min(30, len(fit_domain) // 2) if initial_rank is None else initial_rank
        if rank < 1 or rank + 25 > min(domain.phi.shape[1], codomain.phi.shape[1]):
            raise ValueError(f"Unavailable ZoomOut ranks from k={rank}")
        self.initial_c = (torch.linalg.pinv(domain.phi[fit_domain, :rank])
                          @ codomain.phi[fit_codomain, :rank])
        self.initial = gpu.nearest(domain.phi[:, :rank] @ self.initial_c, codomain.phi[:, :rank]).ravel()
        self.initial[dense[0]] = torch.as_tensor(dense[1], device=domain.xyz.device, dtype=torch.long)
        self.initial[self.pin] = self.pinned
        free = torch.ones(len(self.initial), device=domain.xyz.device, dtype=torch.bool)
        free[self.pin] = False
        self.free = free
        self.ids = gpu.nearest(codomain.xyz[self.initial[free]], codomain.xyz, k=50)

    def update(self, transform, reverse_c, y, gamma):
        rank = len(transform)
        phi, psi = self.domain.phi[self.free, :rank], self.codomain.phi[:, :rank]
        primary = phi @ transform
        # Distances are summed by block, equivalent to weighted concatenation.
        # Adjusting the stack dimension does not alter the selected minimum.
        distance = (psi[self.ids] - primary[:, None, :]).square().sum(-1)
        if reverse_c is not None or y is not None:
            distance *= COUPLE
        if reverse_c is not None:
            reverse_embedding = psi @ reverse_c
            distance += BIJECTIVE * (reverse_embedding[self.ids] - phi[:, None, :]).square().sum(-1)
        if y is not None:
            distance += gamma * BETA * (self.codomain.xyz[self.ids] - y[self.free, None]).square().sum(-1)
        result = self.initial.clone()
        result[self.free] = self.ids.gather(1, distance.argmin(1, keepdim=True)).ravel()
        return result

    def postprocess(self, mapping, gpu):
        adj, degree = self.domain.adjacency
        pos = self.codomain.xyz[mapping]
        for _ in range(10):
            avg = torch.sparse.mm(adj, pos) / degree[:, None]
            pos[self.free] = avg[self.free]
            pos[self.pin] = self.codomain.xyz[self.pinned]
        result = mapping.clone()
        result[self.free] = gpu.nearest(pos[self.free], self.codomain.xyz).ravel()
        assert torch.equal(result[self.pin], self.pinned)
        return result


def zoomout(forward, reverse, bijective, smooth, gpu):
    directions = (forward, reverse) if bijective else (forward,)
    maps = [direction.initial for direction in directions]
    transforms = [direction.initial_c for direction in directions]
    for index, gamma in enumerate(GAMMAS):
        if index:
            rank = len(forward.initial_c) + index * 5
            transforms = [
                functional_map(direction.domain, direction.codomain, maps[i],
                               maps[1 - i] if bijective else None, rank)
                for i, direction in enumerate(directions)
            ]
        next_maps = []
        for i, direction in enumerate(directions):
            y = smooth_coordinates(direction.domain, direction.codomain, maps[i], gpu) if smooth else None
            next_maps.append(direction.update(transforms[i], transforms[1 - i] if bijective else None,
                                              y, gamma))
        maps = next_maps
    return forward.postprocess(maps[0], gpu), maps[0]
