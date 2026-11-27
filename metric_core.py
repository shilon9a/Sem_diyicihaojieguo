"""The existing SemAnCorr sAcc/Cont/Cov/GCS formulas in one array-based function.

p2p has one source index per target vertex. Labels must already use the same
semantic vocabulary; geometry and labels must refer to these exact vertex arrays.
"""
import numpy as np


def unique_edges(faces):
    faces = np.asarray(faces, dtype=np.int64)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    return np.unique(np.sort(edges, axis=1), axis=0)


def score_arrays(source_vertices, source_faces, source_labels,
                 target_vertices, target_faces, target_labels, p2p,
                 source_local_labels=None, target_local_labels=None):
    source_vertices = np.asarray(source_vertices, dtype=np.float64)
    target_vertices = np.asarray(target_vertices, dtype=np.float64)
    p2p = np.asarray(p2p)
    if p2p.shape != (len(target_vertices),) or p2p.dtype.kind not in 'iu':
        raise ValueError('p2p must contain one integer source index per target vertex')
    if not len(source_vertices) or not len(target_vertices):
        raise ValueError('Cannot score empty meshes')
    if p2p.min() < 0 or p2p.max() >= len(source_vertices):
        raise ValueError('p2p contains an out-of-range source index')
    source_labels, target_labels = np.asarray(source_labels), np.asarray(target_labels)
    if len(source_labels) != len(source_vertices) or len(target_labels) != len(target_vertices):
        raise ValueError('Labels must match the evaluated vertex arrays')
    source_edges, target_edges = unique_edges(source_faces), unique_edges(target_faces)
    if not len(source_edges) or not len(target_edges):
        raise ValueError('Continuity requires nonempty mesh edges')
    mean_source_edge = float(np.mean(np.linalg.norm(
        source_vertices[source_edges[:, 0]] - source_vertices[source_edges[:, 1]], axis=1)))
    distances = np.linalg.norm(source_vertices[p2p[target_edges[:, 0]]] -
                               source_vertices[p2p[target_edges[:, 1]]], axis=1)
    sacc = float(np.mean(target_labels == source_labels[p2p]))
    cont = float(np.mean(distances <= 2.0 * mean_source_edge))
    cov = float(len(np.unique(p2p)) / len(source_vertices))
    gcs = 2 * cont * cov / (cont + cov) if cont + cov > 0 else 0.0
    result = dict(sacc=sacc * 100, cont=cont, cov=cov, gcs=gcs,
                  n_v1=len(source_vertices), n_v2=len(target_vertices), n_edges2=len(target_edges))
    if source_local_labels is not None and target_local_labels is not None:
        result['sacc_legacy'] = float(np.mean(np.asarray(target_local_labels) ==
                                             np.asarray(source_local_labels)[p2p])) * 100
    return result
