"""Local complete and controlled partial SemAnCorr × Magnet ablation."""

import argparse
import csv
from contextlib import redirect_stdout
from functools import lru_cache
import io
import json
import os
from pathlib import Path
from statistics import mean, median
import sys
from time import perf_counter
from types import SimpleNamespace

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh
from scipy.spatial import cKDTree
import torch

HERE = Path(__file__).resolve().parent
# Prepared meshes, upstream SemAnCorr snapshot, and baseline fit caches are runtime inputs.
ARCHIVE = Path(os.environ.get("SEMANCORR_ARCHIVE_DIR", HERE.parent / "semancorr_full_geometry_b"))
import local_pair
from metric_core import score_arrays
import packed_chamfer
from solver import ARMS, Direction, Shape, cotangent_operator, face_double_areas, zoomout


SCORES = ("sacc", "cont", "cov", "gcs")
LEVELS = ("full", "crop75", "crop50")
PILOT = [
    ("Bottle_4393", "Bottle_6209"),
    ("Eyeglasses_101861", "Eyeglasses_102578"),
    ("Stapler_103297", "Stapler_103305"),
]


def archive_pairs():
    path = ARCHIVE / "continuity_followup/binary_neighbor/pair_scores.csv"
    with path.open(newline="", encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    by_arm = {
        arm: {(r["source"], r["target"]) for r in rows if r["method"] == arm}
        for arm in ("P", "P+A", "P+B", "P+A+B")
    }
    cohort = by_arm["P+A"]
    assert len(cohort) == 507 and all(pairs == cohort for pairs in by_arm.values())
    return sorted(cohort)


@lru_cache(maxsize=12)
def full_object(name):
    path = ARCHIVE / "inputs" / (name + ".npz")
    with np.load(path, allow_pickle=False) as stream:
        return SimpleNamespace(**{key: stream[key] for key in (*local_pair.FIELDS, "labels", "dino_features")})


@lru_cache(maxsize=14)
def shape(name, level):
    obj = full_object(name) if level == "full" else crop(full_object(name), level)
    return Shape(obj, local_pair.gpu_helpers())


def crop(obj, level):
    """Keep a nested axis-aligned submesh and the already visible DINO tokens."""
    fraction = {"crop75": 0.75, "crop50": 0.5}[level]
    axis = np.ptp(obj.vertices, axis=0).argmax()
    order = np.argsort(obj.vertices[:, axis], kind="stable")
    selected = np.zeros(len(order), dtype=bool)
    selected[order[:round(fraction * len(order))]] = True
    faces = obj.faces[selected[obj.faces].all(1)]
    faces = faces[face_double_areas(obj.mesh_vertices, faces) > 0]
    vertices = np.unique(faces)
    if len(vertices) < 100:
        raise ValueError(f"Only {len(vertices)} non-isolated vertices remain")
    faces = np.searchsorted(vertices, faces)
    xyz = obj.mesh_vertices[vertices].copy()
    stiffness, mass = cotangent_operator(xyz, faces)
    total_area = mass.sum()
    xyz = (xyz - (mass @ xyz) / total_area) / np.sqrt(total_area)
    mass /= total_area
    inv_sqrt = 1 / np.sqrt(mass)
    inv = diags(inv_sqrt)
    laplace = (inv @ stiffness @ inv).tocsc()
    v0 = np.random.default_rng(42).standard_normal(len(vertices))
    _, basis = eigsh(laplace, k=50, sigma=-1e-6, which="LM", v0=v0, tol=1e-9)
    basis *= inv_sqrt[:, None]
    retained = np.zeros(len(order), dtype=bool)
    retained[vertices] = True
    sparse_vertices = cKDTree(obj.vertices).query(obj.points)[1]
    sparse_visible = retained[sparse_vertices]
    points = obj.points[sparse_visible]
    regions, compact = np.unique(obj.region_labels[sparse_visible], return_inverse=True)
    return SimpleNamespace(
        vertices=obj.vertices[vertices], mesh_vertices=xyz, faces=faces, basis=basis, area=mass,
        points=points, v2s=cKDTree(points).query(obj.vertices[vertices])[1],
        region_labels=compact, region_embeddings=obj.region_embeddings[regions],
        labels=obj.labels[vertices], dino_features=obj.dino_features[sparse_visible],
        original_vertex_ids=vertices, retained_area_fraction=float(total_area),
    )


def prepare_anchors(source, target, gpu, scratch):
    first, second = source.data, target.data
    np.random.seed(124)
    torch.manual_seed(124)
    alignment = gpu.anch.run_joint_alignment(
        first.points, second.points, first.region_labels, second.region_labels,
        first.region_embeddings, second.region_embeddings, str(scratch), num_anchors=3,
    )
    r1, r2, rot, trans, _, anchors = alignment
    _, c1, s1 = gpu.anch.normalize_points(first.points)
    _, c2, s2 = gpu.anch.normalize_points(second.points)
    args = (source.mesh.vertices, target.mesh.vertices, first.v2s, second.v2s,
            first.region_labels, second.region_labels)
    forward_dense = gpu.fm.get_anchor_correspondences(*args, anchors, r1, r2, rot, trans, c1, s1, c2, s2)
    forward_fixed = gpu.interiors(target.mesh, second.v2s, second.region_labels, anchors, *forward_dense)
    back_args = (args[1], args[0], args[3], args[2], args[5], args[4])
    reverse_anchors = [(b, a, confidence) for a, b, confidence in anchors]
    reverse_dense = gpu.fm.get_anchor_correspondences(
        *back_args, reverse_anchors, r2, r1, rot.T, -trans @ rot, c2, s2, c1, s1,
    )
    reverse_fixed = gpu.interiors(source.mesh, first.v2s, first.region_labels, reverse_anchors, *reverse_dense)
    if not (len(forward_dense[0]) and len(reverse_dense[0])):
        raise ValueError("Missing dense semantic-anchor correspondences")
    return forward_dense, forward_fixed, reverse_dense, reverse_fixed, alignment


def prepare(source, target, fit_t, fit_s, gpu, scratch):
    forward_dense, forward_fixed, reverse_dense, reverse_fixed, alignment = prepare_anchors(
        source, target, gpu, scratch,
    )
    forward = Direction(target, source, fit_t, fit_s, forward_dense, forward_fixed, gpu)
    reverse = Direction(source, target, fit_s, fit_t, reverse_dense, reverse_fixed, gpu)
    return forward, reverse, alignment


def stock_forward(source, target, fit_t, fit_s, alignment, gpu):
    first, second = source.data, target.data
    gpu.source = {"sparse_points": first.points}
    gpu.target = {"sparse_points": second.points}
    gpu.source_xyz_gpu = source.xyz
    gpu.fm._sparse_keypoints = lambda *args, **kwargs: (fit_t, fit_s)
    return gpu.gpu_fm(
        source.mesh, target.mesh, source.phi, target.phi, target.area,
        first.v2s, second.v2s, first.region_labels, second.region_labels, alignment,
    )


def evaluate(pair, level, output, gpu, verify_dino=False):
    source_name, target_name = pair
    source, target = shape(source_name, "full"), shape(target_name, level)
    reference = None
    if level == "full":
        path = ARCHIVE / "results" / ("P+A__" + "__".join(pair) + ".npz")
        with np.load(path, allow_pickle=False) as packet:
            native, fit_t, fit_s = (packet[key] for key in ("native", "fit_target", "fit_source"))
        reference = native
        if verify_dino:
            actual_t, actual_s, _, _ = local_pair.mutual_keypoints(gpu, source.data, target.data)
            assert np.array_equal(actual_t, fit_t) and np.array_equal(actual_s, fit_s), "DINO cache mismatch"
    else:
        fit_t, fit_s, _, _ = local_pair.mutual_keypoints(gpu, source.data, target.data)

    scratch = output / "scratch"
    scratch.mkdir(exist_ok=True)
    start = perf_counter()
    with redirect_stdout(io.StringIO()):
        forward, reverse, alignment = prepare(source, target, fit_t, fit_s, gpu, scratch)
    torch.cuda.synchronize()
    common_seconds = perf_counter() - start
    source.dirichlet
    target.dirichlet
    arrays = dict(fit_target=fit_t, fit_source=fit_s, pinned_target=forward.pin.cpu().numpy(),
                  pinned_source=forward.pinned.cpu().numpy(), initial=forward.initial.cpu().numpy())
    rows = {}
    archive_mismatch = None
    order = sorted(ARMS, key=lambda arm: (ord(arm) - 65 - sum(map(ord, "".join(pair)))) % len(ARMS))
    for arm in order:
        start = perf_counter()
        mapping, before_smoothing = zoomout(forward, reverse, *ARMS[arm], gpu)
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        result = mapping.cpu().numpy()
        arrays[arm] = result
        arrays[arm + "_before_smoothing"] = before_smoothing.cpu().numpy()
        a, b = source.data, target.data
        score = score_arrays(a.vertices, a.faces, a.labels, b.vertices, b.faces, b.labels, result)
        if arm == "A":
            with redirect_stdout(io.StringIO()):
                stock = stock_forward(source, target, fit_t, fit_s, alignment, gpu)
            mismatch = int(np.count_nonzero(result != stock))
            if mismatch:
                raise ValueError(f"Same-input stock replay mismatch at {mismatch}/{len(stock)} vertices")
            if reference is not None:
                archive_mismatch = int(np.count_nonzero(result != reference))
        rows[arm] = {**{k: score[k] for k in SCORES}, "solve_seconds": seconds}
    if level != "full":
        arrays["target_original_vertex_ids"] = target.data.original_vertex_ids
    result = dict(
        source=source_name, target=target_name, level=level, status="ok",
        fit_pairs=len(fit_t), k_init=len(forward.initial_c), pins=len(forward.pin),
        source_vertices=len(source.xyz), target_vertices=len(target.xyz),
        common_setup_seconds=common_seconds, stock_verified=True,
        native_replay=archive_mismatch == 0, archived_native_mismatches=archive_mismatch,
        target_retained_area=1.0 if level == "full" else target.data.retained_area_fraction,
        rows=rows,
    )
    stem = output / level / "__".join(pair)
    with stem.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    stem.with_suffix(".tmp").replace(stem.with_suffix(".npz"))
    return result


def summarize(output, levels, cohort):
    fields = ("level", "source", "target", "arm", "fit_pairs", "pins", "target_vertices",
              "target_retained_area", *SCORES, "solve_seconds")
    analyses = {}
    all_scores = []
    for level in levels:
        records = []
        for pair in cohort:
            path = (output / level / "__".join(pair)).with_suffix(".json")
            if path.exists():
                records.append(json.loads(path.read_text(encoding="utf8")))
        valid = [r for r in records if r["status"] == "ok"]
        if not valid:
            continue
        for record in valid:
            for arm, scores in record["rows"].items():
                all_scores.append({**{k: record[k] for k in fields[:3] + fields[4:8]}, "arm": arm, **scores})
        analyses[level] = dict(
            planned=len(cohort), attempted=len(records), valid=len(valid),
            failures=[record for record in records if record["status"] != "ok"],
            means={arm: {k: mean(r["rows"][arm][k] for r in valid) for k in SCORES} for arm in ARMS},
            median_solve_seconds={arm: median(r["rows"][arm]["solve_seconds"] for r in valid) for arm in ARMS},
            contrasts={
                label: {
                    k: dict(mean=mean(values), wins=sum(v > 1e-12 for v in values),
                            ties=sum(abs(v) <= 1e-12 for v in values), losses=sum(v < -1e-12 for v in values))
                    for k in SCORES
                    for values in [[r["rows"][right][k] - r["rows"][left][k] for r in valid]]
                }
                for label, left, right in (("B-A", "A", "B"), ("C-A", "A", "C"),
                                            ("D-B", "B", "D"), ("D-C", "C", "D"), ("D-A", "A", "D"))
            },
        )
    with (output / "pair_scores.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_scores)
    local_pair.save_json(output / "summary.json", analyses)
    return analyses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--level", choices=LEVELS, action="append")
    args = parser.parse_args()
    cohort = PILOT if args.pilot else archive_pairs()
    levels = args.level or LEVELS
    output = HERE / ("pilot" if args.pilot else "runs")
    local_pair.SNAPSHOT = ARCHIVE / "snapshot"
    gpu = local_pair.gpu_helpers()
    packed_chamfer.install(gpu)
    torch.cuda.set_per_process_memory_fraction(0.68)
    for level in levels:
        (output / level).mkdir(parents=True, exist_ok=True)
        for i, pair in enumerate(cohort, 1):
            row_path = (output / level / "__".join(pair)).with_suffix(".json")
            if row_path.exists():
                previous = json.loads(row_path.read_text(encoding="utf8"))
                verified = previous.get("stock_verified", False) or previous.get("native_replay", False)
                if previous["status"] == "ok" and verified and row_path.with_suffix(".npz").exists():
                    continue
            try:
                row = evaluate(pair, level, output, gpu, verify_dino=args.pilot)
            except Exception as error:
                row = dict(source=pair[0], target=pair[1], level=level, status="failed", error=repr(error))
                print(f"{level} {i}/{len(cohort)} {pair} {row['error']}", flush=True)
                if isinstance(error, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                if args.pilot:
                    raise
            local_pair.save_json(row_path, row)
            if args.pilot or i % 10 == 0 or i == len(cohort):
                print(f"{level} {i}/{len(cohort)} {pair} {row['status']}", flush=True)
                summarize(output, levels, cohort)
    result = summarize(output, levels, cohort)
    print(json.dumps({level: {"valid": row["valid"], "means": row["means"]}
                      for level, row in result.items()}), flush=True)


if __name__ == "__main__":
    main()
