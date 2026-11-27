"""Full-mesh 2×2 ablation of DINOv3 initialization and joint Magnet refinement."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
import csv
import io
import json
from statistics import mean, median
from time import perf_counter

from run_ablation import (
    ARCHIVE, HERE, PILOT, SCORES, archive_pairs, local_pair, np, packed_chamfer,
    prepare_anchors, score_arrays, shape, stock_forward, torch,
)
from report import evaluation_mesh, interval
from solver import Direction, zoomout

ROOT = HERE / "factorial"
METHODS = ("P", "P+A", "P+B", "P+A+B")
CONTRASTS = {
    "P+A − P": (-1, 1, 0, 0),
    "P+B − P": (-1, 0, 1, 0),
    "P+A+B − P+A": (0, -1, 0, 1),
    "P+A+B − P+B": (0, 0, -1, 1),
    "P+A+B − P": (-1, 0, 0, 1),
    "交互差": (1, -1, -1, 1),
}


def evaluate(pair, output, gpu):
    source, target = (shape(name, "full") for name in pair)
    x, y = source.data, target.data
    key = "__".join(pair)
    with np.load(ARCHIVE / "results" / f"P+A__{key}.npz", allow_pickle=False) as packet:
        dino_t, dino_s = packet["fit_target"], packet["fit_source"]
        archived_a = packet["native"]
    with np.load(ARCHIVE / "results" / f"P__{key}.npz", allow_pickle=False) as packet:
        archived_p = packet["native"]
    with redirect_stdout(io.StringIO()):
        fd, ff, rd, rf, alignment = prepare_anchors(source, target, gpu, output / "scratch")
    native_t, native_s = gpu.native_keypoints(
        *fd, y.v2s, y.region_labels, alignment[-1], n_per_anchor=10,
    )
    pins, pinned = ff
    arrays = dict(native_fit_target=native_t, native_fit_source=native_s,
                  dino_fit_target=dino_t, dino_fit_source=dino_s, pinned_target=pins, pinned_source=pinned)
    branches = []
    for fit_t, fit_s in ((native_t, native_s), (dino_t, dino_s)):
        forward = Direction(target, source, fit_t, fit_s, fd, ff, gpu)
        reverse = Direction(source, target, fit_s, fit_t, rd, rf, gpu)
        branches.append((forward, reverse))
    # Cache the factors once per mesh. Per-arm timings start with prepared inputs.
    source.dirichlet
    target.dirichlet
    scores, archived_mismatches = {}, {}
    order = np.roll(np.arange(len(METHODS)), sum(map(ord, key)) % len(METHODS))
    for index in order:
        arm = METHODS[index]
        has_a, has_b = index % 2, index >= 2
        forward, reverse = branches[has_a]
        torch.cuda.synchronize()
        start = perf_counter()
        post, pre = zoomout(forward, reverse, has_b, has_b, gpu)
        torch.cuda.synchronize()
        seconds = perf_counter() - start
        mapping = post.cpu().numpy()
        if not has_b:
            fit_t, fit_s = (dino_t, dino_s) if has_a else (native_t, native_s)
            with redirect_stdout(io.StringIO()):
                stock = stock_forward(source, target, fit_t, fit_s, alignment, gpu)
            if not np.array_equal(stock, mapping):
                raise ValueError(f"{arm} differs from same-input native solver")
            archived_mismatches[arm] = int(np.count_nonzero(mapping != (archived_a if has_a else archived_p)))
        score = score_arrays(x.vertices, x.faces, x.labels, y.vertices, y.faces, y.labels, mapping)
        arrays[arm] = mapping
        arrays[f"{arm}_before_smoothing"] = pre.cpu().numpy()
        scores[arm] = {k: score[k] for k in SCORES} | {"solve_seconds": seconds}

    previous = HERE / "runs" / "full" / f"{key}.npz"
    if previous.is_file():
        with np.load(previous, allow_pickle=False) as packet:
            archived_mismatches["P+A+B"] = int(np.count_nonzero(arrays["P+A+B"] != packet["D"]))
    path = output / "maps" / f"{key}.npz"
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    path.with_suffix(".tmp").replace(path)
    return dict(source=pair[0], target=pair[1], status="ok", scores=scores,
                native_fit=len(native_t), dino_fit=len(dino_t),
                fit_ranks=[len(branch[0].initial_c) for branch in branches],
                stock_verified=True, archived_mismatches=archived_mismatches)


def verify(rows, output):
    values = []
    for row in rows:
        source, target = row["source"], row["target"]
        key = f"{source}__{target}"
        x, ls, _, _, cutoff = evaluation_mesh(source)
        _, lt, edges, _, _ = evaluation_mesh(target)
        left, right = edges.T
        same = []
        with np.load(output / "maps" / f"{key}.npz", allow_pickle=False) as data:
            assert row["stock_verified"] and len(data["native_fit_target"]) == row["native_fit"]
            with np.load(ARCHIVE / "results" / f"P+A__{key}.npz", allow_pickle=False) as archive:
                for part in ("target", "source"):
                    assert np.array_equal(data[f"dino_fit_{part}"], archive[f"fit_{part}"])
            pin, pinned = data["pinned_target"], data["pinned_source"]
            for arm in METHODS:
                p = data[arm]
                assert len(p) == len(lt) and p.min() >= 0 and p.max() < len(x)
                assert np.array_equal(p[pin], pinned)
                assert np.array_equal(data[f"{arm}_before_smoothing"][pin], pinned)
                a, b = p[left], p[right]
                cont = np.mean(np.linalg.norm(x[a] - x[b], axis=1) <= cutoff)
                cov = len(np.unique(p)) / len(x)
                replay = (np.mean(ls[p] == lt) * 100, cont, cov, 2 * cont * cov / (cont + cov))
                assert all(abs(row["scores"][arm][k] - v) <= 1e-12
                           for k, v in zip(SCORES, replay, strict=True)), (key, arm)
                same.append(np.mean(a == b))
        values.append(same)
    return np.asarray(values)


def summarize(all_rows, same, output):
    rows = [row for row in all_rows if row["status"] == "ok"]
    data = np.asarray([[[r["scores"][a][k] for k in SCORES] for a in METHODS] for r in rows])
    means = {a: dict(zip(SCORES, values, strict=True)) for a, values in zip(METHODS, data.mean(0), strict=True)}
    times = {a: median(r["scores"][a]["solve_seconds"] for r in rows) for a in METHODS}
    contrasts = {}
    for label, weights in CONTRASTS.items():
        deltas = np.einsum("pam,a->pm", data, weights)
        lo, hi = interval(rows, deltas)
        result = {k: dict(delta=float(v), ci95=[float(a), float(b)])
                  for k, v, a, b in zip(SCORES, deltas.mean(0), lo, hi, strict=True)}
        same_delta = float((same @ weights).mean())
        result["cont"]["same_vertex"] = same_delta
        result["cont"]["distinct_vertices"] = result["cont"]["delta"] - same_delta
        contrasts[label] = result
    errors = Counter(r["error"] for r in all_rows if r["status"] == "failed")
    archive_exact = {
        a: sum(r["archived_mismatches"].get(a) == 0 for r in rows) for a in ("P", "P+A", "P+A+B")
    }
    summary = dict(planned=len(all_rows), common=len(rows), observed_objects=len({r["target"] for r in rows}),
                   means=means, median_solve_seconds=times, contrasts=contrasts, errors=dict(errors),
                   archive_exact=archive_exact, dino_full_30=sum(r["dino_fit"] == 30 for r in rows))
    local_pair.save_json(output / "summary.json", summary)
    for filename, fields, scored in (
        ("comparison.csv", ["method", "pairs", *SCORES, "median_solve_seconds"], [
            dict(method=a, pairs=len(rows), **means[a], median_solve_seconds=times[a]) for a in METHODS]),
        ("pair_scores.csv", ["source", "target", "method", *SCORES, "solve_seconds"], [
            dict(source=r["source"], target=r["target"], method=a, **r["scores"][a])
            for r in rows for a in METHODS]),
    ):
        with (output / filename).open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(scored)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    pairs = PILOT if args.pilot else archive_pairs()
    output = ROOT / ("pilot" if args.pilot else "full")
    for name in ("maps", "records", "scratch"):
        (output / name).mkdir(parents=True, exist_ok=True)
    local_pair.SNAPSHOT = ARCHIVE / "snapshot"
    gpu = local_pair.gpu_helpers()
    packed_chamfer.install(gpu)
    torch.cuda.set_per_process_memory_fraction(.68)
    rows = []
    for i, pair in enumerate(pairs, 1):
        name = "__".join(pair)
        path = output / "records" / f"{name}.json"
        record = json.loads(path.read_text(encoding="utf8")) if path.is_file() else None
        if not (record and record["status"] == "ok" and (output / "maps" / f"{name}.npz").is_file()):
            try:
                record = evaluate(pair, output, gpu)
            except Exception as exc:
                if args.pilot:
                    raise
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                record = dict(source=pair[0], target=pair[1], status="failed", error=repr(exc))
                print(f"{i}/{len(pairs)} {name} {record['error']}", flush=True)
            local_pair.save_json(path, record)
        rows.append(record)
        if args.pilot or i % 25 == 0 or i == len(pairs):
            print(f"{i}/{len(pairs)} processed; {sum(r['status'] == 'ok' for r in rows)} common", flush=True)
    valid = [row for row in rows if row["status"] == "ok"]
    same = verify(valid, output)
    print(json.dumps(summarize(rows, same, output), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
