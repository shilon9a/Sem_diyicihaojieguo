"""Verify terminal records and render the four-arm ablation report."""

import argparse
import csv
import json
from collections import Counter
from functools import lru_cache
from statistics import mean, median

import numpy as np

from run_ablation import ARCHIVE, HERE, LEVELS, PILOT, SCORES, archive_pairs
from metric_core import unique_edges
from solver import ARMS, face_double_areas


CONTRASTS = (
    ("B − A", "A", "B"),
    ("C − A", "A", "C"),
    ("D − B", "B", "D"),
    ("D − C", "C", "D"),
    ("D − A", "A", "D"),
)


def interval(records, matrix):
    """Paired bootstrap blocks are observations, with pairs weighted equally."""
    targets, groups = np.unique([row["target"] for row in records], return_inverse=True)
    block_sum = np.zeros((len(targets), matrix.shape[1]))
    np.add.at(block_sum, groups, matrix)
    n_pairs = np.bincount(groups)
    weights = np.random.default_rng(42).multinomial(len(targets), np.full(len(targets), 1 / len(targets)), 5000)
    replicates = (weights @ block_sum) / (weights @ n_pairs)[:, None]
    return np.quantile(replicates, (0.025, 0.975), axis=0)


@lru_cache(maxsize=28)
def evaluation_mesh(name):
    with np.load(ARCHIVE / "inputs" / (name + ".npz"), allow_pickle=False) as packet:
        vertices, mesh_vertices, faces, labels = (
            packet[key] for key in ("vertices", "mesh_vertices", "faces", "labels")
        )
    edges = unique_edges(faces)
    left, right = edges.T
    cutoff = 2 * np.linalg.norm(vertices[left] - vertices[right], axis=1).mean()
    supported_faces = faces[face_double_areas(mesh_vertices, faces) > 0]
    return vertices, labels, edges, supported_faces, cutoff


def verify_metrics(source, target, original, data, row):
    xs, source_labels, _, _, cutoff = evaluation_mesh(source)
    xt, ls, edges, faces, _ = evaluation_mesh(target)
    if original is not None:
        assert original[0] >= 0 and original[-1] < len(xt)
        selected = np.zeros(len(xt), dtype=bool)
        selected[original] = True
        surviving_faces = faces[selected[faces].all(axis=1)]
        assert np.array_equal(np.unique(surviving_faces), original)
        edges = np.searchsorted(original, unique_edges(surviving_faces))
        ls = ls[original]
    left, right = edges.T
    same = {}
    for arm in ARMS:
        map_ = data[arm]
        a, b = map_[left], map_[right]
        cont = np.mean(np.linalg.norm(xs[a] - xs[b], axis=1) <= cutoff)
        cov = len(np.unique(map_)) / len(xs)
        sacc = float(np.mean(source_labels[map_] == ls)) * 100
        gcs = 2 * cont * cov / (cont + cov)
        replay = (sacc, cont, cov, gcs)
        assert all(abs(got - row["rows"][arm][key]) <= 1e-12
                   for key, got in zip(SCORES, replay, strict=True)), (source, target, arm, row["level"])
        same[arm] = float(np.mean(a == b))
    return same


def read_rows(root, cohort, level, score_rows):
    rows, failed = [], []
    replays = 0
    for source, target in cohort:
        name = source + "__" + target
        stem = root / level / name
        record = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
        assert (record["source"], record["target"], record["level"]) == (source, target, level)
        if record["status"] != "ok":
            failed.append(record["error"])
            assert not any((level, source, target, arm) in score_rows for arm in ARMS)
            continue
        assert record.get("stock_verified", False) or record["native_replay"]
        replays += record["native_replay"]
        with np.load(stem.with_suffix(".npz"), allow_pickle=False) as data:
            assert len(data["fit_target"]) == len(data["fit_source"]) == record["fit_pairs"]
            pin, pinned = data["pinned_target"], data["pinned_source"]
            assert len(pin) == len(pinned) == record["pins"]
            original = None
            if level == "full":
                with np.load(ARCHIVE / "results" / ("P+A__" + name + ".npz"), allow_pickle=False) as ref:
                    assert np.array_equal(data["fit_target"], ref["fit_target"])
                    assert np.array_equal(data["fit_source"], ref["fit_source"])
                    assert (np.count_nonzero(data["A"] != ref["native"]) == 0) == record["native_replay"]
            else:
                original = data["target_original_vertex_ids"]
                assert len(original) == record["target_vertices"]
                assert np.all(np.diff(original) > 0)
            assert 2 <= record["fit_pairs"] <= 30 and record["k_init"] == record["fit_pairs"] // 2
            assert np.all((data["fit_target"] >= 0) & (data["fit_target"] < record["target_vertices"]))
            assert np.all((data["fit_source"] >= 0) & (data["fit_source"] < record["source_vertices"]))
            for arm in ARMS:
                for key in (arm, arm + "_before_smoothing"):
                    p2p = data[key]
                    assert p2p.shape == (record["target_vertices"],)
                    assert p2p.min() >= 0 and p2p.max() < record["source_vertices"]
                    assert np.array_equal(p2p[pin], pinned)
                table = score_rows[level, source, target, arm]
                assert all(float(table[key]) == record["rows"][arm][key] for key in (*SCORES, "solve_seconds"))
            record["same_vertex_cont"] = verify_metrics(source, target, original, data, record)
        rows.append(record)
    return rows, failed, replays


def compared_scores(records, a, b):
    matrix = np.asarray([[r["rows"][b][k] - r["rows"][a][k] for k in SCORES] for r in records])
    lows, highs = interval(records, matrix)
    values = zip(matrix.mean(0), lows, highs, strict=True)
    return " | ".join(f"{v:+.6f} [{lo:+.6f}, {hi:+.6f}]" for v, lo, hi in values)


def common_cohort_table(validated, titles):
    by_level = {
        level: {(r["source"], r["target"]): r for r in records}
        for level, (records, _, _) in validated.items()
    }
    common = sorted(set.intersection(*(set(pairs) for pairs in by_level.values())))
    if not common:
        raise ValueError("No pairs have valid outcomes at all three levels")
    table = ["| 观测 | 对照 | Δ sAcc（百分点） | Δ Cont | Δ Cov | Δ GCS |",
             "|---|---|---:|---:|---:|---:|"]
    mechanism = ["| 观测 | 对照 | Δ Cont | 同一模板顶点项 | 不同模板顶点项 |",
                 "|---|---|---:|---:|---:|"]
    for level, pairs in by_level.items():
        rows = [pairs[pair] for pair in common]
        for label, a, b in CONTRASTS:
            table.append(f"| {titles[level]} | {label} | {compared_scores(rows, a, b)} |")
            cont = mean(r["rows"][b]["cont"] - r["rows"][a]["cont"] for r in rows)
            same = mean(r["same_vertex_cont"][b] - r["same_vertex_cont"][a] for r in rows)
            mechanism.append(f"| {titles[level]} | {label} | {cont:+.6f} | {same:+.6f} | {cont - same:+.6f} |")
    return (
        "## 三档共用同一批配对时的差值",
        f"以下只使用三档均有效的 {len(common)} 对配对和 {len({target for _, target in common})} 个观测物体。"
        "配对集合固定后，可以比较裁剪前后同一模块的收益变化。",
        "\n".join(table),
        "## 原 Cont 差值的逐边分解",
        "沿用上表的固定配对集合。同点项计数观测邻边两端落到同一个模板顶点的比例。"
        "异点项计数两端落到不同模板顶点且距离通过原 Cont 阈值的比例。两项变化相加等于原 Cont 变化。",
        "\n".join(mechanism),
    )


def render(root, cohort):
    with (root / "pair_scores.csv").open(newline="", encoding="utf-8") as stream:
        raw = list(csv.DictReader(stream))
    indexed = {(r["level"], r["source"], r["target"], r["arm"]): r for r in raw}
    assert len(indexed) == len(raw)
    validated = {level: read_rows(root, cohort, level, indexed) for level in LEVELS}
    assert len(raw) == len(ARMS) * sum(len(rows) for rows, _, _ in validated.values())
    paragraphs = [
        "# SemAnCorr × Magnet · DINOv3 前置四组消融",
        "四组共享 ManifoldPlus 模板与观测网格、DINOv3 互近邻拟合点对、SigLIP2 区域、前向初始化、"
        "锚区内部固定点、50 个固定候选、五轮每次加 5 维和末尾十次原平滑。"
        "满 30 对时初始 (C) 为 15×15，少于 30 对则沿用原基线减小初始维度。"
        "双向组使用同一批 DINOv3 对应的反向索引，反向语义锚点从同一对齐的逆变换构造。",
        "| 组 | 双向一致性 | Dirichlet |\n|---|---|---|\n| A | 关 | 关 |\n"
        "| B | 开 | 关 |\n| C | 关 | 开 |\n| D | 开 | 开 |",
        "B 和 D 在升维重拟合时求解双向谱一致性的加权最小二乘，近邻也使用反向谱残差。"
        "C 和 D 每轮在当前点图上求解三维辅助坐标 Y，额外使用 Y 与候选顶点的坐标距离。"
        "实现使用 Magnet 式（4）和（7）的完整近邻项，联合空间等价于 (k+3)、(2k) 或 (2k+3) 维。"
        "谱耦合系数 0.1，双向项系数 1，六次解码中几何权重几何递增 0.1→1。"
        "辅助坐标的空间耦合系数取作者 0.1 版本 exact Dirichlet 预设在单位面积下的系数比 1000。"
        "[Magnet 原论文](https://igl.ethz.ch/projects/magnet2022smooth/3DV2022_robin_smoothCorres.pdf) · "
        "[补充材料](https://www.lix.polytechnique.fr/~maks/papers/SmoothCorres_3DV2022_sup_mat.pdf) · "
        "[作者代码](https://github.com/RobinMagnet/SmoothFunctionalMaps/tree/0.1)",
        "完整阶段后，沿观测最长坐标轴单侧裁剪，分别以保留 75%、50% 顶点为目标。"
        "仅重建观测侧谱基，复用可见点上缓存的 DINOv3 与 SigLIP2 特征，并重做 DINOv3 互近邻与语义对齐。"
        "该结果度量几何缺失下的求解表现。真实缺失观测重新渲染或重新提特征的影响不在这一控制变量内。"
        "完整网格的计分边集沿用归档，Dirichlet 刚度只在正面积面上组装。",
        "各表按配对等权。耗时为缓存网格、谱基、锚点、局部候选和稀疏分解后的每组求解中位数，"
        "包含近邻更新、需要时的辅助坐标求解及共有后处理。区间为观测物体分组重抽样 5,000 次的 95% 百分位区间。",
    ]
    titles = {"full": "完整形状", "crop75": "观测目标保留 75% 顶点", "crop50": "观测目标保留 50% 顶点"}
    for level, (records, failures, replays) in validated.items():
        assert records, f"No successful pairs for {level}"
        table = ["| 组 | sAcc (%) ↑ | Cont ↑ | Cov ↑ | GCS ↑ | 中位秒 ↓ |",
                 "|---|---:|---:|---:|---:|---:|"]
        for arm in ARMS:
            cells = [mean(row["rows"][arm][key] for row in records) for key in SCORES]
            cells.append(median(row["rows"][arm]["solve_seconds"] for row in records))
            table.append("| " + arm + " | " + " | ".join(f"{v:.6f}" for v in cells) + " |")
        line = (f"共同有效 **{len(records)}/{len(cohort)}** 对，观测物体 "
                f"{len({row['target'] for row in records})} 个。"
                f"平均保留顶点 {mean(row['target_vertices'] for row in records):.0f} 个，"
                f"平均保留表面积 {100 * mean(row['target_retained_area'] for row in records):.1f}%。")
        full_fit = sum(row["fit_pairs"] == 30 for row in records)
        line += f"其中 {full_fit} 对使用满 30 个 DINOv3 拟合点对。"
        if level == "full":
            line += (f"基础组有 {replays}/{len(records)} 对与历史归档逐点一致。"
                     "其余配对的 A 与同输入下的冻结原求解器逐点一致。")
        if failures:
            reasons = "、".join(f"{error} ×{count}" for error, count in Counter(failures).items())
            line += f"未通过计算的配对为四组统一排除（{reasons}）。"
        comparison = ["| 对照 | Δ sAcc（百分点） | Δ Cont | Δ Cov | Δ GCS |",
                      "|---|---:|---:|---:|---:|"]
        for label, a, b in CONTRASTS:
            comparison.append(f"| {label} | {compared_scores(records, a, b)} |")
        paragraphs.extend((f"## {titles[level]}", line, "\n".join(table), "\n".join(comparison)))
    paragraphs.extend(common_cohort_table(validated, titles))
    error_path = HERE / "faust" / "point_error.json"
    if error_path.is_file():
        errors = json.loads(error_path.read_text(encoding="utf-8"))
        table = ["| 观测 | A | B | C | D |", "|---|---:|---:|---:|---:|"]
        for level in LEVELS:
            values = [errors[level]["scores"][arm]["mean_percent_d"] for arm in ARMS]
            table.append("| " + titles[level] + " | " + " | ".join(f"{v:.4f}" for v in values) + " |")
        paragraphs.extend((
            "## 对应点误差",
            "PartNet-Mobility 跨实例配对提供部件标签。逐顶点真值误差使用 Magnet 发布的同拓扑 FAUST "
            "注册网格 tr_reg_000、tr_reg_024 单独复核。四组仍用各网格实际提取的 DINOv3 点对拟合。"
            "真值索引仅在评分时读取。下表为平均三维欧氏偏差，占完整模板包围盒对角线的百分比。",
            "\n".join(table),
        ))
    paragraphs.append("[逐对评分](pair_scores.csv) · [机器可读汇总](summary.json)")
    report = root / "REPORT.md"
    report.write_text("\n\n".join(paragraphs) + "\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    render(HERE / ("pilot" if args.pilot else "runs"), PILOT if args.pilot else archive_pairs())
