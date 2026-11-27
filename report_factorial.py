"""Write the paired factorial report and re-score saved pre-smoothing maps."""

import argparse
import csv
import json

from run_factorial import CONTRASTS, METHODS, ROOT, SCORES, evaluation_mesh, interval, np


def describe(rows, values):
    low, high = interval(rows, values)
    return {k: dict(delta=float(d), ci95=[float(a), float(b)])
            for k, d, a, b in zip(SCORES, values.mean(0), low, high, strict=True)}


def score_pre_smoothing(folder, rows):
    before, same_vertex, edited_free = [], [], []
    for row in rows:
        source, target = row["source"], row["target"]
        x, ls, _, _, cutoff = evaluation_mesh(source)
        _, lt, edges, _, _ = evaluation_mesh(target)
        left, right = edges.T
        with np.load(folder / "maps" / f"{source}__{target}.npz", allow_pickle=False) as maps:
            metrics, same, edited = [], [], []
            pin = maps["pinned_target"]
            free = np.ones(len(lt), dtype=bool)
            free[pin] = False
            for arm in METHODS:
                p2p = maps[arm + "_before_smoothing"]
                assert len(p2p) == len(lt) and p2p.min() >= 0 and p2p.max() < len(x)
                assert np.array_equal(p2p[pin], maps["pinned_source"])
                u, v = p2p[left], p2p[right]
                cont = np.mean(np.linalg.norm(x[u] - x[v], axis=1) <= cutoff)
                cov = len(np.unique(p2p)) / len(x)
                metrics.append((np.mean(ls[p2p] == lt) * 100, cont, cov, 2 * cont * cov / (cont + cov)))
                same.append(np.mean(u == v))
                edited.append(np.count_nonzero((p2p != maps[arm]) & free) / max(free.sum(), 1))
        before.append(metrics)
        same_vertex.append(same)
        edited_free.append(edited)
    return np.asarray(before), np.asarray(same_vertex), np.asarray(edited_free)


def smoothing_report(folder, rows):
    before, _, _ = score_pre_smoothing(folder, rows)
    after = [[[row["scores"][arm][metric] for metric in SCORES] for arm in METHODS] for row in rows]
    delta = np.asarray(after) - before
    return dict(
        common=len(rows),
        before_means={a: dict(zip(SCORES, v, strict=True)) for a, v in zip(METHODS, before.mean(0), strict=True)},
        effects={a: describe(rows, delta[:, i]) for i, a in enumerate(METHODS)},
        b_smoothing_interaction={condition: describe(rows, delta[:, i + 2] - delta[:, i])
                                 for i, condition in enumerate(("native", "DINOv3"))},
    )


def write_without_tail(folder, summary, rows):
    """Use the stored terminal ZoomOut maps directly as outputs in every arm."""
    out = ROOT / "full_no_tail"
    base = json.loads((folder / "smoothing.json").read_text(encoding="utf8"))
    values, same_vertex, edited_free = score_pre_smoothing(folder, rows)
    means = {a: dict(zip(SCORES, v, strict=True)) for a, v in zip(METHODS, values.mean(0), strict=True)}
    assert len(rows) == base["current"]["common"]
    for arm in METHODS:
        assert all(abs(means[arm][k] - base["current"]["before_means"][arm][k]) < 1e-12 for k in SCORES)
    contrasts = {}
    for label, weights in CONTRASTS.items():
        result = describe(rows, np.einsum("pam,a->pm", values, weights))
        result["cont"]["same_vertex"] = float((same_vertex @ weights).mean())
        result["cont"]["distinct_vertices"] = result["cont"]["delta"] - result["cont"]["same_vertex"]
        contrasts[label] = result
    out.mkdir(exist_ok=True)
    result = dict(
        planned=summary["planned"], common=len(rows), observed_objects=summary["observed_objects"],
        tail_laplacian_smoothing=False, source_maps=str(folder / "maps"), means=means, contrasts=contrasts,
        errors=summary["errors"], dino_full_30=summary["dino_full_30"],
        paired_tail_effects=base["current"]["effects"],
        paired_b_tail_interaction=base["current"]["b_smoothing_interaction"],
        previous_dirichlet_tail_interaction=base["previous_dirichlet_ablation"]["dirichlet_smoothing_interaction"],
        mean_tail_edited_free_vertex_fraction=dict(zip(METHODS, edited_free.mean(0), strict=True)),
    )
    (out / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    for filename, fields, records in (
        ("comparison.csv", ["method", "pairs", *SCORES], [
            dict(method=a, pairs=len(rows), **means[a]) for a in METHODS]),
        ("pair_scores.csv", ["source", "target", "method", *SCORES], [
            dict(source=r["source"], target=r["target"], method=a, **dict(zip(SCORES, v, strict=True)))
            for r, pair in zip(rows, values, strict=True) for a, v in zip(METHODS, pair, strict=True)]),
    ):
        with (out / filename).open("w", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(records)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without-tail", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "full"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    records = [json.loads(p.read_text(encoding="utf8")) for p in sorted((folder / "records").glob("*.json"))]
    rows = [row for row in records if row["status"] == "ok"]
    assert summary["planned"] == len(records) == 507 and summary["common"] == len(rows)
    if args.without_tail:
        print(write_without_tail(folder, summary, rows), flush=True)
        return
    previous = json.loads((ROOT / "smoothing_previous.json").read_text(encoding="utf8"))
    smoothing = smoothing_report(folder, rows)
    (folder / "smoothing.json").write_text(json.dumps(
        dict(current=smoothing, previous_dirichlet_ablation=previous),
        ensure_ascii=False, indent=2,
    ) + "\n", encoding="utf8")
    means, contrasts = summary["means"], summary["contrasts"]

    def score_table(data, timing=False):
        head = "| 方法 | sAcc (%) ↑ | Cont ↑ | Cov ↑ | GCS ↑ |"
        rule = "|---|---:|---:|---:|---:|"
        if timing:
            head += " 中位秒 ↓ |"
            rule += "---:|"
        table = [head, rule]
        for method in METHODS:
            values = " | ".join(f"{data[method][m]:.6f}" for m in SCORES)
            row = f"| {method} | {values} |"
            if timing:
                row += f" {summary['median_solve_seconds'][method]:.6f} |"
            table.append(row)
        return "\n".join(table)

    def format_delta(row):
        lo, hi = row["ci95"]
        return f"{row['delta']:+.6f} [{lo:+.6f}, {hi:+.6f}]"

    contrast_table = ["| 比较 | Δ sAcc（百分点） | Δ Cont | Δ Cov | Δ GCS |",
                      "|---|---:|---:|---:|---:|"]
    cont_table = ["| 比较 | Δ Cont | 同一模板顶点项 | 不同模板顶点项 |", "|---|---:|---:|---:|"]
    for label in CONTRASTS:
        row = contrasts[label]
        contrast_table.append(f"| {label} | " + " | ".join(format_delta(row[m]) for m in SCORES) + " |")
        cont = row["cont"]
        cont_table.append(f"| {label} | {cont['delta']:+.6f} | {cont['same_vertex']:+.6f} | {cont['distinct_vertices']:+.6f} |")
    smooth_effect = ["| 方法 | Δ sAcc（百分点） | Δ Cont | Δ Cov | Δ GCS |",
                     "|---|---:|---:|---:|---:|"]
    for method in METHODS:
        values = smoothing["effects"][method]
        smooth_effect.append(f"| {method} | " + " | ".join(format_delta(values[m]) for m in SCORES) + " |")
    interactions = smoothing["b_smoothing_interaction"]
    isolated = previous["dirichlet_smoothing_interaction"]
    weights = "谱耦合 0.1，反向谱一致性 1，空间耦合比 1000，几何权重在六次解码中由 0.1 几何递增至 1。"
    body = [
        "# SemAnCorr · DINOv3 与联合 Magnet 四组消融",
        "2026-11-25 · 本机 RTX 4060 · PartNet-Mobility 完整网格",
        "## 设置与主表",
        "P 使用 SemAnCorr + ManifoldPlus。A 仅替换初始稀疏拟合点对，采用冻结 DINOv3 互近邻。"
        "P 与 P+B 使用原生区域几何点对。B 在 ZoomOut 内同时启用双向谱一致性以及 Dirichlet 辅助坐标。"
        "四组共用语义对齐、稠密锚点和固定锚点。50 个候选按各自的初始映射构造，A 状态相同的两组共用候选。"
        "四组共享末尾 10 次拉普拉斯平滑。B 沿用上一轮 D 组的实现和参数。" + weights,
        f"507 对计划中，共有 {summary['common']} 对成功，覆盖 {summary['observed_objects']} 个观测物体。"
        f"DINOv3 有 {summary['dino_full_30']} 对使用满 30 个拟合点。"
        "每组中位求解时间从候选、初始点图和稀疏分解准备就绪后计时。四项原指标按配对等权。",
        score_table(means, timing=True),
        "## 配对效应",
        "方括号为按观测物体重抽样 5,000 次的 95% 百分位区间。交互差是有 A 时的 B 增益减去无 A 时的 B 增益。",
        "\n".join(contrast_table),
        "同点项计入两端落在同一模板顶点的观测边，异点项计入两端落在不同模板顶点且通过原阈值的观测边。"
        "下面两项相加为原 Cont 差值。",
        "\n".join(cont_table),
        "## 末尾平滑",
        "关闭末尾平滑时，直接用同一次求解保存的 ZoomOut 最后点图评分。下表使用与主表完全相同的成功配对。",
        score_table(smoothing["before_means"]),
        "下表为同组开启末尾平滑减去关闭的配对差值。",
        "\n".join(smooth_effect),
        "在本轮四组中，B 对末尾平滑 GCS 收益的交互差为 "
        f"{format_delta(interactions['native']['gcs'])}（原生点对）和 "
        f"{format_delta(interactions['DINOv3']['gcs'])}（DINOv3 点对）。"
        "上一轮单独开关 Dirichlet 的 500 对中，对应的 GCS 交互差为 "
        f"{format_delta(isolated['forward']['gcs'])}（单向）和 "
        f"{format_delta(isolated['bidirectional']['gcs'])}（双向）。"
        "Dirichlet 的辅助坐标参与每轮候选打分。末尾平滑在固定锚点下平均邻点落点，再到全模板做最近邻回写，可能改动局部候选搜索得到的落点。",
        "## 结果核验",
        "每个成功配对均从保存的四组点图和原始部件标签复算了四项指标。P、P+A 已与同输入下的冻结原求解器逐点核验。"
        f"与历史存档逐点相同的配对数为 P {summary['archive_exact']['P']}、P+A {summary['archive_exact']['P+A']}、"
        f"P+A+B 与上一轮 D {summary['archive_exact']['P+A+B']}。",
        "失败配对四组统一排除。"
        + " ".join(f"{reason} ×{count}" for reason, count in summary["errors"].items()),
        "[四组主表](comparison.csv) · [逐对评分](pair_scores.csv) · [配对汇总](summary.json) · [平滑对照](smoothing.json)",
    ]
    (folder / "REPORT.md").write_text("\n\n".join(body) + "\n", encoding="utf8")
    print(folder / "REPORT.md", flush=True)


if __name__ == "__main__":
    main()
