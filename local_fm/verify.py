"""Re-evaluate terminal maps for a single frozen configuration."""
import csv
import html
import json
import sys
from functools import lru_cache
from run_local import ARCHIVE,FULL,ROOT,SETTINGS,HUBER,SURFACE_HUBER,REFERENCE,REST,calibration,cohort,development,limit_resources,np
from report import evaluation_mesh, interval
from run_ablation import score_arrays
from fm_runtime import DEV_CLASSES, group
from visual import examples

ARMS=("P","P+A","P+B","P+A+B")
KEYS=("sacc","cont","cov","gcs")


@lru_cache(maxsize=12)
def mesh(name):
    with np.load(ARCHIVE/"inputs"/(name+".npz")) as z:
        return tuple(z[k] for k in ("vertices","faces","labels"))


def conditions(means):
    return dict(a_over_p=int((means[1]>means[0]).sum()),b_over_p=int((means[2]>means[0]).sum()),
                ab_first=int((means[3]>means[:3].max(0)).sum()),
                ab_sacc_first=bool(means[3,0]>means[:3,0].max()),
                ab_all_at_least_p=bool((means[3]>=means[0]).all()))


def table(arr):
    rows=["| 方法 | sAcc（%）↑ | Cont ↑ | Cov ↑ | GCS ↑ |","|---|---:|---:|---:|---:|"]
    for label,row in zip(ARMS,arr):
        rows.append("| "+label+" | "+" | ".join(f"{v:.6f}" for v in row)+" |")
    return "\n".join(rows)


def main(name):
    limit_resources()
    ref=cohort()
    pairs=sorted(ref)
    folder=ROOT/("full_"+name)
    values=[]
    edge_changes=[]
    init_changes=[]
    with (folder/"pair_scores.csv").open("w",encoding="utf8",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(("source","target","method",*KEYS))
        for pair in pairs:
            key="__".join(pair)
            record=json.loads((folder/(key+".json")).read_text())
            s,t=map(mesh,pair)
            row=[]
            with np.load(folder/(key+".npz")) as exp,np.load(FULL/"maps"/(key+".npz")) as original:
                _,_,edges,_,_=evaluation_mesh(pair[1])
                coords,_,_,_,cut=evaluation_mesh(pair[0])
                states=[]
                predicted=[]
                for i,a in enumerate(ARMS):
                    p=original[a+"_before_smoothing"] if i<2 else exp[name+":"+a]
                    assert np.array_equal(p[original["pinned_target"]],original["pinned_source"])
                    official=score_arrays(*s,*t,p)
                    vec=[official[m] for m in KEYS]
                    expected=[ref[pair][a][m] for m in KEYS] if i<2 else record[name+":"+a]
                    np.testing.assert_allclose(vec,expected,atol=1e-12,rtol=0)
                    row.append(vec)
                    writer.writerow((*pair,a,*vec))
                    left,right=p[edges].T
                    gap=np.linalg.norm(coords[left]-coords[right],axis=1)
                    # Zero means same vertex id; duplicate XYZ vertices can be distinct.
                    states.append(np.where(left==right,0,np.where(gap<=cut,1,2)))
                    if i>=2:
                        predicted.append(s[2].ravel()[p])
                hist=np.bincount(3*states[1]+states[3],minlength=9).reshape(3,3)/len(edges)
                edge_changes.append(hist)
                correct_b,correct_ab=[labels==t[2].ravel() for labels in predicted]
                repaired=~correct_b & correct_ab
                broken=correct_b & ~correct_ab
                lost=(states[2]<2)&(states[3]==2)
                gained=(states[2]==2)&(states[3]<2)
                edge_has_repair=repaired[edges].any(1)
                init_changes.append([repaired.mean(),broken.mean(),lost.mean(),gained.mean(),
                                     np.mean(lost&edge_has_repair)])
            values.append(row)
    v=np.asarray(values)
    mm=v.mean(0)
    other=np.array([group(p) not in DEV_CLASSES for p in pairs])
    records=[{"target":p[1]} for p in pairs]
    obj=np.asarray([p[1] for p in pairs])
    deltas={}
    for i,j in ((0,1),(0,2),(0,3),(1,3),(2,3)):
        d=v[:,j]-v[:,i]
        lo,hi=interval(records,d)
        by_object=np.stack([d[obj==o].mean(0) for o in np.unique(obj)])
        deltas[ARMS[j]+" vs "+ARMS[i]]=dict(mean=d.mean(0).tolist(),low=lo.tolist(),high=hi.tolist(),
                                            objects_improved=(by_object>0).sum(0).tolist())
    gates=conditions(mm)
    result=dict(name=name,n=len(v),objects=len(set(obj)),means=mm.tolist(),gates=gates,
                held_n=int(other.sum()),held_means=v[other].mean(0).tolist(),effects=deltas,
                edge_transitions_a_to_ab=np.mean(edge_changes,axis=0).tolist())
    result["previous_means"]=np.mean([[[ref[p][a][m] for m in KEYS] for a in ARMS] for p in pairs],axis=0).tolist()
    changes=np.mean(init_changes,axis=0)
    result["adding_A_with_B"]=dict(zip(("wrong_to_correct","correct_to_wrong","edge_lost","edge_gained",
                                        "edge_lost_with_repaired_endpoint"),changes.tolist()))
    np.testing.assert_allclose([100*(changes[0]-changes[1]),changes[3]-changes[2]],mm[3,:2]-mm[2,:2],atol=1e-12)
    if name in REST:
        used={p[1] for p in development(ref)+calibration(ref)}
        independent=np.array([p[1] not in used for p in pairs])
        result["outside_selection_objects"]=dict(pairs=int(independent.sum()),objects=len(set(obj[independent])),means=v[independent].mean(0).tolist())
    if name=="elastic_022":
        result["coefficient_selection"]="Exploratory full-cohort selection. The 0 and 0.25 full-cohort means informed the common 0.22 coefficient. Subgroups and bootstrap intervals are descriptive."
    (folder/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    sections=["# SemAnCorr 的局部 FM 消融",f"本机 500 对，97 个观测对象。配置 `{name}`，正向附着、反向附着、稀疏附着及末轮空间距离系数依次为 {SETTINGS[name]}。P 使用 ManifoldPlus，四组均关闭末尾平滑。",table(mm),
              f"P+A 和 P+B 分别有 {gates['a_over_p']}/4、{gates['b_over_p']}/4 项超过 P。联合组有 {gates['ab_first']}/4 项严格最高。联合组减 P 的四项差值按表中顺序为 "+", ".join(f"{x:+.6f}" for x in mm[3]-mm[0])+"。",
              "## 开发类别以外的 327 对",table(v[other].mean(0)),
              "开发样本为原有三个类别各 8 对。保留原计划 507 对中的共同有效 500 对。已有基线和新输出全部按项目评分函数复算。各对等权，置信区间按观测物体分组重抽样 5000 次；见 summary.json。历史上多次使用该基准，本结果属于本机探索性实验。",
              "B 在同一个 ZoomOut 流程内更新双向 C 与双向 Y。初始 C 用原生或 DINOv3 拟合点；固定稠密语义锚点，稀疏点参与 Y 的空间附着。在每轮 Y 周围找 50 个空间邻点，再以双向谱块和 XYZ 块的一次加权最近邻更新点图。末轮前向结果直接计分。"]
    if name in HUBER:
        sections.append(f"Y 采用网格图 Huber 正则。每轮以当前点图在一条边上的落点距离 r 计算边权 min(1, δ/r)，δ 取模板正长度边的中位数乘 {HUBER[name]}。再解固定当前权重的图 Dirichlet 子问题。这是对 Magnet 平滑项的修改。")
    elif name in SURFACE_HUBER:
        sections.append(f"Y 采用曲面 Huber 正则。每个三角形先计算当前点图拉回坐标的面内梯度范数 g，对该面的余切刚度乘 min(1,δ/g)，δ 为 {SURFACE_HUBER[name]}，再解 Y。")
    if name in REFERENCE:
        sections.append(f"稀疏对应拟合一个正旋转的相似变换，将其微分坐标与位置分别以系数 {REFERENCE[name]} 纳入 Y 子问题。")
    if name in REST:
        sections.append(f"Y 的图能量还保留一部分原网格边长。每条边沿当前方向投到按两物体平均半径比缩放的原边长，以 {REST[name]} 加入线性子问题的右侧，其余比例保留向零差分的 Dirichlet 平滑。边的当前落点重合时沿上轮 Y 的边方向，两者均重合时沿稀疏相似变换的边方向。")
        split=result["outside_selection_objects"]
        sections.append(f"边长系数在原开发样本及跨类别的校准物体上比较。因此上方 327 对中也包含部分校准物体。排除这两批观测物体后剩余 {split['pairs']} 对、{split['objects']} 个观测物体；四组均值见 summary.json 的 outside_selection_objects。")
        if name=="elastic_022":
            sections.append("最终的 0.22 根据 0 和 0.25 两次全量结果选择。这是同一基准上的探索性消融；346 对是排除早期开发、校准物体后的分组复核，也参与了确定最终系数的全量均值。95% 区间描述物体间波动，未校正系数选择。")
    for i,j in ((0,2),(1,3),(2,3),(0,3)):
        diag=deltas[ARMS[j]+" vs "+ARMS[i]]
        sections.append(ARMS[j]+" 相对 "+ARMS[i]+" 的配对均值差及 95% 区间为 "+"，".join(
            f"{m} {d:+.6f} [{l:+.6f}, {h:+.6f}]" for m,d,l,h in zip(KEYS,diag["mean"],diag["low"],diag["high"]))+"。")
    e=np.asarray(result["edge_transitions_a_to_ab"])
    np.testing.assert_allclose(e[2,:2].sum()-e[:2,2].sum(),mm[3,1]-mm[1,1],atol=1e-12)
    sections.append(f"从 P+A 到联合组，按配对等权，原先超过连续性阈值的边中，占全部边 {100*e[2,0]:.3f}% 的边变为同顶点，{100*e[2,1]:.3f}% 变为两个不同的近邻顶点。反向变化占全部边 {100*e[:2,2].sum():.3f}%。三者可复算 Cont 的净变化。Cov 按每对命中的不同模板顶点数除以模板顶点数计算。")
    sections.append(f"保持 B 固定，从原生初始化切换到 DINOv3 初始化（P+B → P+A+B），按配对平均，全部观测顶点中 {100*changes[0]:.3f}% 的部件标签由错变对，{100*changes[1]:.3f}% 由对变错。全部观测边中 {100*changes[2]:.3f}% 从满足连续性阈值变为超阈值，{100*changes[3]:.3f}% 方向相反；{100*changes[4]:.3f}% 同时满足由连续变为超阈值且至少一个端点语义被纠正。这些量直接来自四组最终输出。")
    (folder/"REPORT.md").write_text("\n\n".join(sections)+"\n",encoding="utf8")
    def webtable(arr):
        return "<table><tr><th>方法</th>"+"".join("<th>"+m+" ↑</th>" for m in KEYS)+"</tr>"+"".join("<tr><th>"+a+"</th>"+"".join(f"<td>{x:.6f}</td>" for x in row)+"</tr>" for a,row in zip(ARMS,arr))+"</table>"
    (folder/"index.html").write_text('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SemAnCorr FM 消融</title><style>body{max-width:980px;margin:40px auto;font:16px/1.7 system-ui;color:#183b32;padding:0 18px}table{width:100%;border-collapse:collapse}td,th{padding:10px;border-bottom:1px solid #bbc9c3;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#eef4ee}</style><h1>SemAnCorr 的局部 FM 消融</h1><p>'+html.escape(sections[1])+'</p>'+webtable(mm)+'<p>'+html.escape(sections[3])+'</p><h2>开发类别以外的 327 对</h2>'+webtable(v[other].mean(0))+''.join('<p>'+html.escape(x)+'</p>' for x in sections[6:]),encoding="utf8")
    with (folder/"index.html").open("a",encoding="utf8") as page:
        if "outside_selection_objects" in result:
            split=result["outside_selection_objects"]
            page.write(f"<h2>早期开发与校准观测物体以外 · {split['pairs']} 对</h2>"+webtable(split["means"]))
        page.write(examples(folder,ARCHIVE,FULL,pairs,ARMS,name))
        page.write('<p>方法依据：<a href="https://igl.ethz.ch/projects/magnet2022smooth/">Magnet，3DV 2022</a>。边长约束的局部投影参见 <a href="https://users.cs.utah.edu/~ladislav/bouaziz14projective/bouaziz14projective.html">Bouaziz 等，2014</a>。两者在同一 FM 循环的组合为本实验实现。</p>')
    print(json.dumps(result),flush=True)

if __name__=="__main__": main(sys.argv[1])
