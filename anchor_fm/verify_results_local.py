"""Read and score all four final maps using the project evaluator."""
import csv
import html
import json
import sys
from pathlib import Path

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"local_fm"))
from verify import ARMS,KEYS,ROOT,FULL,ARCHIVE,mesh,cohort,conditions,limit_resources,interval,score_arrays,table,np
from visual import examples
from run_local import development,calibration

def main(folder_name,name):
    limit_resources()
    folder=here/folder_name
    ref=cohort()
    pairs=sorted(ref)
    previous=ROOT/"full_elastic_022"
    values=[]
    old=[]
    with (folder/"pair_scores.csv").open("w",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(("source","target","method",*KEYS))
        for pair in pairs:
            key="__".join(pair)
            row=[]
            src,obs=map(mesh,pair)
            data=json.loads((folder/(key+".json")).read_text())
            old.append(json.loads((previous/(key+".json")).read_text())["elastic_022:P+A+B"])
            with np.load(FULL/"maps"/(key+".npz")) as base,np.load(folder/(key+".npz")) as fit:
                for arm in ARMS:
                    ident=name+":"+arm
                    if ident in fit:
                        p=fit[ident]
                        expected=data[ident]["scores"]
                    else:
                        assert arm in ("P","P+A")
                        p=base[arm+"_before_smoothing"]
                        expected=[ref[pair][arm][m] for m in KEYS]
                    assert len(p)==len(obs[0]) and p.min()>=0 and p.max()<len(src[0])
                    sc=score_arrays(*src,*obs,p)
                    vals=[sc[m] for m in KEYS]
                    np.testing.assert_allclose(vals,expected,atol=1e-12,rtol=0)
                    writer.writerow((*pair,arm,*vals)); row.append(vals)
            values.append(row)
    v=np.asarray(values)
    means=v.mean(0)
    subjects=[{"target":p[1]} for p in pairs]
    contrasts={}
    for label,delta in [(arm+" vs P",v[:,i]-v[:,0]) for i,arm in enumerate(ARMS) if i]+[
        ("P+A+B vs P+A",v[:,3]-v[:,1]),("P+A+B vs P+B",v[:,3]-v[:,2]),("P+A+B vs previous",v[:,3]-old)]:
        lo,hi=interval(subjects,delta)
        contrasts[label]=dict(mean=delta.mean(0).tolist(),low=lo.tolist(),high=hi.tolist())
    result=dict(n=len(pairs),objects=len(set(p[1] for p in pairs)),means=means.tolist(),gates=conditions(means),contrasts=contrasts)
    used={p[1] for p in development(ref)+calibration(ref)}
    outside=np.asarray([p[1] not in used for p in pairs])
    result["outside_pilot"]=dict(n=int(outside.sum()),objects=len(set(p[1] for p in pairs if p[1] not in used)),
        means=v[outside].mean(0).tolist(),delta_vs_previous=(v[:,3]-old)[outside].mean(0).tolist())
    native_a=np.array([[ref[p]["P+A"][m] for m in KEYS] for p in pairs])
    delta=v[:,1]-native_a
    lo,hi=interval(subjects,delta)
    contrasts["P+A vs previous A"]=dict(mean=delta.mean(0).tolist(),low=lo.tolist(),high=hi.tolist())
    (folder/"summary.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    lines=["# SemAnCorr 区域锚点消融",f"配置 {folder_name}。500 对、97 个观测物体；四组均使用 ManifoldPlus 网格，关闭末尾平滑。",table(means),
        "报告按配对等权求均值，区间按观测物体分组重抽样。此基准曾反复用于优化，结果属于探索性消融。"]
    lines.extend(["A 从缓存的 DINOv3 描述子互近邻中，在两边归一化点坐标的联合空间以最远点采样取最多 96 对。用同一批点拟合初始 C，保持与前版相同的初始谱维数。此后求解 Y 及局部最近邻均不再读取 DINOv3 描述子。",
                  f"B 在原固定区域内部用一次往返误差判断可锁定的顶点。往返误差在域网格中位边长以内的点保留硬对应，其余原区域内部点在对应区域内以 Y 为中心选取最多 50 个不同候选。每轮由两个 k 维谱块和三维几何块直接更新点图。边长恢复系数为 {dict(region=0.22,region_040=0.40).get(name,0.50)}。"])
    if name=="region_seed":
        lines.append("仅在初始化时，对稀疏对应的聚类编号计票；至少 3 票且同一去向占比达 70% 时建立区域对应。冲突的硬锚点释放，初始落点在选定目标区域内用双向谱坐标重建。这是本文的区域初始化规则。")
    lines.extend(["## 早期开发与校准观测物体以外的 346 对",table(v[outside].mean(0)),
                  "采样依据见 Eldar 等（1997），https://doi.org/10.1109/83.623193 。双向 FM 与连续辅助坐标见 Magnet（2022），https://igl.ethz.ch/projects/magnet2022smooth/ 。阈值、区域候选和稀疏点数量为本次实验设置。"])
    for label,c in contrasts.items():
        lines.append(label+"："+ "，".join(f"{m} {d:+.5f} [{l:+.5f}, {h:+.5f}]" for m,d,l,h in zip(KEYS,c["mean"],c["low"],c["high"])))
    (folder/"REPORT.md").write_text("\n\n".join(lines),encoding="utf8")
    def grid(array):
        best=array.max(0)
        gridrows=[]
        for label,row in zip(ARMS,array):
            cells=["<td>"+(f"<strong>{val:.6f}</strong>" if val==top else f"{val:.6f}")+"</td>" for val,top in zip(row,best)]
            gridrows.append("<tr><th>"+label+"</th>"+''.join(cells)+"</tr>")
        return "<table><thead><tr><th>组别</th><th>sAcc（%）↑</th><th>Cont ↑</th><th>Cov ↑</th><th>GCS ↑</th></tr></thead><tbody>"+''.join(gridrows)+"</tbody></table>"
    page="<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>SemAnCorr 区域锚点实验</title><style>body{max-width:980px;margin:35px auto;padding:10px;font:16px/1.6 system-ui;color:#193a31}table{width:100%;border-collapse:collapse}td,th{padding:8px;text-align:right;border-bottom:1px solid #dae4df}th:first-child{text-align:left}thead{background:#eef5f0}strong{color:#076044}</style><h1>SemAnCorr 区域锚点实验</h1><p>"+html.escape(lines[1])+"</p>"+grid(means)
    page+='<p><a href="#views">查看分类样例</a> · <a href="pair_scores.csv">逐对成绩</a> · <a href="REPORT.md">详细报告</a></p>'
    more=[]
    for paragraph in lines[3:]:
        if paragraph.startswith("|"): more.append(grid(v[outside].mean(0)))
        elif paragraph.startswith("## "): more.append("<h2>"+html.escape(paragraph[3:])+"</h2>")
        else: more.append("<p>"+html.escape(paragraph)+"</p>")
    (folder/"index.html").write_text(page+examples(folder,ARCHIVE,FULL,pairs,ARMS,name)+''.join(more),encoding="utf8")
    print(json.dumps(result),flush=True)
if __name__=="__main__":main(*sys.argv[1:])
