"""Embed deterministic examples from the four saved vertex maps in the local report."""
import json

import numpy as np

from pathlib import Path


def examples(folder, archive, baseline, pairs, arms, name):
    # First lexicographic pair in every category, selected without scores.
    selected = {}
    for pair in sorted(pairs):
        selected.setdefault(pair[0].split("_")[0], pair)
    result = []
    for category, (source, target) in selected.items():
        key = source + "__" + target
        with np.load(archive/"inputs"/(source+".npz")) as template, np.load(archive/"inputs"/(target+".npz")) as obs, np.load(baseline/"maps"/(key+".npz")) as original, np.load(folder/(key+".npz")) as fitted:
            def sample(count):
                return np.linspace(0, count-1, min(1800,count),dtype=int)
            def coords(vertices, indices):
                xyz = vertices[indices].astype(float)
                xyz -= (vertices.max(0)+vertices.min(0))/2
                xyz /= max(np.linalg.norm(vertices.max(0)-vertices.min(0)),1e-12)
                return np.round(xyz,4).tolist()
            src, tgt = template["vertices"],obs["vertices"]
            si,ti = sample(len(src)),sample(len(tgt))
            source_labels=template["labels"].ravel()
            obs_labels=obs["labels"].ravel()
            classes=np.unique(np.concatenate((source_labels,obs_labels)))
            labels=np.searchsorted(classes,source_labels)
            transferred = []
            for i,arm in enumerate(arms):
                point_map = fitted[name+":"+arm] if name+":"+arm in fitted.files else original[arm+"_before_smoothing"]
                transferred.append(labels[point_map[ti]].astype(int).tolist())
            result.append(dict(title=f"{category} · {source} → {target}",src=coords(src,si),
                obs=coords(tgt,ti),legend=classes.astype(str).tolist(),
                colors=[labels[si].tolist(),np.searchsorted(classes,obs_labels[ti]).tolist(),*transferred]))
    style_and_view = Path(__file__).with_name("visual_fragment.html").read_text(encoding="utf8")
    return style_and_view.replace("/*EXAMPLES*/[]",json.dumps(result,separators=(",",":")))
