"""Summarize actual GRF trees and verify the exported local moments against native predictions."""
import argparse
import json
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("native_json")
parser.add_argument("lesson_json")
args = parser.parse_args()
with open(args.native_json) as f:
    raw = json.load(f)
year, ideology, w, y, m = (np.array(raw[k]) for k in ("year", "ideology", "W", "Y", "mhat"))
u, v = y-m, w-.5
trees = raw["trees"]
waves = sorted(set(year.tolist()))
def vals(a):
    return np.asarray(a).round(9).tolist()

def moment(ids):
    return dict(n=int(ids.sum()), uv=float((u[ids]*v[ids]).mean()),
                uu=float((u[ids]**2).mean()), vv=float((v[ids]**2).mean()))

def slope(ids):
    vv, uu = v[ids], u[ids]
    return float(((vv-vv.mean())*(uu-uu.mean())).sum()/((vv-vv.mean())**2).sum())

tree = trees[1]
root = tree["nodes"][tree["root"]]
estimation = set(i for node in tree["nodes"] if isinstance(node, dict) for i in node["ids"])
split_ids = np.array(sorted(set(tree["sample"]) - estimation))
wcenter = v[split_ids] - v[split_ids].mean()
ycenter = u[split_ids] - u[split_ids].mean()
parent = slope(split_ids)
rho = wcenter*(ycenter - parent*wcenter)
def split_stats(left):
    share = left.mean()
    return dict(left=slope(split_ids[left]), right=slope(split_ids[~left]),
                nLeft=int(left.sum()), nRight=int((~left).sum()),
                gain=float(share*(1-share)*(rho[left].mean()-rho[~left].mean())**2))

def leaf_ids(tree, x):
    node = tree["nodes"][tree["root"]]
    while isinstance(node, list):
        k, cut, left, right = node
        node = tree["nodes"][left if x[k] <= cut else right]
    return node["ids"]

assert root[:2] == [1, 3]
summary = dict(n=len(y), years=waves,
               arms=[dict(n=int((w==t).sum()),rate=float(y[w==t].mean())) for t in [0,1]],
               loss=[moment(np.ones(len(y), dtype=bool)), moment(ideology<=3), moment(ideology>=5)],
               tree=dict(split=len(split_ids), est=len(estimation), parent=parent,
                         chosen=split_stats(ideology[split_ids]<=3),
                         alternative=split_stats(year[split_ids]<=1998)),
               predictions=raw["prediction"], se=raw["se"])
i = np.flatnonzero((year==2000)&(ideology==4)&(w==1)&(y==1))[0]
summary["respondent"] = dict(m=float(m[i]), y=int(y[i]), w=int(w[i]), ideology=int(ideology[i]), year=int(year[i]))
grid = np.searchsorted(waves, year)*7 + ideology.astype(int)-1
summary["neighbors"] = []
for score in range(1,8):
    weights = np.zeros(len(y))
    result = {}
    for j, b in enumerate([1,0,*range(2,len(trees))],start=1):
        ids=leaf_ids(trees[b],(2000,score))
        weights[ids] += 1/len(ids)
        if j not in (1,20,400):
            continue
        a=weights/j
        assert abs(a.sum()-1)<1e-12
        cov=float(np.sum(a*(u-a@u)*(v-a@v)))
        var=float(np.sum(a*(v-a@v)**2))
        if j==400:
            assert abs(raw["prediction"][score-1]-cov/var)<1e-10
        result[str(j)]=dict(mass=vals(np.bincount(grid,weights=a,minlength=len(waves)*7)),
                            support=int((a>0).sum()),cov=cov,var=var)
    summary["neighbors"].append(result)
with open(args.lesson_json,"w") as f:
    json.dump(summary,f,separators=(",",":"),allow_nan=False)
