"""2D detections from fused multi-view poses: the CAD model is projected into the first view, boxes of the detector
that no fused pose explains are kept with a low score.
usage (real val, from a dump): boxes_from_views.py ds name out [rest weights ...]   writes out-single and
  out-<variant> json files for eval_det.sh"""

from paths import WORK_DIR
import pickle
import sys
from fuse_views import *


def corner(b):
    return np.array([b[0], b[1], b[0] + b[2], b[1] + b[3]])


def clipb(q):
    return [float(q[0]), float(q[1]), float(q[2] - q[0]), float(q[3] - q[1])]


def single2d(ds, g, v, C):
    """same rule as the single-view method"""
    out = []
    for d in g["det"][v]:
        s, b = d["s2"] * 0.5 / 1.3, d["b"]
        if "P" in d:
            q = project(d["P"][int(d["w"].argmax())][None], obj(ds, d["o"]).hull, C[v][0])
            ag = iou(q, d["c"][None])[0, 0] > 0.6
            s = d["s2"] * d["s6"] * (1 if ag else 0.5) / 1.3
            b = clipb(q[0]) if ag else b
        out.append((d["o"], s, b))
    return out


def fused2d(ds, g, v, C, rows, rest=0.15, snap=0.0):
    """rows: fused poses for view v"""
    out, seen = [], collections.defaultdict(list)
    for r in rows:
        q = project(r["P"][None], obj(ds, r["obj_id"]).hull, C[v][0])[0]
        seen[r["obj_id"]].append(q)
        out.append((r["obj_id"], r["score"], clipb(q)))
    for o, s, b in single2d(ds, g, v, C):
        if seen[o] and iou(corner(b)[None], np.stack(seen[o])).max() > 0.6:
            continue
        out.append((o, s * rest, b))
    return out


def dump(p, res):
    J = []
    for (s, k), D in res.items():
        for o, sc, b in sorted(D, key=lambda x: -x[1])[:100]:
            J.append(
                dict(
                    scene_id=s,
                    image_id=k,
                    category_id=o,
                    score=round(min(1.0, float(sc)), 5),
                    bbox=[round(x, 2) for x in b],
                    time=1.0,
                )
            )
    json.dump(J, open(p, "w"))


if __name__ == "__main__":
    ds, name, o = sys.argv[1:4]
    GR = pickle.load(open(f"{WORK_DIR}/results/{name}_{ds}-val.mv.pkl", "rb"))
    R = collections.defaultdict(dict)
    for g in GR:
        C = {v: camera(ds, "val", g["s"], v) for v in g["views"]}
        prep(ds, g, C)
        ref = g["views"] if ds == "xyzibd" else g["views"][:1]
        F = {m: fuse(ds, g, C, ref, comb=m) for m in ("mean", "or")}
        for v in ref:
            R["single"][(g["s"], v[1])] = single2d(ds, g, v, C)
            for w in map(float, sys.argv[4:]):
                for m in F:
                    R[f"{m}{round(w * 100)}"][(g["s"], v[1])] = fused2d(
                        ds, g, v, C, [r for r in F[m] if r["im_id"] == v[1]], w
                    )
    for k, x in R.items():
        dump(f"{WORK_DIR}/results/{o}-{k}_{ds}-val.json", x)
    print(*R)
