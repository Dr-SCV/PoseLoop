"""Fusion of per-view candidate poses (pose views) and detected boxes (box views) for groups written by
infer_views.py.
usage: fuse_views.py ds name [--held] [--out N] [--kw '{"bw":1}' ...]      works on real val; results are written for
  the first view of every group (xyzibd: every view)"""

from paths import WORK_DIR
import argparse
import collections
import json
import pickle
import numpy as np
import torch
from geometry import *

DEF = dict(
    T=25.0,
    tau=0.3,
    kill=0.1,
    up=1.0,
    gp=4.0,
    comb="mean",
    avg=True,
    bw=0.0,
    bp=2.0,
    bmin=0.5,
    pv=None,
    bv=None,
    mins=0.0,
    top=0,
)


def camera(ds, split, s, v):
    return cams(ds, split, s, "_" + v[0])[v[1]]


def project(P, hull, K):
    x = (np.einsum("nij,kj->nki", P[:, :, :3], hull) + P[:, None, :, 3]) @ K.T
    x = x[..., :2] / np.maximum(x[..., 2:], 1e-6)
    return np.c_[x.min(1), x.max(1)]


def iou(A, b):
    """boxes A (n,4 corners) against b (m,4 corners)"""
    wh = np.clip(np.minimum(A[:, None, 2:], b[None, :, 2:]) - np.maximum(A[:, None, :2], b[None, :, :2]), 0, None)
    i = wh.prod(2)
    return i / ((A[:, 2:] - A[:, :2]).prod(1)[:, None] + (b[:, 2:] - b[:, :2]).prod(1)[None] - i + 1e-9)


def prep(ds, g, C):
    """adds the box agreement u of every candidate pose"""
    for v, D in g["det"].items():
        for d in D:
            b = d["b"]
            d["c"] = np.array([b[0], b[1], b[0] + b[2], b[1] + b[3]])
            if "P" in d and "u" not in d:
                d["u"] = iou(project(d["P"], obj(ds, d["o"]).hull, C[v][0]), d["c"][None])[:, 0]


def single(ds, g, views, gate=0.8):
    out = []
    for v in views:
        for d in g["det"].get(v, []):
            if "P" in d:
                j = int(np.where(d["u"] >= gate * d["u"].max(), d["w"], -1e9).argmax())
                out.append(
                    dict(
                        scene_id=g["s"],
                        im_id=v[1],
                        obj_id=d["o"],
                        score=d["s2"] * d["s6"] * d["u"][j],
                        P=d["P"][j],
                        nv=1,
                    )
                )
    return out


def fuse(ds, g, C, refs, **kw):
    """g: one group of infer_views.py; C: {view: (K, R, t)} world to camera; refs: views that get a result"""
    p = {**DEF, **kw}
    out = []
    allv = [v for v in g["views"] if v in g["det"]]
    PV = [v for v in allv if any("P" in d for d in g["det"][v]) and (p["pv"] is None or v[0] in p["pv"])]
    BV = [v for v in allv if p["bw"] and v not in PV and (p["bv"] is None or v[0] in p["bv"])]
    # top: posed boxes used per view (to see how many are needed)
    use = {
        v: {id(d) for d in sorted((d for d in g["det"][v] if "P" in d), key=lambda d: -d["s2"])[: p["top"] or None]}
        for v in PV
    }
    for o in sorted({d["o"] for v in PV for d in g["det"][v] if id(d) in use[v]}):
        ob = obj(ds, o)
        H, Sc, Di, Vi = [], [], [], []
        n = 0
        for vi, v in enumerate(PV):
            _, R, t = C[v]
            for d in g["det"][v]:
                if d["o"] != o or id(d) not in use[v]:
                    continue
                n += 1
                w, u = d["w"], d["u"]
                sc = (
                    d["s2"]
                    * d["s6"]
                    * np.exp((w - w.max()) / p["T"])
                    * (u / max(u.max(), 1e-6)) ** p["gp"]
                    * u ** p["up"]
                )
                for j in np.argsort(-sc):
                    if sc[j] < 0.02 * sc.max() or sc[j] <= 0:
                        break
                    H.append(np.c_[R.T @ d["P"][j][:, :3], R.T @ (d["P"][j][:, 3] - t)])
                    Sc.append(sc[j])
                    Di.append(n)
                    Vi.append(vi)
        if not H:
            continue
        Hn = np.stack(H)
        H = torch.tensor(Hn, dtype=torch.float32, device=DEV)
        Sc, Di, Vi = map(np.array, (Sc, Di, Vi))
        N = len(Sc)
        cen = ob.hull.mean(0)
        cw = Hn[:, :, :3] @ cen + Hn[:, :, 3]
        cd = np.linalg.norm(cw[:, None] - cw[None], axis=2) / ob.d
        ia, ib = np.nonzero(cd < 1.5 * max(p["tau"], p["kill"]))
        e, sy = ob.dist(H[ia], H[ib])
        E = np.full((N, N), 9.0)
        E[ia, ib] = e.cpu().numpy()
        Y = np.zeros((N, N), int)
        Y[ia, ib] = sy.cpu().numpy()
        A = np.clip(1 - E / p["tau"], 0, 1) * Sc[None]
        # (candidates x boxes) support in every box view
        BB = []
        for v in BV:
            b = [d for d in g["det"][v] if d["o"] == o and d["s2"] > 0.05]
            if not b:
                BB.append(np.zeros((N, 1)))
                continue
            K, R, t = C[v]
            q = iou(
                project(np.concatenate([R @ Hn[:, :, :3], (Hn[:, :, 3] @ R.T + t)[:, :, None]], 2), ob.hull, K),
                np.stack([d["c"] for d in b]),
            )
            BB.append(np.where(q > p["bmin"], q, 0) ** p["bp"] * np.array([d["s2"] for d in b])[None])
        alive = np.ones(N, bool)
        free = [np.ones(x.shape[1], bool) for x in BB]

        def total():
            m = np.stack([np.where((Vi == v) & alive, A, 0).max(1) for v in range(len(PV))], 1)
            tot, den = m, len(PV)
            if BB:
                bb = np.stack([np.where(f, x, 0).max(1) for x, f in zip(BB, free)], 1) * p["bw"]
                tot = np.concatenate([m, bb], 1)
                den += p["bw"] * len(BB)
            r = tot.sum(1) / den if p["comb"] == "mean" else 1 - np.prod(1 - np.clip(tot, 0, 0.999), 1)
            return np.where(m.sum(1) > 0, r, 0)

        tot = total()
        for _ in range(150):
            q = np.where(alive, tot, -1)
            a = int(q.argmax())
            if q[a] <= max(p["mins"], 1e-4):
                break
            m = np.where(alive, A[a], 0)
            sup = [int(x.argmax()) for x in (np.where(Vi == v, m, 0) for v in range(len(PV))) if x.max() > 0]
            P = Hn[a]
            if p["avg"] and len(sup) > 1:
                R_, t_, ws = np.zeros((3, 3)), np.zeros(3), 0
                Sy = ob.S.cpu().numpy()
                for b in sup:
                    S = Sy[Y[a, b]]
                    X = Hn[b][:, :3] @ S[:3, :3]
                    R_ += m[b] * X
                    t_ += m[b] * (Hn[b][:, :3] @ S[:3, 3] + Hn[b][:, 3] + X @ cen)
                    ws += m[b]
                U, _, Vt = np.linalg.svd(R_)
                R_ = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
                P = np.c_[R_, t_ / ws - R_ @ cen]
            for v in refs:
                K, R, t = C[v]
                Q = np.c_[R @ P[:, :3], R @ P[:, 3] + t]
                z = K @ (Q[:, :3] @ cen + Q[:, 3])
                x = z[:2] / z[2]
                if z[2] > 0 and -20 < x[0] < 2 * K[0, 2] + 60 and -20 < x[1] < 2 * K[1, 2] + 60:
                    out.append(dict(scene_id=g["s"], im_id=v[1], obj_id=o, score=float(tot[a]), P=Q, nv=len(sup)))
            alive &= ~(np.isin(Di, Di[sup]) | (cd[a] < p["kill"]))
            for x, f in zip(BB, free):
                if np.where(f, x[a], 0).max() > 0:
                    f[int(np.where(f, x[a], 0).argmax())] = False
            if not alive.any():
                break
            tot = total()
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("name")
    ap.add_argument("--held", action="store_true")
    ap.add_argument("--all", action="store_true", help="one set with every image, for small validation sets")
    ap.add_argument("--out", default="")
    ap.add_argument("--kw", nargs="*", default=["{}"])
    a = ap.parse_args()
    GR = pickle.load(open(f"{WORK_DIR}/results/{a.name}_{a.ds}-val.mv.pkl", "rb"))
    n = len(GR)
    tune = [i for i in range(n) if i % 2 == 0]
    sets = dict(tune=tune, **(dict(held=[i for i in range(n) if i % 2]) if a.held else {}))
    if a.all:
        sets = dict(all=list(range(n)))
    use = sorted(sum(sets.values(), []))
    CA = {}
    ref = {i: (GR[i]["views"] if a.ds == "xyzibd" else GR[i]["views"][:1]) for i in use}
    for i in use:
        CA[i] = {v: camera(a.ds, "val", GR[i]["s"], v) for v in GR[i]["views"]}
        prep(a.ds, GR[i], CA[i])

    def show(nm, f):
        r = {i: f(i) for i in use}
        nv = collections.Counter(x["nv"] for q in r.values() for x in q if x["score"] > 0.1)
        tx = []
        for k, I in sets.items():
            q = quick_ap(a.ds, sum((r[i] for i in I), []), [(GR[i]["s"], v[1]) for i in I for v in ref[i]])
            tx.append(f"{k}: AP {q[0]:.3f} pooled {q[3]:.3f} rec {q[2]:.3f}")
        print(f"{nm:70s} " + "  ".join(tx), dict(sorted(nv.items())), flush=True)
        return sum(r.values(), [])

    S = show("single view", lambda i: single(a.ds, GR[i], ref[i]))
    for j in a.kw:
        r = show(j, lambda i: fuse(a.ds, GR[i], CA[i], ref[i], **json.loads(j)))
        if a.out:
            write(f"{WORK_DIR}/results/{a.out}_{a.ds}-val.csv", r)
            write(f"{WORK_DIR}/results/{a.out}s_{a.ds}-val.csv", S)
