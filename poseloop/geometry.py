"""Shared pieces for multi-view 6D fusion: camera files, symmetry-aware pose distance, quick MSSD AP (millimetres
everywhere)."""

from paths import BOP_DIR
import collections
import json
import os
import numpy as np
import torch
import trimesh

SUF = {"xyzibd": "_xyz", "itoddmv": "_3dlong", "ipd": "_photoneo"}
DEV = "cuda"


def cams(ds, split, s, suf=None):
    c = json.load(open(f"{BOP_DIR}/{ds}/{split}/{s:06d}/scene_camera{suf or SUF[ds]}.json"))
    out = {}
    for k, v in c.items():
        R = np.array(v.get("cam_R_w2c", v.get("R_w2c")), float).reshape(3, 3)
        t = np.array(v.get("cam_t_w2c", v.get("t_w2c")), float)
        out[int(k)] = (np.array(v["cam_K"], float).reshape(3, 3), R, t)
    return out


class Obj:
    """diameter, spread-out surface points and symmetry transforms of one CAD model"""

    def __init__(s, ds, o, npts=32, step=5):
        i = json.load(open(f"{BOP_DIR}/{ds}/models/models_info.json"))[str(o)]
        s.d = i["diameter"]
        v = np.asarray(
            trimesh.load(f"{BOP_DIR}/{ds}/models/obj_{o:06d}.ply", process=False).convex_hull.vertices, float
        )
        s.hull = v
        k = [int(np.linalg.norm(v - v.mean(0), axis=1).argmax())]
        D = np.linalg.norm(v - v[k[0]], axis=1)
        while len(k) < min(npts, len(v)):
            k.append(int(D.argmax()))
            D = np.minimum(D, np.linalg.norm(v - v[k[-1]], axis=1))
        S = [np.eye(4)] + [np.array(x, float).reshape(4, 4) for x in i.get("symmetries_discrete", [])]
        for c in i.get("symmetries_continuous", []):
            a = np.array(c["axis"], float)
            a /= np.linalg.norm(a)
            f = np.array(c["offset"], float)
            n = []
            for g in np.deg2rad(np.arange(0, 360, step)):
                X = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
                R = np.eye(3) + np.sin(g) * X + (1 - np.cos(g)) * X @ X
                T = np.eye(4)
                T[:3, :3] = R
                T[:3, 3] = f - R @ f
                n += [T @ q for q in S]
            S = n
        S = np.stack(S)
        s.S = torch.tensor(S, dtype=torch.float32, device=DEV)
        s.P = torch.tensor(v[k], dtype=torch.float32, device=DEV)
        s.SP = torch.einsum("sij,mj->smi", s.S[:, :3, :3], s.P) + s.S[:, None, :3, 3]

    def dist(s, A, Bp, chunk=4096):
        """symmetry-aware maximum point distance for pairs of 3x4 poses, in diameters, and the best symmetry of the
        second pose"""
        E, J = [], []
        for i in range(0, len(A), chunk):
            a, b = A[i : i + chunk], Bp[i : i + chunk]
            x = torch.einsum("kij,mj->kmi", a[:, :, :3], s.P) + a[:, None, :, 3]
            y = torch.einsum("kij,smj->ksmi", b[:, :, :3], s.SP) + b[:, None, None, :, 3]
            e, j = (x[:, None] - y).norm(dim=-1).amax(-1).min(1)
            E.append(e / s.d)
            J.append(j)
        return (
            (torch.cat(E), torch.cat(J))
            if E
            else (torch.zeros(0, device=DEV), torch.zeros(0, dtype=torch.long, device=DEV))
        )


_O = {}


def obj(ds, o):
    return _O.setdefault((ds, o), None) or _O.__setitem__((ds, o), Obj(ds, o)) or _O[(ds, o)]


def quick_ap(ds, rows, images, split="val", thr=np.arange(0.05, 0.51, 0.05)):
    """MSSD part of the BOP'24 detection AP on the given images. rows: dict(scene_id, im_id, obj_id, score, P 3x4 mm).
    returns mean AP, AP per object, recall at .1 diameter"""
    G, I = {}, {}
    imgs = set(images)
    for s in {i[0] for i in imgs}:
        G[s] = json.load(open(f"{BOP_DIR}/{ds}/{split}/{s:06d}/scene_gt{SUF[ds]}.json"))
        I[s] = json.load(open(f"{BOP_DIR}/{ds}/{split}/{s:06d}/scene_gt_info{SUF[ds]}.json"))
    gt, de = collections.defaultdict(list), collections.defaultdict(list)
    for s, k in imgs:
        for g, f in zip(G[s][str(k)], I[s][str(k)]):
            gt[(g["obj_id"], s, k)].append(
                (np.c_[np.array(g["cam_R_m2c"]).reshape(3, 3), np.array(g["cam_t_m2c"])], f["visib_fract"] >= 0.1)
            )
    for r in rows:
        if (r["scene_id"], r["im_id"]) in imgs:
            de[(r["obj_id"], r["scene_id"], r["im_id"])].append((r["score"], r["P"]))
    R = collections.defaultdict(list)
    N = collections.Counter()
    rec = collections.Counter()
    for o in sorted({k[0] for k in gt}):
        for s, k in imgs:
            g = gt.get((o, s, k), [])
            d = sorted(de.get((o, s, k), []), key=lambda x: -x[0])[:100]
            N[o] += sum(x[1] for x in g)
            if not d:
                continue
            if g:
                A = torch.tensor(np.stack([x[1] for x in d]), dtype=torch.float32, device=DEV)
                Q = torch.tensor(np.stack([x[0] for x in g]), dtype=torch.float32, device=DEV)
                E = (
                    obj(ds, o)
                    .dist(A.repeat_interleave(len(g), 0), Q.repeat(len(d), 1, 1))[0]
                    .reshape(len(d), len(g))
                    .cpu()
                    .numpy()
                )
            for t in thr:
                free = np.ones(len(g), bool)
                for m, (sc, _) in enumerate(d):
                    hit = None
                    if g:
                        val = np.array([x[1] for x in g])
                        e = np.where(free & (E[m] < t), E[m], 9.0)
                        ev = np.where(val, e, 9.0)
                        if ev.min() < 9:
                            hit = int(ev.argmin())
                        elif e.min() < 9:
                            free[int(e.argmin())] = False
                            continue  # matches a part that is hidden in this image: not counted
                    if hit is not None:
                        free[hit] = False
                        rec[(o, round(float(t), 2))] += 1
                    R[(o, round(float(t), 2))].append((sc, hit is not None))
    ap = {}
    for o in N:
        if not N[o]:
            continue
        v = []
        for t in thr:
            x = sorted(R[(o, round(float(t), 2))], key=lambda y: -y[0])
            tp = np.cumsum([y[1] for y in x]) if x else np.zeros(0)
            p = tp / np.arange(1, len(x) + 1) if len(x) else tp
            r = tp / N[o]
            if len(p):
                p = np.maximum.accumulate(p[::-1])[::-1]
            v.append(
                np.mean([p[np.searchsorted(r, q)] if len(r) and q <= r[-1] else 0 for q in np.linspace(0, 1, 101)])
            )
        ap[o] = float(np.mean(v))
    # all classes in one precision-recall curve: far less noisy when a class has only 2 or 3 parts
    pool = []
    for t in thr:
        x = sorted(sum((R[(o, round(float(t), 2))] for o in N), []), key=lambda y: -y[0])
        tp = np.cumsum([y[1] for y in x]) if x else np.zeros(0)
        p = tp / np.arange(1, len(x) + 1)
        r = tp / sum(N.values())
        p = np.maximum.accumulate(p[::-1])[::-1]
        pool.append(np.mean([p[np.searchsorted(r, q)] if len(r) and q <= r[-1] else 0 for q in np.linspace(0, 1, 101)]))
    return (
        float(np.mean(list(ap.values()))),
        ap,
        sum(v for (o, t), v in rec.items() if t == 0.1) / sum(N.values()),
        float(np.mean(pool)),
    )


def write(path, rows, t=1.0):
    with open(path, "w") as f:
        f.write("scene_id,im_id,obj_id,score,R,t,time\n")
        for r in rows:
            f.write(
                f"{r['scene_id']},{r['im_id']},{r['obj_id']},{r['score']:.6f},{' '.join('%.8f' % x for x in r['P'][:, :3].ravel())},{' '.join('%.5f' % x for x in r['P'][:, 3])},{r.get('time', t)}\n"
            )
