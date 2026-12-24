"""Labels for the images of render_itodd.py: amodal boxes (projected CAD vertices) and visible fraction (nvdiffrast
z-buffer). Run with env_wapr.
usage: label_itodd.py render_dir out.json [overlay.png]     coco layout of build_det_cache.py (ignore = less than 10 %
  visible)"""

from paths import BOP_DIR
import glob
import json
import os
import sys
import cv2
import numpy as np
import torch
import trimesh
import nvdiffrast.torch as dr

D, OUT = sys.argv[1:3]
W, H = 1280, 960
ctx = dr.RasterizeCudaContext()
M = {}


def model(o):
    if o not in M:
        m = trimesh.load(f"{BOP_DIR}/itoddmv/models/obj_{o:06d}.ply", process=False)
        M[o] = (np.asarray(m.vertices, np.float32), np.asarray(m.faces, np.int32))
    return M[o]


def raster(P, F, K, w, h, s, ox, oy):
    """camera points (n,3) -> triangle id image on a w x h canvas that shows the image at scale s with offset ox,
    oy"""
    u = (K[0] * P[:, 0] / P[:, 2] + K[2]) * s + ox
    v = (K[4] * P[:, 1] / P[:, 2] + K[5]) * s + oy
    z = P[:, 2]
    c = np.stack([(2 * u / w - 1) * z, (2 * v / h - 1) * z, (z - 800) / 800 * z * 0.5, z], 1).astype(np.float32)
    return dr.rasterize(
        ctx, torch.as_tensor(c, device="cuda")[None], torch.as_tensor(F, device="cuda"), resolution=[h, w]
    )[0][0, :, :, 3].long()


I, A, ov = [], [], []
for p in sorted(glob.glob(D + "/*.json")):
    if os.path.basename(p).startswith("_"):
        continue
    J = json.load(open(p))
    for v in J["views"]:
        if not os.path.exists(f"{D}/{v['file_name']}"):
            continue
        K, V, F, own, full, box, n, t = v["K"], [], [], [], [], [], 0, 0
        for q in v["poses"]:
            T = np.array(q["T"], np.float32)
            m = model(q["obj_id"]) if q["obj_id"] else (np.array(J["prim_v"][q["prim"]], np.float32) * 100, None)
            f = (
                m[1]
                if q["obj_id"]
                else np.array(
                    [[g[0], g[i], g[i + 1]] for g in J["prim_f"][q["prim"]] for i in range(1, len(g) - 1)], np.int32
                )
            )
            X = m[0] @ T[:, :3].T + T[:, 3]
            u = np.stack([K[0] * X[:, 0] / X[:, 2] + K[2], K[4] * X[:, 1] / X[:, 2] + K[5]], 1)
            box.append([*u.min(0), *(u.max(0) - u.min(0))])
            full.append(int((raster(X, f, K, W * 3 // 2, H * 3 // 2, 0.5, W // 2, H // 2) > 0).sum()) * 4)
            V.append(X)
            F.append(f + n)
            n += len(X)
            own.append(len(f))
        if not V:
            continue
        ids = raster(np.concatenate(V), np.concatenate(F), K, W, H, 1.0, 0, 0)
        e = np.cumsum(own)
        ob = torch.bucketize(ids, torch.as_tensor(e, device="cuda"))
        ob[ids == 0] = len(own)
        cnt = torch.bincount(ob.reshape(-1), minlength=len(own) + 1).cpu().numpy()
        im = len(I)
        I.append(
            dict(
                id=im, file_name=v["file_name"], width=W, height=H, scene_id=J["scene"], im_id=int(v["file_name"][7:9])
            )
        )
        for k, q in enumerate(v["poses"]):
            if not q["obj_id"] or cnt[k] == 0:
                continue
            vf = float(cnt[k]) / max(full[k], 1)
            b = [round(float(x), 2) for x in box[k]]
            A.append(
                dict(
                    id=len(A) + 1,
                    image_id=im,
                    category_id=q["obj_id"],
                    bbox=b,
                    area=b[2] * b[3],
                    iscrowd=0,
                    ignore=int(vf < 0.1),
                    visib_fract=round(min(vf, 1.0), 4),
                )
            )
        if len(sys.argv) > 3 and len(ov) < 12:
            g = cv2.cvtColor(cv2.imread(f"{D}/{v['file_name']}", 0), cv2.COLOR_GRAY2BGR)
            g = np.clip(g.astype(np.float32) * 1.6, 0, 255).astype(np.uint8)
            o = ob.cpu().numpy()
            ed = cv2.Laplacian(o.astype(np.float32), cv2.CV_32F) != 0
            g[ed] = (0, 200, 255)
            for a in A:
                if a["image_id"] == im:
                    x, y, w, h = map(int, a["bbox"])
                    cv2.rectangle(g, (x, y), (x + w, y + h), (0, 255, 0) if not a["ignore"] else (0, 0, 255), 2)
                    cv2.putText(
                        g,
                        f"{a['category_id']} {a['visib_fract']:.2f}",
                        (max(x, 2), max(y - 4, 18)),
                        0,
                        0.7,
                        (80, 255, 80),
                        2,
                    )
            ov.append(cv2.resize(g, (640, 480), interpolation=cv2.INTER_AREA))
json.dump(
    dict(
        images=I,
        annotations=A,
        categories=[dict(id=c, name=f"obj_{c:06d}", supercategory="object") for c in range(1, 29)],
    ),
    open(OUT, "w"),
)
vf = np.array([a["visib_fract"] for a in A])
s = np.array([max(a["bbox"][2:]) for a in A])
print(
    len(I),
    "images",
    len(A),
    "boxes",
    int((vf < 0.1).sum()),
    "ignored; visible fraction 10/25/50 %",
    np.percentile(vf, [10, 25, 50]).round(2),
    "box side 10/50/90 %",
    np.percentile(s, [10, 50, 90]).round(0),
    "images per class min",
    min(np.bincount([a["category_id"] for a in A], minlength=29)[1:]),
)
if ov:
    while len(ov) % 4:
        ov.append(np.zeros_like(ov[0]))
    cv2.imwrite(sys.argv[3], np.vstack([np.hstack(ov[i : i + 4]) for i in range(0, len(ov), 4)]))
