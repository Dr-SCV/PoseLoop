"""Instance-level compositing for detector training: cut rendered parts out with their visible masks and paste them,
at the scale and aspect
ratio of the target sensor, onto randomised scenes. Background sources: COCO val2017, DTD, procedural boards. No
  validation or test pixel is used."""

import os
import pickle
import cv2
import numpy as np
from domain_rand import DomainRand

cv2.setNumThreads(1)


class CompositeRand(DomainRand):
    def __init__(self, inst_dir, bg_dir, canvas=(1544, 2064), scale=(0.33, 1.0)):
        super().__init__(inst_dir, bg_dir)
        self.rows = pickle.load(open(inst_dir + "/rows.pkl", "rb"))
        self.canvas, self.scale = canvas, scale

    def board(self, r, H, W):
        """calibration-board like pattern, plain sheet, wire mesh, natural texture"""
        u = r.random()
        if u < 0.3:
            c = int(r.uniform(24, 110))
            ny, nx = H // c + 2, W // c + 2
            g = (np.add.outer(np.arange(ny), np.arange(nx)) % 2).astype(np.float32)
            im = cv2.resize(g, (nx * c, ny * c), interpolation=cv2.INTER_NEAREST)
            if r.random() < 0.7:
                code = r.integers(0, 2, (ny * 6, nx * 6)).astype(np.float32)
                code = cv2.resize(code, (nx * c, ny * c), interpolation=cv2.INTER_NEAREST)
                yy, xx = np.mgrid[0 : ny * c, 0 : nx * c] % c
                im = np.where(
                    (im > 0) & (yy > c // 6) & (yy < c - c // 6) & (xx > c // 6) & (xx < c - c // 6), code, im
                )
            lo, hi = r.uniform(5, 90), r.uniform(90, 235)
            return lo + (hi - lo) * im[:H, :W]
        if u < 0.5:
            base = self.plain(r, H, W) * r.uniform(0.1, 0.8)
            p = r.uniform(10, 40)
            t = max(1, int(p * r.uniform(0.1, 0.3)))
            m = np.zeros((H, W), np.uint8)
            a = r.uniform(0.4, 1.6)
            for o in np.arange(-H * 2, W + H * 2, p):
                cv2.line(m, (int(o), 0), (int(o + H * a), H), 255, t)
                cv2.line(m, (int(o), 0), (int(o - H * a), H), 255, t)
            m = m.astype(np.float32) / 255
            return base * (1 - m) + r.uniform(40, 220) * m
        return (self.plain if u < 0.75 else self.natural)(r, H, W)

    def background(self, r, H, W, box):
        im = self.scene(r, H, W, False)
        if r.random() < 0.5:  # ribbed panel
            p = r.uniform(12, 60)
            x = np.sin(np.arange(W) * 2 * np.pi / p + r.uniform(0, 6)) * r.uniform(5, 35)
            im = im * r.uniform(0.2, 0.9) + (x[None] if r.random() < 0.7 else np.resize(x, H)[:, None]).astype(
                np.float32
            )
        # tray / board under the parts
        if box is not None and r.random() < 0.75:
            c = (box[:2] + box[2:]) / 2 + r.normal(0, 25, 2)
            wh = (box[2:] - box[:2]) * r.uniform(0.85, 1.35, 2)
            q = cv2.boxPoints(
                ((float(c[0]), float(c[1])), (float(wh[0]), float(wh[1])), float(r.normal(0, 14)))
            ).astype(np.int32)
            m = np.zeros((H, W), np.uint8)
            cv2.fillConvexPoly(m, q, 255)
            b = self.board(r, H, W)
            b = (b - b.mean()) * r.uniform(0.4, 1.2) + r.uniform(15, 190)
            m = m.astype(np.float32) / 255
            im = im * (1 - m) + b * m
            if r.random() < 0.6:
                e = np.zeros((H, W), np.uint8)
                cv2.polylines(e, [q], True, 255, int(r.uniform(3, 26)))
                e = e.astype(np.float32) / 255
                im = im * (1 - e) + r.uniform(15, 245) * e
        return im

    def compose(self, gray, name, r):
        rows = self.rows[name]
        inst = cv2.imread(f"{self.mask_dir}/{name}.png", cv2.IMREAD_UNCHANGED)
        h, w = gray.shape
        n = len(rows)
        assert inst.shape == gray.shape, name
        H, W = self.canvas
        s = float(np.exp(r.uniform(*np.log(self.scale))))
        x, y, bw, bh = rows[:, 1:5].T
        # parts touching the border are cut (boxes are clipped there)
        keep = (x > 1) & (y > 1) & (x + bw < w - 2) & (y + bh < h - 2) & (rows[:, 7] > 0)
        keep &= r.random(n) < r.uniform(0.12, 1.0)
        # sometimes only a few object types, as in real bins
        u = r.random()
        if u < 0.35:
            ids = np.unique(rows[:, 0])
            keep &= np.isin(rows[:, 0], r.choice(ids, max(1, r.integers(1, len(ids) + 1)), replace=False))
        lut = np.zeros(n + 1, np.float32)
        lut[1:] = keep
        gain = np.ones(n + 1, np.float32)
        gain[1:] = np.exp(r.normal(0, r.uniform(0, 0.6), n))
        obj = gray.astype(np.float32) * gain[inst]
        alpha = lut[inst]
        nw, nh = max(8, round(w * s)), max(8, round(h * s))
        s = nw / w
        obj = cv2.resize(obj * alpha, (nw, nh), interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_AREA)
        isml = cv2.resize(inst, (nw, nh), interpolation=cv2.INTER_NEAREST)
        ox, oy = int(r.uniform(min(0, W - nw), max(0, W - nw) + 1)), int(r.uniform(min(0, H - nh), max(0, H - nh) + 1))
        O, A, I = np.zeros((H, W), np.float32), np.zeros((H, W), np.float32), np.zeros((H, W), np.uint16)
        cy, cx = np.s_[max(0, oy) : min(H, oy + nh)], np.s_[max(0, ox) : min(W, ox + nw)]
        sy, sx = (
            np.s_[max(0, -oy) : max(0, -oy) + cy.stop - cy.start],
            np.s_[max(0, -ox) : max(0, -ox) + cx.stop - cx.start],
        )
        O[cy, cx], A[cy, cx], I[cy, cx] = obj[sy, sx], alpha[sy, sx], isml[sy, sx]
        vis = np.bincount(I.ravel(), minlength=n + 1)[1 : n + 1] * keep
        ok = (vis > 25) & (vis >= 0.1 * rows[:, 6] * s * s)  # BOP: below 10% visible is ignored
        B = np.stack([x * s + ox, y * s + oy, bw * s, bh * s], 1)
        box = None
        if ok.any():
            bb = B[ok]
            box = np.array([*bb[:, :2].min(0), *(bb[:, :2] + bb[:, 2:]).max(0)])
        bg = self.background(r, H, W, box)
        # soft contact shadow
        if r.random() < 0.8:
            d = r.uniform(-14, 14, 2)
            sh = cv2.GaussianBlur(
                cv2.warpAffine(A, np.float32([[1, 0, d[0]], [0, 1, d[1]]]), (W // 1, H // 1)), (0, 0), r.uniform(2, 14)
            )
            bg = bg * (1 - sh * r.uniform(0.2, 0.9))
        fg = np.clip(O / np.maximum(A, 1e-3), 0, None)
        g = r.uniform(0.45, 1.5)
        k = np.exp(r.uniform(-1.3, 0.7))
        fg = 255 * np.clip(fg / 255, 0, 4) ** g * k
        im = np.clip(bg, 0, None) * (1 - A) + fg * A
        if r.random() < 0.5:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            cxy = r.uniform(0, 1, 2)
            d2 = ((xx / W - cxy[0]) ** 2 + (yy / H - cxy[1]) ** 2) / r.uniform(0.05, 0.8)
            im = im * (r.uniform(0.2, 0.9) + np.exp(-d2) * r.uniform(0.2, 1.4))
        # 8-bit wrap-around, as some sensors show when over-exposed
        im = (im * r.uniform(1.1, 3)).astype(np.int32) & 255 if r.random() < 0.06 else im
        return np.clip(im, 0, 255).astype(np.uint8), [(int(rows[j, 0]), B[j].tolist()) for j in np.flatnonzero(ok)]


def install(inst_dir, bg_dir, canvas_w, canvas_h, smin, smax):
    """RF-DETR hook: items of the 'train' folder are composed; annotations are rebuilt from the instance rows. Images
    without a map are never used."""
    import torch
    from PIL import Image
    from rfdetr.datasets.coco import CocoDetection

    cr = CompositeRand(inst_dir, bg_dir, (int(canvas_h), int(canvas_w)), (float(smin), float(smax)))
    names = sorted(cr.rows)
    orig = CocoDetection.__getitem__

    def getitem(self, idx):
        if os.path.basename(str(self.root).rstrip("/")) != "train":
            return orig(self, idx)
        r = np.random.default_rng(int(torch.randint(2**62, (1,))))
        image_id = self.ids[idx]
        name = os.path.splitext(os.path.basename(str(self._image_path(image_id))))[0]
        if name not in cr.rows:
            name = names[r.integers(len(names))]
        im, an = cr.compose(cv2.imread(f"{self.root}/{name}.jpg", cv2.IMREAD_GRAYSCALE), name, r)
        anns = [
            dict(id=j, image_id=image_id, category_id=o, bbox=b, area=b[2] * b[3], iscrowd=0)
            for j, (o, b) in enumerate(an)
        ]
        img, target = self.prepare(Image.fromarray(im).convert("RGB"), {"image_id": image_id, "annotations": anns})
        return self._transforms(img, target) if self._transforms is not None else (img, target)

    CocoDetection.__getitem__ = getitem
    print("instance compositing active:", len(names), "instance maps,", len(cr.bgs), "backgrounds", flush=True)


if __name__ == "__main__":
    import sys
    import time

    inst_dir, bg_dir, img_dir, out = sys.argv[1:5]
    c = CompositeRand(inst_dir, bg_dir)
    r = np.random.default_rng(1)
    N = sorted(c.rows)
    T = []
    t = 0
    sz = []
    for k in range(12):
        n = N[r.integers(len(N))]
        g = cv2.imread(f"{img_dir}/{n}.jpg", 0)
        s = time.time()
        im, an = c.compose(g, n, r)
        t += time.time() - s
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        sz += [min(b[2:]) for _, b in an]
        if k % 2 == 0:
            [
                cv2.rectangle(im, (int(b[0]), int(b[1])), (int(b[0] + b[2]), int(b[1] + b[3])), (0, 255, 0), 3)
                for _, b in an
            ]
        cv2.putText(im, str(len(an)), (20, 70), 0, 2.2, (0, 160, 255), 4)
        T.append(cv2.resize(im, (620, 464), interpolation=cv2.INTER_AREA))
    cv2.imwrite(out, np.vstack([np.hstack(T[i : i + 4]) for i in range(0, 12, 4)]), [cv2.IMWRITE_JPEG_QUALITY, 84])
    print(f"{t / 12 * 1000:.0f} ms per image; box short side p5/25/50/75:", np.percentile(sz, [5, 25, 50, 75]).round())
