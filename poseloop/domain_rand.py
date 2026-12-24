"""Online domain randomisation for monochrome bin-picking renders.
The render keeps its objects; everything else is replaced: random scene outside the bin (natural images, procedural
  lattices), random floor inside,
a random bin rim, and an object-region tone change that is independent of the background. Uses no validation or test
  image."""

import glob
import os
import cv2
import numpy as np

cv2.setNumThreads(1)


class DomainRand:
    def __init__(self, mask_dir, bg_dir, p_bg=0.9, p_obj=0.8):
        self.mask_dir, self.bgs, self.p_bg, self.p_obj = mask_dir, sorted(glob.glob(bg_dir + "/*.jpg")), p_bg, p_obj
        assert self.bgs, bg_dir

    def natural(self, r, H, W):
        im = cv2.imread(self.bgs[r.integers(len(self.bgs))], cv2.IMREAD_GRAYSCALE)
        h, w = im.shape
        s = max(H / h, W / w) * r.uniform(1.0, 2.0)
        im = cv2.resize(im, (int(w * s) + 1, int(h * s) + 1))
        y, x = r.integers(im.shape[0] - H + 1), r.integers(im.shape[1] - W + 1)
        im = im[y : y + H, x : x + W]
        if r.random() < 0.5:
            im = im[:, ::-1]
        if r.random() < 0.5:
            im = im[::-1]
        return im.astype(np.float32)

    def plain(self, r, H, W):
        lo, hi = np.sort(r.uniform(5, 220, 2))
        g = cv2.resize(r.uniform(lo, hi, (3, 4)).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        return g + cv2.resize(r.normal(0, r.uniform(0, 8), (H // 4, W // 4)).astype(np.float32), (W, H))

    def lattice(self, r, H, W):
        """crate / grating like structure: bright bars, dark holes showing something behind, optional printed text"""
        D = int(np.hypot(H, W)) + 8
        px, py = r.uniform(40, 260, 2)
        bx, by = r.uniform(0.15, 0.6, 2)
        rad = int(r.uniform(0, 14))
        holes = np.zeros((D, D), np.uint8)
        jit = r.uniform(0, 0.15)
        for y in np.arange(-py, D, py):
            off = px / 2 if r.random() < 0.25 else 0
            for x in np.arange(-px, D, px):
                if r.random() < 0.06:
                    continue
                a = int(x + off + px * bx / 2 + r.uniform(-jit, jit) * px)
                b = int(y + py * by / 2)
                cv2.rectangle(holes, (a, b), (int(a + px * (1 - bx)), int(b + py * (1 - by))), 255, -1)
        if rad > 1:
            holes = cv2.GaussianBlur(holes, (0, 0), rad / 2)
            holes = ((holes > 127) * 255).astype(np.uint8)
        M = cv2.getRotationMatrix2D((D / 2, D / 2), r.choice([0, 90]) + r.normal(0, 8), r.uniform(0.8, 1.3))
        M[:, 2] += r.uniform(-60, 60, 2) - (D - np.array([W, H])) / 2
        holes = cv2.warpAffine(holes, M, (W, H), borderMode=cv2.BORDER_REFLECT).astype(np.float32) / 255
        bar = self.plain(r, H, W) * r.uniform(0.6, 1.3) + 20
        back = self.natural(r, H, W) * r.uniform(0.1, 0.8)
        edge = cv2.GaussianBlur(holes, (0, 0), r.uniform(1, 4))
        rim = np.abs(cv2.Sobel(edge, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(edge, cv2.CV_32F, 0, 1))
        im = bar * (1 - holes) + back * holes + rim * r.uniform(-120, 160)
        for _ in range(r.integers(0, 4)):
            t = "".join(chr(c) for c in r.integers(65, 123, r.integers(2, 9)))
            tm = np.zeros((H, W), np.uint8)
            cv2.putText(
                tm,
                t,
                (int(r.uniform(0, W)), int(r.uniform(0, H))),
                int(r.integers(0, 4)),
                float(r.uniform(0.8, 3)),
                255,
                int(r.integers(2, 8)),
            )
            tm = tm.astype(np.float32) / 255
            im = im * (1 - tm) + r.uniform(0, 255) * tm
        return im

    def scene(self, r, H, W, inside):
        u = r.random()
        f = (
            (self.plain if u < 0.55 else self.natural)
            if inside
            else (self.lattice if u < 0.5 else self.natural if u < 0.85 else self.plain)
        )
        im = f(r, H, W)
        c = r.uniform(0.4, 1.3)
        m = r.uniform(20, 190)
        return (im - im.mean()) * c + m

    def __call__(self, gray, name, r):
        H, W = gray.shape
        g = gray.astype(np.float32)
        p = f"{self.mask_dir}/{os.path.splitext(name)[0]}.png"
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if m is None:
            return gray
        if m.shape != (H, W):
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
        a = cv2.GaussianBlur(m, (3, 3), 0).astype(np.float32) / 255
        obj, bg = g, g
        if r.random() < self.p_obj:
            x = np.clip(g / 255, 0, 1) ** np.exp(r.uniform(-0.9, 0.9))
            k = np.exp(r.uniform(-1.2, 0.7))
            x = x * k
            if r.random() < 0.35:
                # stronger highlights
                x = x + r.uniform(0.5, 2) * np.clip(x - np.quantile(x[m > 0], 0.8) if (m > 0).any() else 0, 0, 1)
            if r.random() < 0.25:
                # faint texture / reflections
                x = x * (1 + r.uniform(0.1, 0.35) * (self.natural(r, H, W) / 127 - 1))
            obj = x * 255
        if r.random() < self.p_bg:
            pts = cv2.findNonZero(m)
            hull = np.zeros((H, W), np.uint8)
            if pts is not None:
                box = cv2.boxPoints(cv2.minAreaRect(pts))
                c = box.mean(0)
                box = c + (box - c) * r.uniform(1.03, 1.35, (1, 2)) + r.normal(0, 6, (4, 2))
                cv2.fillConvexPoly(hull, box.astype(np.int32), 255)
            out_, in_ = self.scene(r, H, W, False), self.scene(r, H, W, True)
            shade = np.clip(g / (np.median(g[m == 0]) + 1e-3) if (m == 0).any() else 1, 0.2, 1.6)
            if r.random() < 0.7:
                in_ = in_ * shade  # keep contact shadows of the render on the floor
            h = (hull > 0).astype(np.float32)
            new = out_ * (1 - h) + in_ * h
            if pts is not None and r.random() < 0.75:
                rim = np.zeros((H, W), np.uint8)
                cv2.polylines(rim, [box.astype(np.int32)], True, 255, int(r.uniform(6, 46)))
                rim = cv2.GaussianBlur(rim, (0, 0), r.uniform(0.6, 4)).astype(np.float32) / 255
                new = new * (1 - rim) + r.uniform(20, 245) * rim
            w = 1.0 if r.random() < 0.7 else r.uniform(0.3, 1)
            bg = new * w + g * (1 - w)
        return np.clip(obj * a + bg * (1 - a), 0, 255).astype(np.uint8)


def install(mask_dir, bg_dir):
    """Hook RF-DETR's COCO dataset: only images below a 'train' folder are randomised."""
    import torch
    from PIL import Image
    from rfdetr.datasets.coco import CocoDetection

    dr = DomainRand(mask_dir, bg_dir)
    orig = CocoDetection._decode_image

    def decode(self, image_id):
        img, sc = orig(self, image_id)
        if os.path.basename(str(self.root).rstrip("/")) != "train":
            return img, sc
        r = np.random.default_rng(int(torch.randint(2**62, (1,))))
        out = dr(np.asarray(img.convert("L")), os.path.basename(str(self._image_path(image_id))), r)
        return Image.fromarray(out).convert("RGB"), sc

    CocoDetection._decode_image = decode
    print("domain randomisation active:", len(dr.bgs), "backgrounds", flush=True)


if __name__ == "__main__":
    import sys
    import json
    import time

    mask_dir, bg_dir, img_dir, out = sys.argv[1:5]
    dr = DomainRand(mask_dir, bg_dir)
    r = np.random.default_rng(3)
    have = sorted(glob.glob(mask_dir + "/*.png"))
    have = [have[i] for i in r.choice(len(have), 12, replace=False)]
    T = []
    t = 0
    ann = json.load(open(img_dir + "/_annotations.coco.json"))
    idx = {i["file_name"]: i["id"] for i in ann["images"]}
    need = {idx[os.path.basename(p)[:-4] + ".jpg"] for p in have}
    B = {}
    for a in ann["annotations"]:
        if a["image_id"] in need and not a["ignore"]:
            B.setdefault(a["image_id"], []).append(a)
    for k, p in enumerate(have):
        n = os.path.basename(p)[:-4] + ".jpg"
        g = cv2.imread(f"{img_dir}/{n}", 0)
        s = time.time()
        im = dr(g, n, r)
        t += time.time() - s
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        if k < 3:
            for a in B.get(idx[n], []):
                x, y, w, h = map(int, a["bbox"])
                cv2.rectangle(im, (x, y), (x + w, y + h), (0, 255, 0), 2)
        T.append(cv2.resize(im, (640, 480)))
    cv2.imwrite(out, np.vstack([np.hstack(T[i : i + 4]) for i in range(0, 12, 4)]), [cv2.IMWRITE_JPEG_QUALITY, 82])
    print(f"{t / 12 * 1000:.0f} ms per image")
