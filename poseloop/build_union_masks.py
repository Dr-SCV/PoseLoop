import collections
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
import cv2
import numpy as np

cv2.setNumThreads(1)
src, out, nw = sys.argv[1], sys.argv[2], int(sys.argv[3])
os.makedirs(out, exist_ok=True)


def work(args):
    scene, items = args
    z = zipfile.ZipFile(src)
    n = 0
    for im, names in items.items():
        p = f"{out}/{scene}_{im}.png"
        if os.path.exists(p):
            continue
        u = None
        for nm in names:
            m = cv2.imdecode(np.frombuffer(z.read(nm), np.uint8), cv2.IMREAD_GRAYSCALE)
            u = m if u is None else cv2.max(u, m)
        cv2.imwrite(p, (u > 0).astype(np.uint8) * 255, [cv2.IMWRITE_PNG_BILEVEL, 1])
        n += 1
    return scene, n


if __name__ == "__main__":
    G = collections.defaultdict(lambda: collections.defaultdict(list))
    for n in zipfile.ZipFile(src).namelist():
        q = n.split("/")
        if len(q) >= 4 and q[-2] == "mask_visib" and n.endswith(".png"):
            G[q[-3]][q[-1].split("_")[0]].append(n)
    print(len(G), "scenes", sum(map(len, G.values())), "images", flush=True)
    with ProcessPoolExecutor(nw) as ex:
        for s, n in ex.map(work, [(s, dict(v)) for s, v in sorted(G.items())]):
            print(s, n, flush=True)
