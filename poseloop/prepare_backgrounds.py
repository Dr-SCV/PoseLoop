"""Gray copies of generic natural images for background randomisation. usage: prepare_backgrounds.py src_dir out_dir"""

import glob
import sys
import cv2

src, out = sys.argv[1:3]
cv2.setNumThreads(2)
n = 0
for p in sorted(glob.glob(src + "/**/*.jpg", recursive=True)):
    im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if im is None or min(im.shape) < 200:
        continue
    s = 720 / min(im.shape)
    im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    cv2.imwrite(f"{out}/{'dtd' if '/dtd/' in p else 'coco'}_{n:06d}.jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    n += 1
print(n, "backgrounds")
