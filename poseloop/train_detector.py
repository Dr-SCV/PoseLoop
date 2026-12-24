"""Fine-tune RF-DETR on one BOP-Industrial dataset (synthetic PBR train, real val for model selection only)."""

import argparse

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--res", type=int, default=1152)
ap.add_argument("--bs", type=int, default=4)
ap.add_argument("--accum", type=int, default=4)
ap.add_argument("--epochs", type=int, default=12)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--flip", type=int, default=1)
ap.add_argument("--resume", default=None)
ap.add_argument("--init", default=None, help="start from these fine-tuned weights")
ap.add_argument("--domain_rand", nargs=2, default=None, metavar=("MASKS", "BACKGROUNDS"))
ap.add_argument(
    "--crop",
    nargs=4,
    type=float,
    default=None,
    metavar=("P", "MIN_FRACTION", "W", "H"),
    help="random zoomed crop with the aspect ratio of the image",
)
ap.add_argument("--composite", nargs=6, default=None, metavar=("INST", "BACKGROUNDS", "W", "H", "SMIN", "SMAX"))
a = ap.parse_args()
from rfdetr import RFDETRLarge

if a.domain_rand:
    import domain_rand

    domain_rand.install(*a.domain_rand)
if a.composite:
    import composite_rand

    composite_rand.install(*a.composite)
ap_crop = a.crop  # zoomed crops, so that Crop & Fuse inference sees the object sizes it was trained on
# strong photometric randomisation: the test domain is real monochrome industrial imagery
aug = {
    "RandomBrightnessContrast": {"brightness_limit": [-0.5, 0.3], "contrast_limit": 0.4, "p": 0.7},
    "RandomGamma": {"gamma_limit": [50, 180], "p": 0.5},
    "GaussNoise": {"std_range": [0.01, 0.06], "p": 0.4},
    "OneOf": {
        "transforms": [{"GaussianBlur": {"blur_limit": [3, 7], "p": 1.0}}, {"MotionBlur": {"blur_limit": 7, "p": 1.0}}],
        "p": 0.25,
    },
    "CLAHE": {"clip_limit": 3.0, "p": 0.15},
    "ImageCompression": {"quality_range": [60, 95], "p": 0.2},
}
if a.flip:
    aug = {"HorizontalFlip": {"p": 0.5}, "VerticalFlip": {"p": 0.5}, **aug}
if ap_crop:
    p, f, W, H = ap_crop
    aug = {
        "RandomSizedCrop": {
            "min_max_height": [int(f * H), int(H)],
            "height": int(H),
            "width": int(W),
            "w2h_ratio": W / H,
            "p": p,
        },
        **aug,
    }
kw = {}
if a.init:
    import json

    kw = dict(
        pretrain_weights=a.init,
        num_classes=len(json.load(open(a.data + "/train/_annotations.coco.json"))["categories"]),
    )
m = RFDETRLarge(resolution=a.res, positional_encoding_size=a.res // 16, **kw)
m.train(
    dataset_dir=a.data,
    output_dir=a.out,
    epochs=a.epochs,
    batch_size=a.bs,
    grad_accum_steps=a.accum,
    lr=a.lr,
    lr_encoder=a.lr * 1.5,
    num_workers=a.workers,
    aug_config=aug,
    multi_scale=False,
    use_ema=True,
    warmup_epochs=0.5,
    lr_scheduler="cosine",
    checkpoint_interval=1,
    eval_max_dets=100,
    log_per_class_metrics=True,
    tensorboard=True,
    progress_bar="tqdm",
    seed=0,
    resume=a.resume,
    augmentation_backend="albumentations",
)
