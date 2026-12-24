# PoseLoop: 2D and 6D Detection for Industrial Bin Picking with Pose in the Loop

**PoseLoop** detects industrial parts and estimates their 6D poses on **BOP-Industrial** (`IPD`, `XYZ-IBD`, `ITODD-MV`). A detector trained **only on synthetic images** proposes boxes, a pose network refines every box, and the pose is then fed back: the CAD model projected at the estimated pose replaces the box and re-scores the detection. **PoseLoop-MV** does this in all calibrated views of a scene and lets the poses vote in 3D.

---

## Leaderboard Results (BOP-Industrial)

Best ranks on the official [BOP leaderboards](https://bop.felk.cvut.cz/leaderboards/) with the date they were recorded. Ranks count only methods with results on all three datasets. The boards are live and ranks change as new methods are submitted, so follow the links for current standings.

| Task | Method | Views | Best rank (as of 2026-12-20) | Mean AP | IPD | XYZ-IBD | ITODD-MV |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [Track 9: 2D detection of seen objects](https://bop.felk.cvut.cz/leaderboards/detection-bop22/bop-industrial/) | `PoseLoop-MV` | multi | **#1** of 6 | **0.820** | **0.894** | **0.861** | 0.704 |
| | `PoseLoop` | single | **#2** of 6, **best single-view** | **0.783** | 0.791 | 0.852 | 0.704 |
| [Track 8: 6D detection of seen objects](https://bop.felk.cvut.cz/leaderboards/pose-detection-bop24/bop-industrial/) | `PoseLoop-MV` | multi | **#2** of 13 | **0.864** | 0.937 | 0.845 | 0.811 |
| | `PoseLoop` | single | #7 of 13, **best single-view** | **0.807** | 0.827 | 0.782 | 0.811 |

The best other methods on that day: Track 9 GDET 0.754, Track 8 MOPEE 0.898 (multi-view). Best single-view method besides ours on Track 8: FRTPose-WAPR.v2 0.770.

![Track 9 on 2026-12-20](assets/leaderboard/2026-12-20_track9_2d_detection.png)

<details><summary>Track 8 on 2026-12-20</summary>

![Track 8 on 2026-12-20](assets/leaderboard/2026-12-20_track8_6d_detection.png)

</details>

Both pictures show the leaderboard pages saved on 2026-12-20 at 23:44 UTC.

Notes:
- The Track 9 board has no column for the number of views. `PoseLoop-MV` uses all listed views of a scene and their given calibration; `PoseLoop` uses one image. "Best single-view" on Track 9 is therefore our reading of the method descriptions.
- On ITODD-MV only one view has a depth map, so both methods submit the same single-view result there.
- Times are not reported for sets that were processed next to other jobs. On an otherwise idle RTX A6000 the single-view chain took 1.21 s per ITODD-MV image.

---

## Method

```text
Training (synthetic images only, one RF-DETR Large per dataset)
  IPD        rendered parts cut out with their masks, pasted at sensor scale onto random scenes
  XYZ-IBD    official PBR images
  ITODD-MV   official PBR images + random backgrounds ─► + 30,000 own Blender renders of the CAD models

Single view: PoseLoop
  image + overlapping crops ─► RF-DETR ─► box ─► WAPR, 12 start poses on RGB-D
     6D: among the start poses whose projection fits the box, the best scored one
     2D: the CAD model projected at that pose replaces the box (IoU > 0.6); score = detection x pose score

Multi-view: PoseLoop-MV
  all start poses of all views ─► scene frame ─► symmetry-aware voting ─► supporters averaged, removed, repeat
  ─► fused 6D poses ─► projected into the target image: amodal 2D boxes
```

- **Pose in the loop for 2D detection.** The BOP ground-truth box covers the hidden parts of an object as well. A detector has to guess them; a pose knows them. On real validation images the 2D AP rises from 0.772 to 0.849 (XYZ-IBD) and from 0.549 to 0.835 (IPD).
- **All start poses vote.** Fusion does not take the best pose of each view but every refined start pose, weighted by detection score, pose score and agreement with the box. A pose that is second best in every view can win. On 44 real validation images of IPD the 6D AP rises from 0.865 (single view) to 0.953.
- **Layout-matched renders.** For ITODD-MV we rendered parts on dark boards with light near the camera. With the detector fine-tuned on them, the test scores went from 0.574 to 0.704 (2D) and from 0.710 to 0.811 (6D).

### Data and tuning

- Training uses synthetic images only: the official PBR images and our own renders. COCO val2017 and DTD images serve as backgrounds.
- Real validation images were used to select checkpoints and inference settings and to choose the layout of the renders, so the validation numbers above are slightly optimistic. No test image was used for training or tuning.
- WAPR is used with its published weights, without retraining.

---

## Installation

Tested with Python 3.11, PyTorch 2.7 (CUDA 12.6) and one RTX A6000 (48 GB).

```bash
git clone https://github.com/Dr-SCV/PoseLoop.git && cd PoseLoop
pip install -r requirements.txt          # torch for your CUDA version first; nvdiffrast from its repository
bash scripts/setup_third_party.sh        # WAPR (+ a small memory patch) and bop_toolkit at the versions we used
hf auth login                            # the WAPR weights need an accepted licence on Hugging Face
```

Extract the BOP-Industrial archives to `bop_data/{ipd,xyzibd,itoddmv}/{models,train_pbr,val,test}`. `BOP_PATH` and `POSELOOP_WORK` change the locations of the datasets and of all outputs.

## Usage

```bash
# 1. training sets
bash scripts/prepare_data.sh backgrounds
bash scripts/prepare_data.sh xyzibd
bash scripts/prepare_data.sh ipd
bash scripts/prepare_data.sh itoddmv /path/to/itoddmv_train_pbr.zip
bash scripts/prepare_data.sh itoddmv_renders      # Blender (bpy), 30,000 images

# 2. detectors: outputs/weights/<dataset>.pth
for ds in xyzibd ipd itoddmv; do bash scripts/train_detectors.sh $ds; done

# 3. submission files: outputs/submissions/
bash scripts/run_single_view.sh xyzibd ipd itoddmv
bash scripts/run_multi_view.sh xyzibd ipd itoddmv

# official scores on the real validation images
SPLIT=val bash scripts/run_single_view.sh xyzibd && bash scripts/evaluate.sh 6d xyzibd
```

The detector weights are not part of the repository. Our XYZ-IBD entry uses the weights after the first training epoch, the IPD entry those after the fourth.

## Repository Structure

```text
poseloop/
├── build_det_cache.py make_det_split.py merge_coco.py            PBR images -> COCO training sets
├── build_inst_maps.py build_union_masks.py prepare_backgrounds.py masks and backgrounds
├── composite_rand.py domain_rand.py train_detector.py            randomisation, RF-DETR training
├── render_itodd.py label_itodd.py build_itodd_mix.py             own ITODD-MV renders
├── infer_single_view.py                                          PoseLoop
├── infer_views.py fuse_views.py boxes_from_views.py write_multi_view.py   PoseLoop-MV
└── geometry.py make_val_targets.py check_submission.py paths.py
scripts/   prepare_data.sh train_detectors.sh run_single_view.sh run_multi_view.sh evaluate.sh setup_third_party.sh
patches/   wapr_box_only.patch
```

## License and Credits

Our code is released under the **MIT License** (see [LICENSE](LICENSE)). It builds on the work of others, which keeps its own licenses and is not redistributed here: [WAPR](https://github.com/WangYuLin-SEU/WAPR) (Wang et al., ECCV 2026; weights for non-commercial use only) and [RF-DETR](https://github.com/roboflow/rf-detr). Merging the detections of overlapping crops follows Crop & Fuse (Huang et al., ICCV Workshops 2025). Please cite these works as well when you use this code.

## Citation

```bibtex
@misc{poseloop_2026,
  title        = {PoseLoop: 2D and 6D Detection for Industrial Bin Picking with Pose in the Loop},
  author       = {Dr-SCV},
  year         = {2026},
  howpublished = {\url{https://github.com/Dr-SCV/PoseLoop}}
}
```
