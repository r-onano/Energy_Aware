# Datasets

No dataset is redistributed in this repository. Each dataset must be obtained from its provider under its own license or terms
of use and placed under `data/` (git-ignored). The adapters are in `src/ea710/datasets.py` and `src/ea710/kitti_tracking.py`.

| Dataset | Used for | Obtain from | Expected layout |
|---|---|---|---|
| KITTI multi-object tracking, training split (21 sequences) | Primary temporal scheduling evaluation (10 Hz) | https://www.cvlibs.net/datasets/kitti/eval_tracking.php: left color images (`image_02`) and tracking labels (`label_02`) | `data/kitti_tracking/training/image_02/<seq>/<frame>.png`, `data/kitti_tracking/training/label_02/<seq>.txt` |
| nuScenes v1.0-mini (10 scenes) | Policy transfer, CAM_FRONT key frames (2 Hz) | https://www.nuscenes.org/nuscenes#download: "Mini" (`v1.0-mini.tgz`), after accepting the terms of use | `data/nuscenes/v1.0-mini/v1.0-mini/*.json` (tables) and `data/nuscenes/v1.0-mini/samples/CAM_FRONT/*.jpg` |
| BDD100K 100K images, validation split | Detector-level robustness by time of day and weather (single frames; no scheduling) | https://bdd-data.berkeley.edu/: 100K images and the corresponding 100K labels (per-image JSON) | `data/bdd100k/bdd100k_images_100k/100k/val/<name>.jpg`, `data/bdd100k/bdd100k_labels/100k/val/<name>.json` |

## Notes
- **Ontology.** All datasets are mapped to two classes: *vehicle* and *person*. Categories that the COCO classes of the detectors cannot represent are ignore regions: bicycles, motorcycles, trailers and "other" classes.
- **Critical objects.**
  - KITTI and nuScenes use 3D depth: persons, plus vehicles closer than 20 m.
  - BDD100K has no 3D labels, so the BDD100K analysis reports person recall.
  - A 2D size proxy (`results/E09a_size_proxy`) exists but requires camera-specific rescaling; see the report.
- **Unused adapters.**
  - A BDD100K MOT 2020 (ordered sequence) adapter is included, but MOT labels were not used in the reported experiments.
  - A Waymo Open Dataset v2 adapter is included but is **untested on real data**; its schema test is skipped unless `pyarrow` is installed.
- **Sequence integrity.** Only genuine ordered sequences are used for temporal scheduling. Unrelated frames are never concatenated.
