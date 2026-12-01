"""KITTI multi-object tracking (training split) adapter with a common evaluation ontology.

The KITTI tracking benchmark provides 21 ordered training sequences captured at 10 Hz,
which is what temporal scheduling needs (unlike the KITTI 2D object benchmark used in
the Fall 2025 prototype, whose images are independent frames).

Label format (one line per object, per frame), see KITTI devkit readme:
frame track_id type truncated occluded alpha x1 y1 x2 y2 h w l X Y Z rotation_y
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np

# Common ontology. Index 0 = vehicle, 1 = person.
ONTOLOGY = ("vehicle", "person")
KITTI_TO_ONT = {
    "Car": 0, "Van": 0, "Truck": 0, "Tram": 0,
    "Pedestrian": 1, "Person_sitting": 1, "Cyclist": 1,
}
KITTI_IGNORE = {"Misc", "DontCare"}  # treated as ignore regions
# COCO class ids used by Ultralytics COCO-pretrained detectors
COCO_TO_ONT = {2: 0, 5: 0, 7: 0, 6: 0,  # car, bus, truck, train -> vehicle
               0: 1}                     # person -> person

# Evaluation protocol constants
MIN_BOX_HEIGHT = 25.0     # px; smaller GT boxes are "ignore" (KITTI moderate uses 25 px)
MAX_OCCLUSION = 2         # 0 visible, 1 partly, 2 largely occluded, 3 unknown
CRITICAL_VEHICLE_RANGE_M = 20.0  # vehicles closer than this (camera Z) are critical


@dataclass
class FrameGT:
    boxes: np.ndarray        # (N,4) xyxy, evaluable GT only
    classes: np.ndarray      # (N,) ontology index
    critical: np.ndarray     # (N,) bool
    track_ids: np.ndarray    # (N,)
    depth: np.ndarray        # (N,) camera Z in metres
    ignore_boxes: np.ndarray  # (M,4) ignore regions (DontCare/Misc/too small/occluded)
    ignore_classes: np.ndarray  # (M,) ontology index or -1 for class-agnostic regions


@dataclass
class Sequence:
    seq_id: str
    image_dir: Path
    n_frames: int
    gt: Dict[int, FrameGT] = field(default_factory=dict)

    def image_path(self, frame: int) -> Path:
        return self.image_dir / f"{frame:06d}.png"


def _empty_gt() -> FrameGT:
    z4 = np.zeros((0, 4), dtype=np.float32)
    zi = np.zeros((0,), dtype=np.int64)
    return FrameGT(z4, zi, zi.astype(bool), zi, zi.astype(np.float32), z4.copy(), zi.copy())


def parse_label_file(path: Path) -> Dict[int, FrameGT]:
    rows: Dict[int, dict] = {}
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) < 17:
            continue
        fr, tid, typ = int(p[0]), int(p[1]), p[2]
        occ = int(p[4])
        x1, y1, x2, y2 = map(float, p[6:10])
        z = float(p[15])
        d = rows.setdefault(fr, {"b": [], "c": [], "k": [], "t": [], "z": [], "ib": [], "ic": []})
        if typ in KITTI_IGNORE:
            d["ib"].append([x1, y1, x2, y2]); d["ic"].append(-1)
            continue
        if typ not in KITTI_TO_ONT:
            continue
        c = KITTI_TO_ONT[typ]
        if (y2 - y1) < MIN_BOX_HEIGHT or occ > MAX_OCCLUSION:
            d["ib"].append([x1, y1, x2, y2]); d["ic"].append(c)
            continue
        crit = (c == 1) or (z < CRITICAL_VEHICLE_RANGE_M)
        d["b"].append([x1, y1, x2, y2]); d["c"].append(c); d["k"].append(crit)
        d["t"].append(tid); d["z"].append(z)
    out = {}
    for fr, d in rows.items():
        out[fr] = FrameGT(
            np.asarray(d["b"], np.float32).reshape(-1, 4), np.asarray(d["c"], np.int64),
            np.asarray(d["k"], bool), np.asarray(d["t"], np.int64), np.asarray(d["z"], np.float32),
            np.asarray(d["ib"], np.float32).reshape(-1, 4), np.asarray(d["ic"], np.int64))
    return out


def load_sequences(root: str | Path) -> List[Sequence]:
    root = Path(root)
    lab_dir = root / "training" / "label_02"
    img_root = root / "training" / "image_02"
    seqs = []
    for lf in sorted(lab_dir.glob("*.txt")):
        sid = lf.stem
        gt = parse_label_file(lf)
        img_dir = img_root / sid
        if img_dir.exists():
            n = len(list(img_dir.glob("*.png")))
        else:
            n = (max(gt) + 1) if gt else 0
        s = Sequence(sid, img_dir, n, gt)
        for f in range(n):
            s.gt.setdefault(f, _empty_gt())
        seqs.append(s)
    return seqs
