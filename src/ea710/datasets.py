"""Unified driving-dataset interface for cross-dataset evaluation (CSCI 710, E09+).

Every adapter returns a list of `DrivingSequence` objects. Each sequence holds one genuine, temporally ordered camera stream
and a per-frame `FrameGTX` (a superset of `kitti_tracking.FrameGT`), so the existing metrics, simulator and MDP code work
unchanged. Dataset-specific annotations are preserved in `FrameGTX.types` (original category names) and in sequence/frame
metadata (weather, time of day, scene, ...).

Common ontology (identical to KITTI): 0 = vehicle, 1 = person. Categories that the COCO-pretrained detectors
cannot represent with the mapped COCO classes (bicycles, motorcycles, trailers, construction vehicles, ...) become same-class or
class-agnostic IGNORE regions, so they are neither misses nor false positives.

Scale normalisation: "too small" is defined in detector-input pixels, not image pixels. KITTI's 25 px moderate threshold on a
1242-px-wide image becomes 25*640/1242 = 12.9 px in the 640-px-wide network input. The same input-pixel threshold is applied to
every dataset (`min_box_height_px`).

Critical objects: there are TWO explicitly named definitions, and they must not be compared with each other.
  * "depth20"  - every evaluable person + every evaluable vehicle with camera depth Z < 20 m (needs 3D labels: KITTI, nuScenes).
  * "size-proxy" - every evaluable person + every evaluable vehicle whose box height / image width >= SIZE_PROXY_HW
                 (2D-only datasets such as BDD100K). It is calibrated and validated against depth20 on KITTI (E09a) and
                 cross-checked on nuScenes when available. KITTI can be scored under both definitions, so like-for-like
                 comparisons with BDD100K use KITTI's size-proxy numbers.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .kitti_tracking import FrameGT, Sequence, load_sequences as _load_kitti

INPUT_WIDTH = 640
MIN_INPUT_BOX_HEIGHT = 25.0 * INPUT_WIDTH / 1242.0       # = 12.88 px in the detector input (KITTI moderate, rescaled)
SIZE_PROXY_HW = 0.0435  # vehicle box height / image width; replaced by the E09a-calibrated value (see CRITICAL_PROXY_FILE)
CRITICAL_PROXY_FILE = Path(__file__).resolve().parents[2] / "results" / "E09a_size_proxy" / "calibration.json"


def size_proxy_threshold() -> float:
    """Calibrated threshold (box height / image width) if E09a has run, else the a-priori pinhole value
    (KITTI f=721 px, W=1242 px, vehicle height 1.5 m at 20 m: 721*1.5/20/1242 = 0.0435)."""
    if CRITICAL_PROXY_FILE.exists():
        return float(json.loads(CRITICAL_PROXY_FILE.read_text())["threshold_h_over_w"])
    return SIZE_PROXY_HW


def min_box_height_px(image_width: int) -> float:
    return MIN_INPUT_BOX_HEIGHT * image_width / INPUT_WIDTH


@dataclass
class FrameGTX(FrameGT):
    types: Optional[np.ndarray] = None       # (N,) original category name of each evaluable object
    crit_rule: str = ""                      # "depth20" | "size-proxy"


@dataclass
class DrivingSequence(Sequence):
    dataset: str = ""
    split: str = ""
    fps: float = 10.0
    image_size: tuple = (0, 0)               # (W, H)
    frame_paths: List[Path] = field(default_factory=list)
    meta: Dict[str, str] = field(default_factory=dict)          # sequence-level metadata (weather, timeofday, scene, location...)
    frame_meta: Dict[int, Dict[str, str]] = field(default_factory=dict)

    def image_path(self, frame: int) -> Path:
        return self.frame_paths[frame] if self.frame_paths else super().image_path(frame)


def _empty(rule):
    z4 = np.zeros((0, 4), np.float32); zi = np.zeros(0, np.int64)
    return FrameGTX(z4, zi, zi.astype(bool), zi, zi.astype(np.float32), z4.copy(), zi.copy(), np.zeros(0, object), rule)


def _build(objs, ignores, rule, img_w, depth_known):
    """objs: list of dict(box, cls, type, tid, depth) of evaluable candidates; ignores: list of (box, cls or -1)."""
    thr = size_proxy_threshold()
    b, c, k, t, z, ty = [], [], [], [], [], []
    ib, ic = [list(x[0]) for x in ignores], [x[1] for x in ignores]
    for o in objs:
        x1, y1, x2, y2 = o["box"]
        if (y2 - y1) < min_box_height_px(img_w) or o.get("ignore", False):
            ib.append([x1, y1, x2, y2]); ic.append(o["cls"]); continue
        if rule == "depth20":
            crit = o["cls"] == 1 or (depth_known and o["depth"] < 20.0)
        else:
            crit = o["cls"] == 1 or ((y2 - y1) / img_w >= thr)
        b.append([x1, y1, x2, y2]); c.append(o["cls"]); k.append(bool(crit)); t.append(o.get("tid", -1))
        z.append(o.get("depth", np.nan)); ty.append(o["type"])
    if not b and not ib:
        return _empty(rule)
    return FrameGTX(np.asarray(b, np.float32).reshape(-1, 4), np.asarray(c, np.int64), np.asarray(k, bool),
                    np.asarray(t, np.int64), np.asarray(z, np.float32), np.asarray(ib, np.float32).reshape(-1, 4),
                    np.asarray(ic, np.int64), np.asarray(ty, object), rule)


# =========================================================================== KITTI tracking
def load_kitti(root="data/kitti_tracking", critical="depth20") -> List[DrivingSequence]:
    """KITTI tracking training split. critical='depth20' reproduces E01-E08 exactly (the original FrameGT objects are kept,
    only re-wrapped); critical='size-proxy' re-derives the critical flag from 2D box size for like-for-like comparisons."""
    out = []
    thr = size_proxy_threshold()
    for s in _load_kitti(root):
        gt = {}
        for f, g in s.gt.items():
            crit = g.critical.copy()
            if critical == "size-proxy":
                crit = (g.classes == 1) | (((g.boxes[:, 3] - g.boxes[:, 1]) / 1242.0) >= thr)
            gt[f] = FrameGTX(g.boxes, g.classes, crit, g.track_ids, g.depth, g.ignore_boxes, g.ignore_classes,
                             np.full(len(g.classes), "", object), critical)
        out.append(DrivingSequence(s.seq_id, s.image_dir, s.n_frames, gt, dataset="kitti_tracking", split="training",
                                   fps=10.0, image_size=(1242, 375), meta=dict(location="Karlsruhe", timeofday="daytime")))
    return out


# =========================================================================== BDD100K MOT 2020 (box tracking)
BDD_VEHICLE = {"car", "truck", "bus", "train"}
BDD_PERSON = {"pedestrian", "rider"}                 # BDD 'rider' boxes cover the rider only (unlike KITTI 'Cyclist')
BDD_IGNORE_CLS = {"other vehicle": 0, "trailer": 0, "other person": 1}
BDD_EXCLUDED = {"bicycle", "motorcycle", "traffic light", "traffic sign"}   # not representable by the mapped COCO classes


def load_bdd100k_mot(root="data/bdd100k", split="val", attributes_json: Optional[str] = None, videos: Optional[List[str]] = None,
                     critical="size-proxy") -> List[DrivingSequence]:
    """BDD100K MOT 2020 in Scalabel format: labels/box_track_20/<split>/<video>.json (list of frames) and
    images/track/<split>/<video>/<frame name>. Frames are annotated at 5 fps. Weather/timeofday/scene are taken from
    frame 'attributes' if present, else joined by video name from the 100K detection labels (`attributes_json`, e.g.
    labels/det_20/det_val.json), else 'unknown'. Crowd boxes are same-class ignore regions."""
    root = Path(root)
    lab_dir = root / "labels" / "box_track_20" / split
    img_root = root / "images" / "track" / split
    attr_by_video = {}
    if attributes_json and Path(attributes_json).exists():
        for fr in json.loads(Path(attributes_json).read_text()):
            vid = Path(fr["name"]).stem
            attr_by_video[vid] = {k: str(v) for k, v in (fr.get("attributes") or {}).items()}
    out = []
    files = sorted(lab_dir.glob("*.json"))
    if videos is not None:
        keep = set(videos); files = [f for f in files if f.stem in keep]
    for lf in files:
        frames = json.loads(lf.read_text())
        frames = sorted(frames, key=lambda fr: fr["frameIndex"])
        vid = frames[0].get("videoName", lf.stem) if frames else lf.stem
        paths, gt, fmeta = [], {}, {}
        W = H = None
        for i, fr in enumerate(frames):
            p = img_root / vid / fr["name"]; paths.append(p)
            W, H = fr.get("width", 1280), fr.get("height", 720)
            objs, ign = [], []
            for lab in fr.get("labels") or []:
                cat = lab.get("category"); b2 = lab.get("box2d")
                if b2 is None or cat in BDD_EXCLUDED:
                    continue
                box = [b2["x1"], b2["y1"], b2["x2"], b2["y2"]]
                at = lab.get("attributes") or {}
                if cat in BDD_IGNORE_CLS:
                    ign.append((box, BDD_IGNORE_CLS[cat])); continue
                if cat not in BDD_VEHICLE and cat not in BDD_PERSON:
                    continue
                cls = 0 if cat in BDD_VEHICLE else 1
                tid = int(lab["id"]) if str(lab.get("id", "")).isdigit() else -1
                objs.append(dict(box=box, cls=cls, type=cat, tid=tid, ignore=bool(at.get("crowd", False))))
            gt[i] = _build(objs, ign, critical, W, depth_known=False)
            fmeta[i] = {k: str(v) for k, v in (fr.get("attributes") or {}).items()}
        meta = dict(attr_by_video.get(vid, {}))
        for k in ("weather", "timeofday", "scene"):
            vals = {fm.get(k) for fm in fmeta.values() if fm.get(k)}
            if len(vals) == 1:
                meta[k] = vals.pop()
            meta.setdefault(k, "unknown")
        out.append(DrivingSequence(vid, img_root / vid, len(frames), gt, dataset="bdd100k_mot20", split=split, fps=5.0,
                                   image_size=(W or 1280, H or 720), frame_paths=paths, meta=meta, frame_meta=fmeta))
    return out


# =========================================================================== nuScenes (CAM_FRONT key frames)
NUS_VEHICLE_PREFIX = ("vehicle.car", "vehicle.truck", "vehicle.bus", "vehicle.emergency")
NUS_PERSON_PREFIX = ("human.pedestrian",)
NUS_IGNORE_PREFIX = {"vehicle.trailer": 0, "vehicle.construction": 0, "vehicle.bicycle": -1, "vehicle.motorcycle": -1}


def quat_to_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def box_corners(center, size_wlh, rot_q):
    """8 corners (3,8) of a nuScenes box: size = (width, length, height); x forward = length in the box frame."""
    w, l, h = size_wlh
    x = l / 2 * np.array([1, 1, 1, 1, -1, -1, -1, -1]); y = w / 2 * np.array([1, -1, -1, 1, 1, -1, -1, 1])
    z = h / 2 * np.array([1, 1, -1, -1, 1, 1, -1, -1])
    return quat_to_R(rot_q) @ np.vstack([x, y, z]) + np.asarray(center, float)[:, None]


def project_box_global_to_image(center, size_wlh, rot_q, ego_t, ego_q, cs_t, cs_q, K, img_w, img_h):
    """Returns (box xyxy clipped to the image, camera-frame depth of the centre) or None if not in front / not visible."""
    c = box_corners(center, size_wlh, rot_q)
    c = quat_to_R(ego_q).T @ (c - np.asarray(ego_t, float)[:, None])          # global -> ego
    c = quat_to_R(cs_q).T @ (c - np.asarray(cs_t, float)[:, None])            # ego -> camera
    ctr = quat_to_R(cs_q).T @ (quat_to_R(ego_q).T @ (np.asarray(center, float) - np.asarray(ego_t, float)) - np.asarray(cs_t, float))
    if ctr[2] <= 0.1 or (c[2] > 0.1).sum() == 0:
        return None
    c = c[:, c[2] > 0.1]
    p = np.asarray(K, float) @ c; p = p[:2] / p[2]
    x1, y1, x2, y2 = p[0].min(), p[1].min(), p[0].max(), p[1].max()
    x1, x2 = np.clip([x1, x2], 0, img_w); y1, y2 = np.clip([y1, y2], 0, img_h)
    if x2 - x1 < 1 or y2 - y1 < 1:
        return None
    return [float(x1), float(y1), float(x2), float(y2)], float(ctr[2])


def load_nuscenes(root="data/nuscenes", version="v1.0-mini", scenes: Optional[List[str]] = None, critical="depth20",
                  camera="CAM_FRONT") -> List[DrivingSequence]:
    """nuScenes from its JSON tables (no devkit dependency). One sequence per scene: the CAM_FRONT key frames (2 Hz, the only
    annotated camera frames). 3D boxes are projected to 2D (min/max of the in-front corners, clipped). Visibility bin 1 (0-40%)
    and boxes without lidar/radar points are same-class ignore regions. Bicycles/motorcycles (with or without rider) are
    class-agnostic ignore regions, avoiding the rider-vs-vehicle box ambiguity found for KITTI cyclists (validation, Sec. VIII)."""
    root = Path(root); T = root / version
    tab = {n: {r["token"]: r for r in json.loads((T / f"{n}.json").read_text())}
           for n in ["scene", "sample", "sample_data", "sample_annotation", "instance", "category", "calibrated_sensor",
                     "ego_pose", "sensor", "log", "visibility"]}
    cat_of_inst = {k: tab["category"][v["category_token"]]["name"] for k, v in tab["instance"].items()}
    sensor_of_cs = {k: tab["sensor"][v["sensor_token"]]["channel"] for k, v in tab["calibrated_sensor"].items()}
    cam_sd = {}
    for sd in tab["sample_data"].values():
        if sd.get("is_key_frame") and sensor_of_cs.get(sd["calibrated_sensor_token"]) == camera:
            cam_sd[sd["sample_token"]] = sd
    anns_by_sample: Dict[str, list] = {}
    for a in tab["sample_annotation"].values():
        anns_by_sample.setdefault(a["sample_token"], []).append(a)
    out = []
    for sc in sorted(tab["scene"].values(), key=lambda r: r["name"]):
        if scenes is not None and sc["name"] not in scenes:
            continue
        tok = sc["first_sample_token"]; paths, gt = [], {}; i = 0; W = H = None
        while tok:
            smp = tab["sample"][tok]; sd = cam_sd.get(tok)
            if sd is None:
                tok = smp["next"]; continue
            W, H = sd.get("width", 1600), sd.get("height", 900)
            cs = tab["calibrated_sensor"][sd["calibrated_sensor_token"]]; ep = tab["ego_pose"][sd["ego_pose_token"]]
            objs, ign = [], []
            for a in anns_by_sample.get(tok, []):
                cat = cat_of_inst[a["instance_token"]]
                pr = project_box_global_to_image(a["translation"], a["size"], a["rotation"], ep["translation"], ep["rotation"],
                                                 cs["translation"], cs["rotation"], cs["camera_intrinsic"], W, H)
                if pr is None:
                    continue
                box, depth = pr
                ig = [v for k, v in NUS_IGNORE_PREFIX.items() if cat.startswith(k)]
                if ig:
                    ign.append((box, ig[0])); continue
                if cat.startswith(NUS_VEHICLE_PREFIX):
                    cls = 0
                elif cat.startswith(NUS_PERSON_PREFIX):
                    cls = 1
                else:
                    continue
                vis = tab["visibility"].get(a.get("visibility_token", ""), {}).get("token", a.get("visibility_token", "4"))
                low = str(vis) == "1" or (a.get("num_lidar_pts", 1) + a.get("num_radar_pts", 0)) == 0
                objs.append(dict(box=box, cls=cls, type=cat, tid=hash(a["instance_token"]) % (2 ** 31), depth=depth, ignore=low))
            paths.append(root / sd["filename"]); gt[i] = _build(objs, ign, critical, W, depth_known=True); i += 1
            tok = smp["next"]
        log = tab["log"][sc["log_token"]]; desc = sc.get("description", "").lower()
        meta = dict(location=log.get("location", ""), description=sc.get("description", ""),
                    timeofday="night" if "night" in desc else "day", weather="rain" if "rain" in desc else "not-rain")
        out.append(DrivingSequence(sc["name"], root, len(paths), gt, dataset=f"nuscenes_{version}", split=version, fps=2.0,
                                   image_size=(W or 1600, H or 900), frame_paths=paths, meta=meta))
    return out


# =========================================================================== Waymo Open Dataset v2 (parquet) -- UNTESTED
def load_waymo_v2(root="data/waymo_v2", split="validation", camera_name=1, critical="size-proxy") -> List[DrivingSequence]:
    """Waymo Open Dataset v2.x parquet components camera_image, camera_box and stats (FRONT camera = 1; 10 Hz).
    Column names follow the v2 schema ('key.segment_context_name', '[CameraBoxComponent].box.center.x', ...).
    UNTESTED against real data (no access during this project); the unit test only checks the column mapping on a synthetic
    table. Waymo camera-box types: 1 vehicle, 2 pedestrian, 3 sign, 4 cyclist (cyclist boxes include the bicycle -> ignore)."""
    import pandas as pd
    root = Path(root) / split
    out = []
    for f in sorted((root / "camera_box").glob("*.parquet")):
        seg = f.stem; boxes = pd.read_parquet(f); boxes = boxes[boxes["key.camera_name"] == camera_name]
        stats_p = root / "stats" / f.name
        meta = {}
        if stats_p.exists():
            st = pd.read_parquet(stats_p)
            for k, col in [("timeofday", "[StatsComponent].time_of_day"), ("weather", "[StatsComponent].weather"),
                           ("location", "[StatsComponent].location")]:
                if col in st:
                    meta[k] = str(st[col].iloc[0])
        ts = sorted(boxes["key.frame_timestamp_micros"].unique()); gt = {}
        W, H = 1920, 1280
        for i, t in enumerate(ts):
            d = boxes[boxes["key.frame_timestamp_micros"] == t]; objs, ign = [], []
            for _, r in d.iterrows():
                cx, cy = r["[CameraBoxComponent].box.center.x"], r["[CameraBoxComponent].box.center.y"]
                w, h = r["[CameraBoxComponent].box.size.x"], r["[CameraBoxComponent].box.size.y"]
                box = [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]; ty = int(r["[CameraBoxComponent].type"])
                if ty == 1:
                    objs.append(dict(box=box, cls=0, type="vehicle", tid=-1))
                elif ty == 2:
                    objs.append(dict(box=box, cls=1, type="pedestrian", tid=-1))
                elif ty == 4:
                    ign.append((box, -1))
            gt[i] = _build(objs, ign, critical, W, depth_known=False)
        out.append(DrivingSequence(seg, root / "camera_image", len(ts), gt, dataset="waymo_v2", split=split, fps=10.0,
                                   image_size=(W, H), frame_paths=[], meta=meta))
    return out


LOADERS = {"kitti": load_kitti, "bdd100k_mot": load_bdd100k_mot, "nuscenes": load_nuscenes, "waymo_v2": load_waymo_v2}
