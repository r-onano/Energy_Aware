"""E02: cache detections of every candidate detector on every KITTI tracking training frame, plus
causal image features (computed from frame t and t-1 pixels only).

Output: results/E02_cache/<model>_<prec>/<seq>.npz with ragged arrays, and features/<seq>.npy.
Resumable: existing files are skipped.
Usage: .venv/bin/python scripts/e02_cache_predictions.py --out results/E02_cache --precisions fp16,fp32
"""
import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ea710.detectors import FAMILIES, make_detector  # noqa: E402
from ea710.features import image_features  # noqa: E402
from ea710.kitti_tracking import load_sequences  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--families", default="v11,v8,v5u")
ap.add_argument("--precisions", default="fp16"); ap.add_argument("--seqs", default="")
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
seqs = load_sequences("data/kitti_tracking")
if args.seqs:
    keep = set(args.seqs.split(",")); seqs = [s for s in seqs if s.seq_id in keep]
names = [(m, p) for f in args.families.split(",") for m in FAMILIES[f] for p in args.precisions.split(",")]
models = {(m, p): make_detector(m, p) for m, p in names}
(out / "features").mkdir(exist_ok=True)
log = open(out / "log.jsonl", "a")
for s in seqs:
    todo = [(m, p) for m, p in names if not (out / f"{m}_{p}" / f"{s.seq_id}.npz").exists()]
    feat_path = out / "features" / f"{s.seq_id}.npy"
    if not todo and feat_path.exists():
        continue
    t0 = time.time()
    acc = {k: {"boxes": [], "conf": [], "cls": [], "n": []} for k in todo}
    feats = []; prev = None
    for f in range(s.n_frames):
        img = cv2.imread(str(s.image_path(f)))
        feats.append(image_features(img, prev)); prev = img
        for k in todo:
            d = models[k](img)
            a = acc[k]; a["boxes"].append(d.boxes); a["conf"].append(d.conf); a["cls"].append(d.cls); a["n"].append(len(d.conf))
    for k in todo:
        a = acc[k]; (out / f"{k[0]}_{k[1]}").mkdir(exist_ok=True)
        np.savez_compressed(out / f"{k[0]}_{k[1]}" / f"{s.seq_id}.npz", boxes=np.concatenate(a["boxes"]),
                            conf=np.concatenate(a["conf"]), cls=np.concatenate(a["cls"]), n=np.array(a["n"]))
    np.save(feat_path, np.asarray(feats, np.float32))
    rec = dict(seq=s.seq_id, frames=s.n_frames, models=[f"{m}_{p}" for m, p in todo], sec=time.time() - t0,
               t=time.strftime("%Y-%m-%dT%H:%M:%S"))
    log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
