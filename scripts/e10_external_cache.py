"""E10: representative-subset manifest + prediction/feature cache for an external ordered driving dataset.

Step 1 (--manifest): choose whole sequences (never individual frames; temporal order preserved) stratified by
timeofday x weather where metadata exist, with a fixed seed. Exclusion criteria (applied before sampling, logged):
  * fewer than --min-frames annotated frames, * missing image files, * no evaluable object in the whole sequence.
The manifest records dataset version, split, sequence ids, frame counts, attributes, class/critical distributions, seed,
exclusions, and is the ONLY input to step 2.
Step 2 (--cache): YOLO11 n/s/m/l (default FP16) on every frame of every manifest sequence + causal image features
(frame t and t-1 pixels only), same detector wrapper and settings as E02.

Usage:
  .venv/bin/python scripts/e10_external_cache.py --dataset bdd100k_mot --root data/bdd100k --split val \
      --attributes data/bdd100k/labels/det_20/det_val.json --n-seqs 60 --seed 0 --out results/E10_bdd100k_val --manifest
  .venv/bin/python scripts/e10_external_cache.py --out results/E10_bdd100k_val --cache
"""
import argparse, json, sys, time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from ea710 import datasets as D  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=list(D.LOADERS)); ap.add_argument("--root"); ap.add_argument("--split", default="val")
ap.add_argument("--version", default="v1.0-mini"); ap.add_argument("--attributes", default=None)
ap.add_argument("--critical", default=None, help="depth20 | size-proxy (default: depth20 if 3D labels exist, else size-proxy)")
ap.add_argument("--n-seqs", type=int, default=0, help="0 = all eligible sequences"); ap.add_argument("--min-frames", type=int, default=20)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
ap.add_argument("--manifest", action="store_true"); ap.add_argument("--cache", action="store_true")
ap.add_argument("--family", default="v11"); ap.add_argument("--precisions", default="fp16")
args = ap.parse_args(); out = ROOT / args.out


def load(manifest=None):
    m = manifest or {}
    ds = m.get("dataset", args.dataset); root = m.get("root", args.root); crit = m.get("critical", args.critical)
    if ds == "kitti":
        return D.load_kitti(root, critical=crit or "depth20")
    if ds == "bdd100k_mot":
        return D.load_bdd100k_mot(root, m.get("split", args.split), m.get("attributes", args.attributes),
                                  videos=m.get("seq_ids"), critical=crit or "size-proxy")
    if ds == "nuscenes":
        return D.load_nuscenes(root, m.get("version", args.version), scenes=m.get("seq_ids"), critical=crit or "depth20")
    if ds == "waymo_v2":
        return D.load_waymo_v2(root, m.get("split", args.split), critical=crit or "size-proxy")
    raise ValueError(ds)


if args.manifest:
    out.mkdir(parents=True, exist_ok=False)
    seqs = load(); excl = []
    elig = []
    for s in seqs:
        n_eval = sum(len(s.gt[t].classes) for t in range(s.n_frames))
        missing = sum(not Path(s.image_path(t)).exists() for t in range(s.n_frames)) if s.frame_paths else 0
        why = ("too short" if s.n_frames < args.min_frames else "missing images" if missing else "no evaluable objects" if n_eval == 0 else "")
        (excl if why else elig).append((s, why))
    rng = np.random.default_rng(args.seed)
    strata = {}
    for s, _ in elig:
        strata.setdefault((s.meta.get("timeofday", "unknown"), s.meta.get("weather", "unknown")), []).append(s)
    chosen = []
    if args.n_seqs and args.n_seqs < len(elig):
        # proportional allocation with at least one sequence per non-empty stratum (largest remainder), seeded
        keys = sorted(strata); tot = len(elig); alloc = {k: max(1, int(args.n_seqs * len(strata[k]) / tot)) for k in keys}
        while sum(alloc.values()) > args.n_seqs:
            k = max(alloc, key=lambda k: alloc[k]); alloc[k] -= 1
        rem = sorted(keys, key=lambda k: -(args.n_seqs * len(strata[k]) / tot - alloc[k]))
        i = 0
        while sum(alloc.values()) < args.n_seqs:
            k = rem[i % len(rem)]
            if alloc[k] < len(strata[k]):
                alloc[k] += 1
            i += 1
        for k in keys:
            idx = rng.choice(len(strata[k]), size=min(alloc[k], len(strata[k])), replace=False)
            chosen += [strata[k][j] for j in sorted(idx)]
    else:
        chosen = [s for s, _ in elig]
    cls = Counter(); types = Counter(); crit = Counter()
    for s in chosen:
        for t in range(s.n_frames):
            g = s.gt[t]; cls.update(g.classes.tolist()); types.update([str(x) for x in g.types]); crit.update(g.critical.astype(int).tolist())
    man = dict(dataset=args.dataset, root=args.root, split=args.split, version=args.version, attributes=args.attributes,
               critical=chosen[0].gt[0].crit_rule if chosen else args.critical, seed=args.seed, n_seqs_requested=args.n_seqs,
               sampling="whole sequences, stratified by (timeofday, weather), proportional allocation >=1 per stratum, seeded",
               exclusion_criteria=dict(min_frames=args.min_frames, missing_images=True, no_evaluable_objects=True),
               n_available=len(seqs), n_eligible=len(elig), excluded=[(s.seq_id, w) for s, w in excl],
               seq_ids=[s.seq_id for s in chosen], frames={s.seq_id: s.n_frames for s in chosen}, n_frames=sum(s.n_frames for s in chosen),
               fps=chosen[0].fps if chosen else None, image_size=chosen[0].image_size if chosen else None,
               seq_meta={s.seq_id: s.meta for s in chosen}, class_counts={"vehicle": cls[0], "person": cls[1]},
               type_counts=dict(types), n_critical=crit[1], strata_available={f"{k[0]}|{k[1]}": len(v) for k, v in strata.items()},
               size_proxy_threshold=D.size_proxy_threshold(), created=time.strftime("%Y-%m-%dT%H:%M:%S"))
    (out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    print(json.dumps({k: man[k] for k in ["dataset", "n_available", "n_eligible", "n_frames", "class_counts", "n_critical"]}, default=str))

if args.cache:
    from ea710.detectors import FAMILIES, make_detector
    from ea710.features import image_features
    import cv2
    man = json.loads((out / "manifest.json").read_text())
    seqs = [s for s in load(man) if s.seq_id in set(man["seq_ids"])]
    names = [(m, p) for m in FAMILIES[args.family] for p in args.precisions.split(",")]
    models = {k: make_detector(*k) for k in names}
    (out / "cache" / "features").mkdir(parents=True, exist_ok=True); log = open(out / "cache_log.jsonl", "a")
    for s in seqs:
        todo = [k for k in names if not (out / "cache" / f"{k[0]}_{k[1]}" / f"{s.seq_id}.npz").exists()]
        fp = out / "cache" / "features" / f"{s.seq_id}.npy"
        if not todo and fp.exists():
            continue
        t0 = time.time(); acc = {k: {"boxes": [], "conf": [], "cls": [], "n": []} for k in todo}; feats = []; prev = None
        for t in range(s.n_frames):
            img = cv2.imread(str(s.image_path(t))); feats.append(image_features(img, prev)); prev = img
            for k in todo:
                d = models[k](img); a = acc[k]
                a["boxes"].append(d.boxes); a["conf"].append(d.conf); a["cls"].append(d.cls); a["n"].append(len(d.conf))
        for k in todo:
            a = acc[k]; (out / "cache" / f"{k[0]}_{k[1]}").mkdir(exist_ok=True)
            np.savez_compressed(out / "cache" / f"{k[0]}_{k[1]}" / f"{s.seq_id}.npz", boxes=np.concatenate(a["boxes"]).reshape(-1, 4),
                                conf=np.concatenate(a["conf"]), cls=np.concatenate(a["cls"]), n=np.array(a["n"]))
        np.save(fp, np.asarray(feats, np.float32))
        log.write(json.dumps(dict(seq=s.seq_id, frames=s.n_frames, sec=time.time() - t0, t=time.strftime("%H:%M:%S"))) + "\n"); log.flush()
