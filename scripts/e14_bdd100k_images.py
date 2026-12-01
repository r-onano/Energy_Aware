"""E14: BDD100K 100K-images val split (10,000 single key frames, one per video): detector-ladder robustness by time of day and
weather. NOT a scheduling experiment: the 100K labels are single frames (frame at 10 s of each 40 s video), so temporal
policies (MDP, heuristic, SKIP) cannot be evaluated, and no artificial sequences are built from unrelated frames.

What it measures: for each scheduler action model (YOLO11 n/s/m/l FP16, the E04 action set) the recall of persons (critical
under BOTH definitions, so no focal-length assumption is needed), vehicle recall and AP50, by stratum; and the recall gaps
l-m, l-s, l-n that a scheduler gives up when it downgrades. Pre-stated contrasts (Holm over 3): gap(l-m) person recall
night vs daytime, rainy vs clear, snowy vs clear. Unit of resampling: image (each image comes from a different video).

Ontology (100K label format): car/truck/bus/train -> vehicle; person/rider -> person (BDD rider boxes cover the rider);
bike/motor -> class-agnostic ignore; everything else dropped. Boxes below 12.88 px at the 640-px input (25.8 px at 1280)
-> same-class ignore regions. Raw detections for every model/image are saved (preds_<model>.npz).
Usage: .venv/bin/python scripts/e14_bdd100k_images.py --out results/E14_bdd100k_100k_val
"""
import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ea710 import datasets as D  # noqa: E402
from ea710.metrics import match_frame, summarize  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--split", default="val")
ap.add_argument("--labels", default="data/bdd100k/bdd100k_labels/100k"); ap.add_argument("--images", default="data/bdd100k/bdd100k_images_100k/100k")
ap.add_argument("--limit", type=int, default=0); ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args(); out = ROOT / args.out; out.mkdir(parents=True, exist_ok=False)
VEH = {"car", "truck", "bus", "train"}; PER = {"person", "rider"}; IGN = {"bike", "motor"}
MODELS = [f"yolo11{m}" for m in "nsml"]

files = sorted((ROOT / args.labels / args.split).glob("*.json"))
files = files[:args.limit] if args.limit else files
gts, meta = [], []
for f in files:
    d = json.loads(f.read_text()); a = d.get("attributes", {}); objs, ign = [], []
    for o in d["frames"][0]["objects"]:
        b = o.get("box2d"); c = o["category"]
        if b is None:
            continue
        box = [b["x1"], b["y1"], b["x2"], b["y2"]]
        if c in IGN:
            ign.append((box, -1))
        elif c in VEH or c in PER:
            objs.append(dict(box=box, cls=0 if c in VEH else 1, type=c, tid=-1))
    gts.append(D._build(objs, ign, "size-proxy", 1280, depth_known=False))
    meta.append(dict(name=d["name"], timeofday=a.get("timeofday", "undefined"), weather=a.get("weather", "undefined"), scene=a.get("scene", "undefined"),
                     n_person=int((gts[-1].classes == 1).sum()), n_vehicle=int((gts[-1].classes == 0).sum())))
meta = pd.DataFrame(meta); meta.to_csv(out / "images.csv", index=False)
print(len(files), "images;", meta.n_person.sum(), "persons;", meta.n_vehicle.sum(), "vehicles", flush=True)

from ea710.detectors import make_detector  # noqa: E402
rows, summ = [], []
t0 = time.time()
for m in MODELS:
    det = make_detector(m, "fp16"); first = cv2.imread(str(ROOT / args.images / args.split / f"{meta.name[0]}.jpg")); det.warmup(first, 10)
    B, C, K, idx, matches = [], [], [], [], []
    for i, (name, g) in enumerate(zip(meta.name, gts)):
        img = cv2.imread(str(ROOT / args.images / args.split / f"{name}.jpg")); r = det(img)
        B.append(r.boxes); C.append(r.conf); K.append(r.cls); idx += [i] * len(r.conf)
        mt = match_frame(r.boxes, r.conf, r.cls, g); matches.append(mt)
        hit = mt.gt_best_conf >= 0.25
        rows.append(dict(model=m, i=i, per_hit=int(hit[mt.gt_cls == 1].sum()), veh_hit=int(hit[mt.gt_cls == 0].sum())))
    np.savez_compressed(out / f"preds_{m}_fp16.npz", boxes=np.concatenate(B).reshape(-1, 4), conf=np.concatenate(C), cls=np.concatenate(K),
                        image_index=np.asarray(idx, np.int32), names=np.asarray(meta.name))
    for key, sub in [("all", meta.index)] + [(f"timeofday={v}", meta.index[meta.timeofday == v]) for v in sorted(meta.timeofday.unique())] + \
                    [(f"weather={v}", meta.index[meta.weather == v]) for v in sorted(meta.weather.unique())]:
        s = summarize([matches[j] for j in sub]); s.update(model=m, stratum=key, n_images=len(sub)); summ.append(s)
    print(m, "done", f"{time.time() - t0:.0f}s", flush=True)
    del det
hits = pd.DataFrame(rows); hits.to_csv(out / "per_image_hits.csv.gz", index=False)
summ = pd.DataFrame(summ); summ.to_csv(out / "summary_by_stratum.csv", index=False)

# ---------------------------------------------------------------- bootstrap over images
P = hits.pivot(index="i", columns="model", values="per_hit").loc[meta.index]; V = hits.pivot(index="i", columns="model", values="veh_hit").loc[meta.index]
nP, nV = meta.n_person.values.astype(float), meta.n_vehicle.values.astype(float)
rng = np.random.default_rng(args.seed)


def boot(ix):
    ix = np.asarray(ix); W = np.stack([np.bincount(rng.integers(0, len(ix), len(ix)), minlength=len(ix)) for _ in range(args.boot)]).astype(float)
    res = {}
    for kind, H, N in [("person", P, nP), ("vehicle", V, nV)]:
        den = W @ N[ix]
        rec = {m: 100 * (W @ H[m].values[ix]) / np.maximum(den, 1) for m in MODELS}
        pt = {m: 100 * H[m].values[ix].sum() / max(N[ix].sum(), 1) for m in MODELS}
        res[kind] = (pt, rec, int(N[ix].sum()))
    return res


strata = {"all": meta.index}
for v in ["daytime", "dawn/dusk", "night"]:
    strata[f"timeofday={v}"] = meta.index[meta.timeofday == v]
for v in ["clear", "overcast", "partly cloudy", "rainy", "snowy", "foggy"]:
    strata[f"weather={v}"] = meta.index[meta.weather == v]
B = {}; rows = []
for k, ix in strata.items():
    B[k] = boot(ix)
    for kind in ["person", "vehicle"]:
        pt, rec, n = B[k][kind]
        r = dict(stratum=k, object=kind, n_images=len(ix), n_objects=n)
        for m in MODELS:
            r[f"recall_{m[-1]}"] = pt[m]; r[f"recall_{m[-1]}_lo"], r[f"recall_{m[-1]}_hi"] = np.percentile(rec[m], [2.5, 97.5])
        for m in MODELS[:3]:
            g = rec["yolo11l"] - rec[m]; r[f"gap_l_{m[-1]}"] = pt["yolo11l"] - pt[m]; r[f"gap_l_{m[-1]}_lo"], r[f"gap_l_{m[-1]}_hi"] = np.percentile(g, [2.5, 97.5])
        rows.append(r)
tab = pd.DataFrame(rows); tab.to_csv(out / "recall_by_stratum_boot.csv", index=False)

# pre-stated contrasts on the person l-m gap (independent strata -> difference of independent bootstrap draws)
tests = []
for a_, b_ in [("timeofday=night", "timeofday=daytime"), ("weather=rainy", "weather=clear"), ("weather=snowy", "weather=clear")]:
    ga = B[a_]["person"][1]["yolo11l"] - B[a_]["person"][1]["yolo11m"]; gb = B[b_]["person"][1]["yolo11l"] - B[b_]["person"][1]["yolo11m"]
    d = ga - gb; pa = B[a_]["person"][0]; pb = B[b_]["person"][0]
    est = (pa["yolo11l"] - pa["yolo11m"]) - (pb["yolo11l"] - pb["yolo11m"])
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    tests.append(dict(contrast=f"{a_} vs {b_}", diff_gap_l_m_pp=est, lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), p_boot=max(p, 1 / args.boot)))
tests = pd.DataFrame(tests).sort_values("p_boot"); m_ = len(tests)
tests["p_holm"] = np.minimum(1, np.maximum.accumulate([(m_ - i) * p for i, p in enumerate(tests.p_boot)]))
tests.to_csv(out / "contrasts_holm.csv", index=False)
(out / "meta.json").write_text(json.dumps(dict(args=vars(args), n_images=len(meta), models=MODELS, precision="fp16",
                                              person_total=int(nP.sum()), vehicle_total=int(nV.sum()), seconds=time.time() - t0), indent=1))
print(tab[tab.object == "person"][["stratum", "n_images", "n_objects", "recall_n", "recall_m", "recall_l", "gap_l_m", "gap_l_m_lo", "gap_l_m_hi"]].round(2).to_string())
print(tests.round(4).to_string())
