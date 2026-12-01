"""E09b: stratified robustness of the E04 scheduling results on KITTI tracking (no new inference; trace-driven).

Question: are energy savings associated with disproportionately worse detection in difficult conditions?
Strata (all defined BEFORE looking at results; thresholds are fixed constants or dataset-wide tertiles):
  frame-level : object density (#evaluable objects: 0 | 1-3 | 4-7 | 8+), brightness tertile (image mean; KITTI is all daytime, so
                this is a lighting PROXY, not day/night), motion tertile (frame-difference score), critical-object presence
  object-level: group (vehicle<20 m | pedestrian | cyclist), distance (<10 | 10-20 | 20-40 | >=40 m), occlusion (0 | 1 | 2),
                truncation (<0.15 | >=0.15)
Per stratum and policy: energy savings vs fixed-l (frame-weighted; trace-driven with E01 costs) and change in recall of the
stratum's critical objects vs fixed-l, with 95% cluster-bootstrap CIs over sequences (B=2000, seed 0). Sample sizes reported.
Usage: .venv/bin/python scripts/e09b_kitti_strata.py --e04 results/E04_v11_fp16 --out results/E09b_kitti_strata
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ea710.kitti_tracking import load_sequences  # noqa: E402
from ea710.metrics import match_frame  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--e04", default="results/E04_v11_fp16"); ap.add_argument("--out", required=True)
ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
e04 = Path(args.e04); meta = json.loads((e04 / "meta.json").read_text()); E = np.array(meta["energy_j"])
fam = {"v11": ["yolo11n", "yolo11s", "yolo11m", "yolo11l"], "v8": ["yolov8n", "yolov8s", "yolov8m", "yolov8l"],
       "v5u": ["yolov5nu", "yolov5su", "yolov5mu", "yolov5lu"]}[meta["family"]]
seqs = load_sequences("data/kitti_tracking"); S = {s.seq_id: s for s in seqs}

# per-object KITTI attributes in the same order as the evaluable GT (filter identical to kitti_tracking)
attrs = {}
for s in seqs:
    cols = ["frame", "tid", "type", "trunc", "occ", "alpha", "x1", "y1", "x2", "y2", "h", "w", "l", "X", "Y", "Z", "ry"]
    df = pd.read_csv(f"data/kitti_tracking/training/label_02/{s.seq_id}.txt", sep=" ", header=None, names=cols, usecols=range(17))
    ev = df[df.type.isin(["Car", "Van", "Truck", "Tram", "Pedestrian", "Person_sitting", "Cyclist"]) & ((df.y2 - df.y1) >= 25) & (df.occ <= 2)]
    for fr, g in ev.groupby("frame"):
        attrs[(s.seq_id, int(fr))] = g[["type", "occ", "trunc", "Z"]].to_numpy()
feats = {s.seq_id: np.load(f"results/E02_cache/features/{s.seq_id}.npy") for s in seqs}
allf = np.concatenate(list(feats.values()))
b_cut = np.quantile(allf[:, 0], [1 / 3, 2 / 3]); m_cut = np.quantile(allf[:, 3], [1 / 3, 2 / 3])
cache = {}
for m in fam:
    cache[m] = {}
    for s in seqs:
        z = np.load(f"results/E02_cache/{m}_{meta['precision']}/{s.seq_id}.npz"); idx = np.concatenate([[0], np.cumsum(z["n"])])
        cache[m][s.seq_id] = [(z["boxes"][idx[t]:idx[t + 1]], z["conf"][idx[t]:idx[t + 1]], z["cls"][idx[t]:idx[t + 1]]) for t in range(s.n_frames)]

acts = np.load(e04 / "traces_actions.npz")
POL = ["fixed-l", "fixed-m", "per-frame adaptive", "temporal heuristic", "MDP (value iteration)", "MDP without safety floor"]
frames, objs = [], []
for k in acts.files:
    pol, sid = k.split("|")
    if pol not in POL:
        continue
    a = acts[k]; s = S[sid]; last = None
    for t in range(len(a)):
        if a[t] == 0:
            b, c, l = cache[fam[last]][sid][t - 1]
        else:
            last = a[t] - 1; b, c, l = cache[fam[last]][sid][t]
        g = s.gt[t]; hit = match_frame(b, c, l, g).gt_best_conf >= 0.25
        n = len(g.classes); f = feats[sid][t]
        frames.append((pol, sid, t, float(E[a[t]]), n, int(np.digitize(f[0], b_cut)), int(np.digitize(f[3], m_cut)), int(g.critical.any())))
        at = attrs.get((sid, t), np.zeros((0, 4), object))
        assert len(at) == n, (sid, t)
        for j in range(n):
            if not g.critical[j]:
                continue
            ty, occ, tr, Z = at[j]
            grp = "cyclist" if ty == "Cyclist" else ("pedestrian" if ty in ("Pedestrian", "Person_sitting") else "vehicle<20m")
            objs.append((pol, sid, t, grp, float(Z), int(occ), float(tr), int(hit[j]), n, int(np.digitize(f[0], b_cut)), int(np.digitize(f[3], m_cut))))
F = pd.DataFrame(frames, columns=["policy", "seq", "t", "energy", "n_obj", "bright", "motion", "has_crit"])
O = pd.DataFrame(objs, columns=["policy", "seq", "t", "group", "Z", "occ", "trunc", "hit", "n_obj", "bright", "motion"])
F.to_csv(out / "frames.csv.gz", index=False); O.to_csv(out / "critical_objects.csv.gz", index=False)
dens = lambda n: pd.cut(n, [-1, 0, 3, 7, 10 ** 6], labels=["0", "1-3", "4-7", "8+"]).astype(str)  # noqa: E731
F["density"] = dens(F.n_obj); O["density"] = dens(O.n_obj)
O["dist"] = pd.cut(O.Z, [-100, 10, 20, 40, 1e6], labels=["<10 m", "10-20 m", "20-40 m", ">=40 m"]).astype(str)
O["occl"] = O.occ.map({0: "visible", 1: "partly occluded", 2: "largely occluded"}); O["trunc_b"] = np.where(O["trunc"] >= 0.15, "truncated>=0.15", "truncated<0.15")
BN = {0: "dark tertile", 1: "middle tertile", 2: "bright tertile"}; MN = {0: "low-motion tertile", 1: "mid-motion tertile", 2: "high-motion tertile"}
F["bright_s"] = F.bright.map(BN); O["bright_s"] = O.bright.map(BN); F["motion_s"] = F.motion.map(MN); O["motion_s"] = O.motion.map(MN)

SEQ = sorted(F.seq.unique()); rng = np.random.default_rng(args.seed)
Wb = np.stack([np.bincount(rng.integers(0, len(SEQ), len(SEQ)), minlength=len(SEQ)) for _ in range(args.boot)]).astype(float)
rows = []


def by_seq(df, col):
    return df.groupby("seq")[col].sum().reindex(SEQ, fill_value=0).to_numpy(float)


for dim_f, dim_o, label in [("density", "density", "object density"), ("bright_s", "bright_s", "brightness (lighting proxy)"),
                            ("motion_s", "motion_s", "motion"), (None, "group", "object group"), (None, "dist", "distance"),
                            (None, "occl", "occlusion"), (None, "trunc_b", "truncation")]:
    keys = sorted(O[dim_o].dropna().unique())
    for key in keys:
        oL = O[(O.policy == "fixed-l") & (O[dim_o] == key)]
        nL = by_seq(oL.assign(one=1), "one"); hL = by_seq(oL, "hit")
        if dim_f:
            fL = F[(F.policy == "fixed-l") & (F[dim_f] == key)]; eL = by_seq(fL, "energy")
        for p in POL[1:]:
            op = O[(O.policy == p) & (O[dim_o] == key)]; hp = by_seq(op, "hit")
            d = 100 * (Wb @ hp - Wb @ hL) / np.maximum(Wb @ nL, 1)
            r = dict(dimension=label, stratum=key, policy=p, n_critical=int(nL.sum()), n_seqs=int((nL > 0).sum()),
                     cr_fixed_l=100 * hL.sum() / max(nL.sum(), 1), d_cr=100 * (hp.sum() - hL.sum()) / max(nL.sum(), 1),
                     d_cr_lo=np.percentile(d, 2.5), d_cr_hi=np.percentile(d, 97.5))
            if dim_f:
                fp = F[(F.policy == p) & (F[dim_f] == key)]; ep = by_seq(fp, "energy")
                sv = 100 * (1 - (Wb @ ep) / np.maximum(Wb @ eL, 1e-12))
                r.update(n_frames=int(len(fL)), savings=100 * (1 - ep.sum() / eL.sum()), sav_lo=np.percentile(sv, 2.5), sav_hi=np.percentile(sv, 97.5))
            rows.append(r)
R = pd.DataFrame(rows); R.to_csv(out / "strata_summary.csv", index=False)
# frame-level savings by density incl. frames without objects
pd.set_option("display.width", 250)
print(R[R.policy.isin(["MDP (value iteration)", "temporal heuristic"])].round(2).to_string())
(out / "meta.json").write_text(json.dumps(dict(e04=str(e04), brightness_tertile_cuts=b_cut.tolist(), motion_tertile_cuts=m_cut.tolist(),
                                               boot=args.boot, seed=args.seed, policies=POL), indent=1))
