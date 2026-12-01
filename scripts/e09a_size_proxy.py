"""E09a: calibrate and validate the 2D 'size-proxy' definition of a critical (close) vehicle against KITTI 3D depth.

Definition to validate: vehicle is critical if box height / image width >= tau (persons always critical).
Reference: depth20 (camera Z < 20 m, from KITTI 3D labels).
Calibration: tau maximising Cohen's kappa on the training sequences; validation: sequence-grouped 3-fold CV (thresholds fit
on two folds, agreement measured on the third), and the a-priori pinhole value 0.0435 for comparison.
Then: re-score the E04 YOLO11 FP16 held-out actions under the proxy (energy unchanged; critical recall re-defined), so KITTI
numbers exist for like-for-like comparison with 2D-only datasets. No new inference.
Usage: .venv/bin/python scripts/e09a_size_proxy.py --out results/E09a_size_proxy
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ea710.kitti_tracking import load_sequences  # noqa: E402
from ea710.metrics import match_frame  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
seqs = load_sequences("data/kitti_tracking"); W = 1242.0
rows = []
for s in seqs:
    for t in range(s.n_frames):
        g = s.gt[t]; v = g.classes == 0
        for h, z in zip((g.boxes[v, 3] - g.boxes[v, 1]) / W, g.depth[v]):
            rows.append((s.seq_id, h, z < 20.0))
df = pd.DataFrame(rows, columns=["seq", "h_over_w", "near"])


def agree(d, tau):
    p = d.h_over_w >= tau; y = d.near
    tp = (p & y).sum(); fp = (p & ~y).sum(); fn = (~p & y).sum(); tn = (~p & ~y).sum(); n = len(d)
    po = (tp + tn) / n; pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2
    return dict(tau=tau, precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), accuracy=po, kappa=(po - pe) / (1 - pe),
                n=int(n), n_near=int(y.sum()), n_proxy=int(p.sum()))


grid = np.round(np.arange(0.020, 0.080, 0.0005), 4)
full = pd.DataFrame([agree(df, t) for t in grid]); full.to_csv(out / "agreement_grid_all.csv", index=False)
# sequence-grouped CV (same deterministic fold rule as E04: length-sorted greedy into 3 folds)
lens = df.groupby("seq").size().sort_values(ascending=False); load = np.zeros(3); fold = {}
for sid, n in lens.items():
    f = int(np.argmin(load)); fold[sid] = f; load[f] += n
cv = []
for f in range(3):
    tr = df[df.seq.map(fold) != f]; te = df[df.seq.map(fold) == f]
    best = max(grid, key=lambda t: agree(tr, t)["kappa"])
    cv.append(dict(fold=f, **{f"test_{k}": v for k, v in agree(te, best).items()}))
cv = pd.DataFrame(cv); cv.to_csv(out / "agreement_cv.csv", index=False)
best_all = float(full.loc[full.kappa.idxmax(), "tau"])
prior = agree(df, 0.0435)
calib = dict(threshold_h_over_w=best_all, criterion="max Cohen kappa vs depth<20m on all 21 KITTI tracking sequences (vehicles)",
             agreement_at_threshold=agree(df, best_all), cv_thresholds=cv.test_tau.tolist(),
             cv_test_kappa=cv.test_kappa.tolist(), cv_test_precision=cv.test_precision.tolist(), cv_test_recall=cv.test_recall.tolist(),
             a_priori_pinhole=dict(**prior), assumption="target camera has focal length / image width similar to KITTI (0.58); "
             "datasets with a different f/W need the threshold rescaled by (f/W)_target/(f/W)_KITTI if intrinsics are known")
(out / "calibration.json").write_text(json.dumps(calib, indent=1, default=float))
print(json.dumps(calib, indent=1, default=float))

# ---- re-score E04 (YOLO11 FP16) held-out actions under the proxy critical definition
tau = best_all
e04 = Path("results/E04_v11_fp16"); acts = np.load(e04 / "traces_actions.npz")
models = ["yolo11n", "yolo11s", "yolo11m", "yolo11l"]
cache = {m: {} for m in models}
for m in models:
    for s in seqs:
        z = np.load(f"results/E02_cache/{m}_fp16/{s.seq_id}.npz"); idx = np.concatenate([[0], np.cumsum(z["n"])])
        cache[m][s.seq_id] = [(z["boxes"][idx[t]:idx[t + 1]], z["conf"][idx[t]:idx[t + 1]], z["cls"][idx[t]:idx[t + 1]]) for t in range(s.n_frames)]
E = np.array(json.loads((e04 / "meta.json").read_text())["energy_j"])
S = {s.seq_id: s for s in seqs}; res = []
for k in acts.files:
    pol, sid = k.split("|"); a = acts[k]; s = S[sid]; last = None; hit_p = n_p = hit_d = n_d = 0
    for t in range(len(a)):
        if a[t] == 0:
            b, c, l = cache[models[last]][sid][t - 1]
        else:
            last = a[t] - 1; b, c, l = cache[models[last]][sid][t]
        g = s.gt[t]; m = match_frame(b, c, l, g); hit = m.gt_best_conf >= 0.25
        prox = (g.classes == 1) | (((g.boxes[:, 3] - g.boxes[:, 1]) / W) >= tau)
        hit_p += int((hit & prox).sum()); n_p += int(prox.sum()); hit_d += int((hit & g.critical).sum()); n_d += int(g.critical.sum())
    res.append(dict(policy=pol, seq=sid, frames=len(a), energy=float(E[a].sum()), hit_proxy=hit_p, n_proxy=n_p, hit_depth=hit_d, n_depth=n_d))
r = pd.DataFrame(res); r.to_csv(out / "e04_v11_fp16_rescored_proxy_per_seq.csv", index=False)
rng = np.random.default_rng(args.seed); SEQ = sorted(r.seq.unique())
Wb = np.stack([np.bincount(rng.integers(0, len(SEQ), len(SEQ)), minlength=len(SEQ)) for _ in range(2000)]).astype(float)
suff = {p: g.set_index("seq").loc[SEQ] for p, g in r.groupby("policy")}
L = suff["fixed-l"]; summ = []
for p, g in suff.items():
    for kind in ("proxy", "depth"):
        h, n, hl = g[f"hit_{kind}"].to_numpy(float), g[f"n_{kind}"].to_numpy(float), L[f"hit_{kind}"].to_numpy(float)
        d = 100 * (Wb @ h - Wb @ hl) / (Wb @ n)
        summ.append(dict(policy=p, critical=kind, cr=100 * h.sum() / n.sum(), d_vs_l=100 * (h.sum() - hl.sum()) / n.sum(),
                         lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), n_critical=int(n.sum()),
                         savings=100 * (1 - g.energy.sum() / L.energy.sum())))
summ = pd.DataFrame(summ); summ.to_csv(out / "e04_v11_fp16_proxy_vs_depth_summary.csv", index=False)
print(summ.round(2).to_string())
