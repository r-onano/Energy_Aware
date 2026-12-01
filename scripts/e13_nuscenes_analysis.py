"""E13: nuScenes v1.0-mini secondary analyses on top of E10/E11 (no new inference, no re-tuning).

(a) Environmental strata of the E11 zero-shot results: day vs night (scene description), and the single rain scene.
    Cluster bootstrap over the scenes inside each stratum (B=2000, seed 0). With 7 day and 3 night scenes these are
    descriptive; no test is claimed.
(b) Size-proxy cross-check: agreement (Cohen's kappa) between depth20 and the KITTI-calibrated size-proxy on nuScenes
    evaluable vehicles, at tau=0.051 (unscaled) and tau rescaled by the focal-length/width ratio (fx/W nuScenes vs KITTI),
    plus the nuScenes-optimal tau (descriptive only; never fed back into any policy).
Usage: .venv/bin/python scripts/e13_nuscenes_analysis.py --e10 results/E10_nuscenes_mini --e11 results/E11_kitti_to_nuscenes_mini \
       --out results/E13_nuscenes_analysis
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ea710 import datasets as D  # noqa: E402
from ea710.policy_eval import cluster_bootstrap  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--e10", required=True); ap.add_argument("--e11", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args(); out = ROOT / args.out; out.mkdir(parents=True, exist_ok=False)
man = json.loads((ROOT / args.e10 / "manifest.json").read_text())
seqs = D.load_nuscenes(ROOT / man["root"], man["version"], scenes=man["seq_ids"], critical="depth20")
meta = {s.seq_id: s.meta for s in seqs}

# ---------------------------------------------------------------- (a) strata
ps = pd.read_csv(ROOT / args.e11 / "zero_shot_per_seq.csv")
by_all = {p: {r.seq: np.array([r.energy, r.frames, r.n_crit, r.hit], float) for r in d.itertuples()} for p, d in ps.groupby("policy")}
strata = {"all": list(meta), "day": [k for k, v in meta.items() if v["timeofday"] == "day"],
          "night": [k for k, v in meta.items() if v["timeofday"] == "night"],
          "rain (1 scene, no CI)": [k for k, v in meta.items() if v["weather"] == "rain"]}
rows = []
for name, ids in strata.items():
    sub = {p: {k: v for k, v in d.items() if k in ids} for p, d in by_all.items()}
    bs = cluster_bootstrap(sub, B=args.boot, seed=args.seed); bs.insert(0, "stratum", name); bs.insert(1, "scenes", ",".join(ids))
    if len(ids) < 2:
        for c in ["savings_lo", "savings_hi", "d_cr_lo", "d_cr_hi"]:
            bs[c] = np.nan
    rows.append(bs)
st = pd.concat(rows); st.to_csv(out / "strata_zero_shot.csv", index=False)
print(st[st.policy.isin(["fixed-m", "temporal heuristic", "MDP (value iteration)"])][
    ["stratum", "policy", "n_seqs", "frames", "n_critical", "savings_pct", "savings_lo", "savings_hi", "d_cr_pp", "d_cr_lo", "d_cr_hi"]].round(2).to_string())

# ---------------------------------------------------------------- (b) proxy agreement
T = ROOT / man["root"] / man["version"]
cs = json.loads((T / "calibrated_sensor.json").read_text()); sensors = {r["token"]: r["channel"] for r in json.loads((T / "sensor.json").read_text())}
fx = [r["camera_intrinsic"][0][0] for r in cs if sensors[r["sensor_token"]] == "CAM_FRONT"]
W_nu = float(seqs[0].image_size[0]); fw_nu = float(np.mean(fx)) / W_nu; fw_kitti = 721.5377 / 1242.0
tau = D.size_proxy_threshold(); tau_resc = tau * fw_nu / fw_kitti
h, near = [], []
for s in seqs:
    for g in s.gt.values():
        v = g.classes == 0
        h += list((g.boxes[v, 3] - g.boxes[v, 1]) / W_nu); near += list(g.depth[v] < 20.0)
h, near = np.asarray(h), np.asarray(near, bool)


def kappa(pred, ref):
    po = np.mean(pred == ref); pe = pred.mean() * ref.mean() + (1 - pred.mean()) * (1 - ref.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def agree(t):
    p = h >= t; tp = int((p & near).sum())
    return dict(tau=float(t), kappa=kappa(p, near), precision=tp / max(p.sum(), 1), recall=tp / max(near.sum(), 1), n_proxy=int(p.sum()))


grid = np.round(np.arange(0.02, 0.15, 0.0005), 4); best = max(grid, key=lambda t: kappa(h >= t, near))
res = dict(n_vehicles=int(len(h)), n_near=int(near.sum()), fx_over_w_nuscenes=fw_nu, fx_over_w_kitti=fw_kitti,
           unscaled=agree(tau), rescaled=agree(tau_resc), nuscenes_optimal_descriptive=agree(best))
(out / "proxy_agreement.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
