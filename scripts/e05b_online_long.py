"""E05b: closed-loop UNPACED re-measurement with long energy windows (validity fix for E05).

Why: E00 showed that NVML energy needs windows of >= 15 s for reliable per-frame figures. The unpaced E05
runs processed each sequence once (1.1-3.1 s windows), so their energy values carry up to about +/-10%
counter-quantisation error and only one repetition. E05b repeats complete passes over the same held-out
sequence until >= `--window` seconds have elapsed (the policy is reset at the start of every pass), with
`--reps` repetitions in a randomised policy order. Unlike E05, detection scoring is done AFTER the energy
window closes, so the measured window contains only decision + inference + observation update.
Policies use the parameters selected on their E04 training folds (no test-set tuning).

Usage: .venv/bin/python scripts/e05b_online_long.py --e04 results/E04_v11_fp16 --out results/E05b_online_long \
           --seqs 0004,0005,0011,0013,0015
"""
import argparse, json, random, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ea710 import scheduling as sch  # noqa: E402
from ea710.detectors import FAMILIES, make_detector  # noqa: E402
from ea710.energy import GPUEnergyMeter  # noqa: E402
from ea710.kitti_tracking import load_sequences  # noqa: E402
from ea710.metrics import match_frame, summarize  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--e04", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--seqs", required=True); ap.add_argument("--window", type=float, default=15.0)
ap.add_argument("--reps", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--policies", default="fixed-l,fixed-m,MDP (value iteration),temporal heuristic")
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
meta = json.loads((Path(args.e04) / "meta.json").read_text())
sel = json.loads((Path(args.e04) / "selected_params.json").read_text())
fam = meta["family"]; prec = meta["precision"]
dets = [make_detector(m, prec) for m in FAMILIES[fam]]
meter = GPUEnergyMeter(poll_interval_s=0.02)
seqs = {s.seq_id: s for s in load_sequences("data/kitti_tracking")}
rng = random.Random(args.seed)
(out / "meta.json").write_text(json.dumps(dict(vars(args), gpu=meter.name, start=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=2))


def make_policy(name, fold):
    if name.startswith("fixed-"):
        return sch.FixedPolicy(sch.ACTIONS.index(name.split("-")[1]))
    if name == "MDP (value iteration)":
        return sch.MDPPolicy(np.load(Path(args.e04) / f"mdp_policy_fold{fold}.npy"))
    if name == "temporal heuristic":
        return sch.TemporalHeuristic(**sel[fold]["heuristic"])
    raise ValueError(name)


log = open(out / "runs.jsonl", "a")
pnames = args.policies.split(",")
for sid in args.seqs.split(","):
    s = seqs[sid]; fold = meta["fold_of"][sid]
    imgs = [cv2.imread(str(s.image_path(f))) for f in range(s.n_frames)]
    for d in dets:
        d.warmup(imgs[0], 10)
    for rep in range(args.reps):
        order = pnames[:]; rng.shuffle(order)
        for pname in order:
            pol = make_policy(pname, fold)
            time.sleep(2.0)
            n_frames = 0; passes = 0; sw = 0; first_pass_out = None; first_pass_acts = None
            meter.start(); t_start = time.perf_counter()
            while time.perf_counter() - t_start < args.window or passes == 0:
                pol.reset(); a_prev = sch.L; last = None; last_obs = None; last_det = None
                acts = []; outs = []
                for t, img in enumerate(imgs):
                    a = pol.act(t, a_prev, last_obs, None)
                    if a == sch.SKIP and (a_prev == sch.SKIP or last is None):
                        a = sch.L
                    if a == sch.SKIP:
                        out_det = last_det
                    else:
                        out_det = dets[a - 1](img)
                        if last is not None and a - 1 != last:
                            sw += 1
                        last = a - 1; last_det = out_det
                    last_obs = sch.observe(out_det); a_prev = a
                    acts.append(a); outs.append(out_det)
                torch.cuda.synchronize()
                n_frames += len(imgs); passes += 1
                if first_pass_out is None:
                    first_pass_out = outs; first_pass_acts = np.array(acts)
            r = meter.stop()
            m = summarize([match_frame(d.boxes, d.conf, d.cls, s.gt[t]) for t, d in enumerate(first_pass_out)])
            row = dict(seq=sid, fold=fold, rep=rep, policy=pname, passes=passes, frames=n_frames, wall_s=r.wall_s,
                       gpu_energy_j=r.counter_j, j_per_frame=r.counter_j / n_frames,
                       j_per_frame_integrated=(r.integrated_j / n_frames) if r.integrated_j else None,
                       mean_w=r.mean_w, peak_w=r.peak_w, max_temp_c=r.max_temp_c, n_rejected=r.n_rejected,
                       switches_per_pass=sw / passes, critical_recall=m["critical_recall"], n_critical=m["n_critical"],
                       **{f"share_{a}": float((first_pass_acts == i).mean()) for i, a in enumerate(sch.ACTIONS)})
            log.write(json.dumps(row) + "\n"); log.flush()
            np.save(out / f"actions_{sid}_rep{rep}_{pname.replace(' ', '_')}.npy", first_pass_acts)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
log.close()
