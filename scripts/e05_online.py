"""E05: closed-loop online validation. All four detectors of a family stay resident on the GPU.
Each policy makes real-time decisions from its own previous detections, and real model switching
takes place. GPU energy is measured over the whole sequence with the NVML counter.

Modes: 'paced' = frames released at 10 Hz (KITTI capture rate), so energy includes GPU idle between
frames. 'unpaced' = back-to-back, which makes it comparable with E01 J/frame and the E04 trace model.
Policies use the parameters selected on the training folds in E04 (no test-set tuning).
Usage: .venv/bin/python scripts/e05_online.py --e04 results/E04_v11_fp16 --out results/E05_online --seqs 0019,0020,...
"""
import argparse, json, sys, time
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
ap.add_argument("--seqs", required=True); ap.add_argument("--modes", default="unpaced,paced")
ap.add_argument("--policies", default="fixed-l,MDP (value iteration),temporal heuristic,fixed-n")
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
meta = json.loads((Path(args.e04) / "meta.json").read_text())
sel = json.loads((Path(args.e04) / "selected_params.json").read_text())
fam = meta["family"]; prec = meta["precision"]
dets = [make_detector(m, prec) for m in FAMILIES[fam]]
meter = GPUEnergyMeter(poll_interval_s=0.02)
seqs = {s.seq_id: s for s in load_sequences("data/kitti_tracking")}


def make_policy(name, fold):
    if name.startswith("fixed-"):
        return sch.FixedPolicy(sch.ACTIONS.index(name.split("-")[1]))
    if name == "MDP (value iteration)":
        return sch.MDPPolicy(np.load(Path(args.e04) / f"mdp_policy_fold{fold}.npy"))
    if name == "temporal heuristic":
        return sch.TemporalHeuristic(**sel[fold]["heuristic"])
    raise ValueError(name)


log = open(out / "runs.jsonl", "a")
for sid in args.seqs.split(","):
    s = seqs[sid]; fold = meta["fold_of"][sid]
    imgs = [cv2.imread(str(s.image_path(f))) for f in range(s.n_frames)]
    for d in dets:
        d.warmup(imgs[0], 10)
    for mode in args.modes.split(","):
        for pname in args.policies.split(","):
            pol = make_policy(pname, fold); pol.reset()
            a_prev = sch.L; last = None; last_obs = None; acts = []; matches = []; lat = []; ovh = []; sw = 0
            time.sleep(2.0)
            meter.start(); t_start = time.perf_counter()
            for t, img in enumerate(imgs):
                if mode == "paced":
                    target = t_start + t * 0.1
                    while time.perf_counter() < target:
                        time.sleep(0.0005)
                t0 = time.perf_counter()
                a = pol.act(t, a_prev, last_obs, None)
                if a == sch.SKIP and (a_prev == sch.SKIP or last is None):
                    a = sch.L
                t1 = time.perf_counter()
                if a == sch.SKIP:
                    out_det = last_det
                else:
                    out_det = dets[a - 1](img); torch.cuda.synchronize()
                    if last is not None and a - 1 != last:
                        sw += 1
                    last = a - 1; last_det = out_det
                t2 = time.perf_counter()
                last_obs = sch.observe(out_det); a_prev = a
                acts.append(a); lat.append((t2 - t0) * 1e3); ovh.append((t1 - t0) * 1e3)
                matches.append(match_frame(out_det.boxes, out_det.conf, out_det.cls, s.gt[t]))
            r = meter.stop()
            m = summarize(matches); acts = np.array(acts)
            row = dict(seq=sid, fold=fold, mode=mode, policy=pname, frames=len(imgs), wall_s=r.wall_s,
                       gpu_energy_j=r.counter_j, j_per_frame=r.counter_j / len(imgs), mean_w=r.mean_w, peak_w=r.peak_w,
                       max_temp_c=r.max_temp_c, lat_mean_ms=float(np.mean(lat)), lat_p95_ms=float(np.percentile(lat, 95)),
                       lat_max_ms=float(np.max(lat)), sched_overhead_mean_ms=float(np.mean(ovh)),
                       switches=sw, critical_recall=m["critical_recall"], n_critical=m["n_critical"], mAP50=m["mAP50"],
                       **{f"share_{a}": float((acts == i).mean()) for i, a in enumerate(sch.ACTIONS)})
            log.write(json.dumps(row) + "\n"); log.flush()
            np.save(out / f"actions_{sid}_{mode}_{pname.replace(' ', '_')}.npy", acts)
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
