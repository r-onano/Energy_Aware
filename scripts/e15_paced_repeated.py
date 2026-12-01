"""E15: repeated camera-rate-paced closed-loop energy (mains power), PyTorch FP16 and TensorRT INT8 YOLO11 pools.

Protocol (fixed before running): same five held-out KITTI sequences as E05 (0004,0005,0011,0013,0015); frames released at 10 Hz;
policies fixed-l, fixed-m, MDP, heuristic with their E04 fold parameters (E04_v11_fp16 / E04_v11_trtint8); 3 repetitions; policy order
randomised per (sequence, repetition) with seed 0; detections stored during the run and scored AFTER the energy window; GPU
performance state (P-state) and 3 s idle power logged before each run. Refuses to run on battery power. Energy is NVML GPU-board
energy over the whole paced sequence (includes GPU idle between frames). No tuning; no change to any earlier result.
Usage: .venv/bin/python scripts/e15_paced_repeated.py --configs v11_fp16,v11_trtint8 --reps 3 --out results/E15_paced_repeated
"""
import argparse, json, random, sys, time
from pathlib import Path

import cv2
import numpy as np
import pynvml
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ea710 import scheduling as sch  # noqa: E402
from ea710.detectors import FAMILIES, make_detector  # noqa: E402
from ea710.energy import GPUEnergyMeter  # noqa: E402
from ea710.kitti_tracking import load_sequences  # noqa: E402
from ea710.metrics import match_frame, summarize  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--configs", default="v11_fp16,v11_trtint8")
ap.add_argument("--seqs", default="0004,0005,0011,0013,0015"); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--policies", default="fixed-l,fixed-m,MDP (value iteration),temporal heuristic")
args = ap.parse_args()
AC = Path("/sys/class/power_supply/ADP1/online")


def on_mains():
    return (not AC.exists()) or AC.read_text().strip() == "1"


if not on_mains():
    raise SystemExit("on battery power: refusing to measure")
out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
meter = GPUEnergyMeter(poll_interval_s=0.02); rng = random.Random(args.seed)
seqs = {s.seq_id: s for s in load_sequences("data/kitti_tracking")}
log = open(out / "runs.jsonl", "a")
meta = dict(args=vars(args), gpu=meter.name, start=time.strftime("%Y-%m-%dT%H:%M:%S"))
for cfg in args.configs.split(","):
    e04 = Path(f"results/E04_{cfg}"); m4 = json.loads((e04 / "meta.json").read_text()); sel = json.loads((e04 / "selected_params.json").read_text())
    dets = [make_detector(m, m4["precision"]) for m in FAMILIES[m4["family"]]]

    def make_policy(name, fold):
        if name.startswith("fixed-"):
            return sch.FixedPolicy(sch.ACTIONS.index(name.split("-")[1]))
        if name == "MDP (value iteration)":
            return sch.MDPPolicy(np.load(e04 / f"mdp_policy_fold{fold}.npy"))
        return sch.TemporalHeuristic(**sel[fold]["heuristic"])

    for rep in range(args.reps):
        for sid in args.seqs.split(","):
            s = seqs[sid]; fold = m4["fold_of"][sid]; imgs = [cv2.imread(str(s.image_path(f))) for f in range(s.n_frames)]
            for d in dets:
                d.warmup(imgs[0], 10)
            order = args.policies.split(","); rng.shuffle(order)
            for pname in order:
                if not on_mains():
                    raise SystemExit("power source changed to battery during the campaign; stopping (partial results kept)")
                pol = make_policy(pname, fold); pol.reset()
                time.sleep(2.0)
                pstate = int(pynvml.nvmlDeviceGetPerformanceState(meter.h)); idle = meter.idle_power(3.0).mean_w
                a_prev = sch.L; last = None; last_obs = None; last_det = None; acts, outs, lat = [], [], []; sw = 0
                meter.start(); t_start = time.perf_counter()
                for t, img in enumerate(imgs):
                    target = t_start + t * 0.1
                    while time.perf_counter() < target:
                        time.sleep(0.0005)
                    t0 = time.perf_counter(); a = pol.act(t, a_prev, last_obs, None)
                    if a == sch.SKIP and (a_prev == sch.SKIP or last is None):
                        a = sch.L
                    if a == sch.SKIP:
                        od = last_det
                    else:
                        od = dets[a - 1](img); torch.cuda.synchronize()
                        if last is not None and a - 1 != last:
                            sw += 1
                        last = a - 1; last_det = od
                    lat.append((time.perf_counter() - t0) * 1e3); last_obs = sch.observe(od); a_prev = a; acts.append(a); outs.append(od)
                late = time.perf_counter() - (t_start + (len(imgs) - 1) * 0.1)
                r = meter.stop()
                m = summarize([match_frame(o.boxes, o.conf, o.cls, s.gt[t]) for t, o in enumerate(outs)]); acts = np.array(acts)
                row = dict(config=cfg, rep=rep, seq=sid, fold=fold, policy=pname, frames=len(imgs), wall_s=r.wall_s, gpu_energy_j=r.counter_j,
                           j_per_frame=r.counter_j / len(imgs), mean_w=r.mean_w, peak_w=r.peak_w, max_temp_c=r.max_temp_c,
                           pstate_before=pstate, idle_w_before=idle, lat_mean_ms=float(np.mean(lat)), lat_p95_ms=float(np.percentile(lat, 95)),
                           final_frame_late_s=late, switches=sw, critical_recall=m["critical_recall"], n_critical=m["n_critical"],
                           **{f"share_{a}": float((acts == i).mean()) for i, a in enumerate(sch.ACTIONS)})
                log.write(json.dumps(row) + "\n"); log.flush()
                np.save(out / f"actions_{cfg}_rep{rep}_{sid}_{pname.replace(' ', '_')}.npy", acts)
                print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k in
                                  ("config", "rep", "seq", "policy", "j_per_frame", "mean_w", "pstate_before", "idle_w_before")}), flush=True)
    del dets; torch.cuda.empty_cache()
meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S"); (out / "meta.json").write_text(json.dumps(meta, indent=1))
