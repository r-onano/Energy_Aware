"""E01: measured GPU energy / latency per detector configuration (RTX 4050 Laptop GPU, NVML).

Protocol: for each (model, precision), warm up, then cycle through N real KITTI tracking frames back-to-back for a fixed
window (default 15 s, see E00)
(batch 1, imgsz 640, Ultralytics predict path = preprocess + forward + NMS), R repetitions in
randomized interleaved order. Energy from the NVML total-energy counter, cross-checked by
trapezoidal integration of 10 ms power samples.
Usage: .venv/bin/python scripts/e01_profile.py --out results/E01_profile [--n 300 --reps 3]
"""
import argparse, json, platform, random, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ea710.detectors import FAMILIES, make_detector  # noqa: E402
from ea710.energy import GPUEnergyMeter  # noqa: E402
from ea710.kitti_tracking import load_sequences  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=300)
ap.add_argument("--reps", type=int, default=3); ap.add_argument("--window", type=float, default=15.0); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--families", default="v5u,v8,v11"); ap.add_argument("--precisions", default="fp32,fp16")
ap.add_argument("--trt", default="trtfp16,trtint8", help="TensorRT precisions for the YOLO11 family")
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=False)

rng = random.Random(args.seed)
seqs = load_sequences("data/kitti_tracking")
pool = [s.image_path(f) for s in seqs for f in range(s.n_frames)]
paths = rng.sample(pool, args.n)
imgs = [cv2.imread(str(p)) for p in paths]
(out / "frames.txt").write_text("\n".join(str(p) for p in paths))

configs = [(m, p) for f in args.families.split(",") for m in FAMILIES[f] for p in args.precisions.split(",")]
configs += [(m, p) for m in FAMILIES["v11"] for p in args.trt.split(",") if p]
meter = GPUEnergyMeter(poll_interval_s=0.01)
meta = dict(gpu=meter.name, has_energy_counter=meter.has_counter, torch=torch.__version__,
            cuda=torch.version.cuda, python=platform.python_version(), n=args.n, reps=args.reps,
            seed=args.seed, start=time.strftime("%Y-%m-%dT%H:%M:%S"))
import ultralytics; meta["ultralytics"] = ultralytics.__version__
idle = meter.idle_power(5.0)
meta["idle_w_before"] = idle.mean_w
dets = {}
order = [c for _ in range(args.reps) for c in configs]
# randomize order within each repetition block
blocks = [configs[:] for _ in range(args.reps)]
for b in blocks:
    rng.shuffle(b)
rows = []
for rep, block in enumerate(blocks):
    for name, prec in block:
        key = f"{name}:{prec}"
        if key not in dets:
            dets[key] = make_detector(name, prec)
        d = dets[key]
        d.warmup(imgs[0], 20)
        time.sleep(1.0)
        lat = []
        meter.start(); t_start = time.perf_counter(); i = 0
        while time.perf_counter() - t_start < args.window:
            im = imgs[i % len(imgs)]; i += 1
            t0 = time.perf_counter(); d(im); torch.cuda.synchronize(); lat.append((time.perf_counter() - t0) * 1e3)
        r = meter.stop(); lat = np.asarray(lat); nfr = len(lat)
        row = dict(model=name, precision=prec, rep=rep, frames=nfr, wall_s=r.wall_s,
                   energy_counter_j=r.counter_j, energy_integrated_j=r.integrated_j,
                   j_per_frame=(r.counter_j if r.counter_j is not None else r.integrated_j) / nfr,
                   j_per_frame_integrated=r.integrated_j / nfr if r.integrated_j else None,
                   mean_w=r.mean_w, peak_w=r.peak_w, mean_temp_c=r.mean_temp_c, max_temp_c=r.max_temp_c,
                   sm_clock_mhz=r.mean_sm_clock_mhz, util=r.mean_util, n_samples=r.n_samples,
                   n_rejected=r.n_rejected, lat_mean_ms=lat.mean(), lat_p50_ms=np.percentile(lat, 50),
                   lat_p95_ms=np.percentile(lat, 95), lat_p99_ms=np.percentile(lat, 99), fps=nfr / r.wall_s)
        rows.append(row)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
        with open(out / "runs.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        np.save(out / f"lat_{name}_{prec}_rep{rep}.npy", lat)
idle2 = meter.idle_power(5.0)
meta["idle_w_after"] = idle2.mean_w; meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
(out / "meta.json").write_text(json.dumps(meta, indent=2))
