"""E06: sustained-load thermal characterisation. Runs one detector continuously and records power,
temperature, SM clock and throughput per 10 s bucket (NVML, RTX 4050 Laptop GPU; not Jetson).
Usage: .venv/bin/python scripts/e06_thermal.py --model yolo11l --precision fp16 --minutes 10 --out results/E06_thermal_yolo11l
"""
import argparse, json, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ea710.detectors import Detector  # noqa: E402
from ea710.energy import GPUEnergyMeter  # noqa: E402
from ea710.kitti_tracking import load_sequences  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolo11l"); ap.add_argument("--precision", default="fp16")
ap.add_argument("--minutes", type=float, default=10); ap.add_argument("--out", required=True)
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
s = load_sequences("data/kitti_tracking")[0]
imgs = [cv2.imread(str(s.image_path(f))) for f in range(0, s.n_frames, 3)][:100]
d = Detector(args.model, half=args.precision == "fp16")
meter = GPUEnergyMeter(poll_interval_s=0.5, keep_samples=True)
idle = meter.idle_power(10)
d.warmup(imgs[0], 5)
meter.start(); t0 = time.perf_counter(); buckets = []; n = 0; b0 = t0; c0 = meter.counter_mj(); i = 0
while time.perf_counter() - t0 < args.minutes * 60:
    d(imgs[i % len(imgs)]); i += 1; n += 1
    now = time.perf_counter()
    if now - b0 >= 10:
        torch.cuda.synchronize(); c = meter.counter_mj()
        buckets.append(dict(t_s=now - t0, fps=n / (now - b0), j_per_frame=(c - c0) / 1000 / n, w=(c - c0) / 1000 / (now - b0)))
        n = 0; b0 = now; c0 = c
r = meter.stop()
np.save(out / "samples.npy", np.asarray(r.samples))  # columns: t, W, temp C, SM MHz, util %
(out / "buckets.json").write_text(json.dumps(buckets, indent=1))
(out / "meta.json").write_text(json.dumps(dict(model=args.model, precision=args.precision, minutes=args.minutes,
    idle_w=idle.mean_w, idle_temp_c=idle.mean_temp_c, mean_w=r.mean_w, peak_w=r.peak_w, max_temp_c=r.max_temp_c,
    gpu=meter.name, t=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=2))
print(json.dumps(buckets[:2]), json.dumps(buckets[-2:]), r.max_temp_c)
