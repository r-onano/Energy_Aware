"""E00: consistency of the two NVML energy mechanisms (scripted version of the original inline E00 protocol).

The original E00 (2026-11-30) was run as an inline script; its console output is results/E00_nvml_validation/output.txt. This script
implements the same protocol so that the check is reproducible:
  (1) idle: time between successive changes of the total-energy counter (expected ~100 ms);
  (2) back-to-back inference on the Ultralytics sample image (bus.jpg) for YOLO11n FP32 and YOLO11l FP16 over a 1 s, 5 s and 15 s
      window; energy per frame from the counter vs. trapezoidal integration of polled power.
It is an internal consistency check between two telemetry mechanisms, not a physical calibration. Refuses to run on battery.
Usage: .venv/bin/python scripts/e00_nvml_validation.py --out results/E00r_nvml_validation_script
"""
import argparse, json, os, sys, time
from pathlib import Path

import cv2
import pynvml
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ea710.detectors import make_detector  # noqa: E402
from ea710.energy import GPUEnergyMeter  # noqa: E402
import ultralytics  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); args = ap.parse_args()
ac = Path("/sys/class/power_supply/ADP1/online")
if ac.exists() and ac.read_text().strip() != "1":
    raise SystemExit("on battery power: refusing to measure")
out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
meter = GPUEnergyMeter(poll_interval_s=0.01); h = meter.h
# (1) counter update period at idle
t0 = time.perf_counter(); last = pynvml.nvmlDeviceGetTotalEnergyConsumption(h); changes = []
while time.perf_counter() - t0 < 1.3:
    c = pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
    if c != last:
        changes.append(round(1000 * (time.perf_counter() - t0))); last = c
    time.sleep(0.001)
img = cv2.imread(os.path.join(os.path.dirname(ultralytics.__file__), "assets", "bus.jpg"))
rows = []
for name, prec in [("yolo11n", "fp32"), ("yolo11l", "fp16")]:
    d = make_detector(name, prec); d.warmup(img, 20); time.sleep(1.0)
    for win in [1.0, 5.0, 15.0]:
        meter.start(); t = time.perf_counter(); n = 0
        while time.perf_counter() - t < win:
            d(img); torch.cuda.synchronize(); n += 1
        r = meter.stop()
        rows.append(dict(model=name, precision=prec, window_s=win, frames=n, counter_j_per_frame=r.counter_j / n,
                         integrated_j_per_frame=r.integrated_j / n, rel_diff_pct=100 * (r.integrated_j / r.counter_j - 1)))
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}), flush=True)
        time.sleep(1.0)
res = dict(counter_change_times_ms_idle=changes, runs=rows, gpu=meter.name, date=time.strftime("%Y-%m-%dT%H:%M:%S"))
(out / "result.json").write_text(json.dumps(res, indent=1)); print("counter changes (ms):", changes)
