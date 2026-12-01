"""E12: target-domain energy/latency profile (E01 protocol on frames of a different dataset).

Same protocol as E01: 15 s back-to-back windows, 20 warm-up frames, 1 s pause, 3 repetitions in randomised order, NVML
counter. Frames: --n frames sampled uniformly (seeded) from the E10 manifest sequences. Default models: YOLO11 n/s/m/l FP16.
Because the letterboxed input size depends on the image aspect ratio (KITTI 1242x375 -> 640x224; 1280x720 -> 640x384;
1600x900 -> 640x384), per-frame cost is expected to change across datasets; this profile measures it.
Refuses to run on battery power (energy figures would not be comparable with E01).
Usage: .venv/bin/python scripts/e12_profile_domain.py --e10 results/E10_bdd100k_val --out results/E12_profile_bdd100k
"""
import argparse, json, random, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ea710 import datasets as D  # noqa: E402
from ea710.detectors import FAMILIES, make_detector  # noqa: E402
from ea710.energy import GPUEnergyMeter  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--e10", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=300); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--window", type=float, default=15.0)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--family", default="v11"); ap.add_argument("--precisions", default="fp16")
args = ap.parse_args()
ac = Path("/sys/class/power_supply/ADP1/online")
if ac.exists() and ac.read_text().strip() != "1":
    raise SystemExit("on battery power: refusing to profile (not comparable with E01)")
out = ROOT / args.out; out.mkdir(parents=True, exist_ok=False)
man = json.loads((ROOT / args.e10 / "manifest.json").read_text())
L = {"kitti": lambda: D.load_kitti(man["root"]), "bdd100k_mot": lambda: D.load_bdd100k_mot(man["root"], man["split"], videos=man["seq_ids"]),
     "nuscenes": lambda: D.load_nuscenes(man["root"], man["version"], scenes=man["seq_ids"])}[man["dataset"]]
seqs = [s for s in L() if s.seq_id in set(man["seq_ids"])]
rng = random.Random(args.seed); pool = [s.image_path(t) for s in seqs for t in range(s.n_frames)]
paths = rng.sample(pool, min(args.n, len(pool))); imgs = [cv2.imread(str(p)) for p in paths]
(out / "frames.txt").write_text("\n".join(map(str, paths)))
configs = [(m, p) for m in FAMILIES[args.family] for p in args.precisions.split(",")]
meter = GPUEnergyMeter(poll_interval_s=0.01); idle = meter.idle_power(5.0)
meta = dict(dataset=man["dataset"], gpu=meter.name, image_shape=list(imgs[0].shape), n=len(imgs), reps=args.reps, seed=args.seed,
            idle_w_before=idle.mean_w, start=time.strftime("%Y-%m-%dT%H:%M:%S"))
dets = {}; blocks = [configs[:] for _ in range(args.reps)]
for b in blocks:
    rng.shuffle(b)
for rep, block in enumerate(blocks):
    for name, prec in block:
        d = dets.setdefault((name, prec), make_detector(name, prec)); d.warmup(imgs[0], 20); time.sleep(1.0)
        lat = []; meter.start(); t0 = time.perf_counter(); i = 0
        while time.perf_counter() - t0 < args.window:
            im = imgs[i % len(imgs)]; i += 1; a = time.perf_counter(); d(im); torch.cuda.synchronize(); lat.append((time.perf_counter() - a) * 1e3)
        r = meter.stop(); lat = np.asarray(lat)
        row = dict(model=name, precision=prec, rep=rep, frames=len(lat), wall_s=r.wall_s, energy_counter_j=r.counter_j,
                   energy_integrated_j=r.integrated_j, j_per_frame=r.counter_j / len(lat), mean_w=r.mean_w, n_rejected=r.n_rejected,
                   lat_mean_ms=float(lat.mean()), lat_p95_ms=float(np.percentile(lat, 95)), util=r.mean_util, sm_clock_mhz=r.mean_sm_clock_mhz)
        with open(out / "runs.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
meta["idle_w_after"] = meter.idle_power(5.0).mean_w; meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S")
(out / "meta.json").write_text(json.dumps(meta, indent=1))
