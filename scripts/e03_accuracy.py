"""E03: per-detector accuracy on all KITTI tracking training frames (class-aware, pooled), from the E02 cache.
Also writes dataset statistics (evaluable GT, critical objects) used in the report.
Usage: .venv/bin/python scripts/e03_accuracy.py --cache results/E02_cache --out results/E03_accuracy
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ea710.kitti_tracking import load_sequences  # noqa: E402
from ea710.metrics import match_frame, summarize  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--cache", default="results/E02_cache"); ap.add_argument("--out", required=True)
args = ap.parse_args(); out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
seqs = load_sequences("data/kitti_tracking")
rows = []
for d in sorted(p for p in Path(args.cache).iterdir() if p.is_dir() and p.name != "features"):
    model, prec = d.name.rsplit("_", 1)
    ms = []
    for s in seqs:
        f = d / f"{s.seq_id}.npz"
        if not f.exists():
            break
        z = np.load(f); idx = np.concatenate([[0], np.cumsum(z["n"])])
        for t in range(s.n_frames):
            sl = slice(idx[t], idx[t + 1])
            ms.append(match_frame(z["boxes"][sl], z["conf"][sl], z["cls"][sl], s.gt[t]))
    else:
        r = summarize(ms); r.update(model=model, precision=prec); rows.append(r); print(model, prec, round(r["mAP50"], 4), round(r["critical_recall"], 4), flush=True)
pd.DataFrame(rows).to_csv(out / "accuracy.csv", index=False)
# dataset statistics
lens = [s.n_frames for s in seqs]
stats = dict(n_seqs=len(seqs), n_frames=int(sum(lens)), min_len=int(min(lens)), max_len=int(max(lens)),
             n_gt_vehicle=int(sum((s.gt[t].classes == 0).sum() for s in seqs for t in range(s.n_frames))),
             n_gt_person=int(sum((s.gt[t].classes == 1).sum() for s in seqs for t in range(s.n_frames))),
             n_critical=int(sum(s.gt[t].critical.sum() for s in seqs for t in range(s.n_frames))),
             n_ignore=int(sum(len(s.gt[t].ignore_boxes) for s in seqs for t in range(s.n_frames))),
             frames_with_critical=int(sum(bool(s.gt[t].critical.any()) for s in seqs for t in range(s.n_frames))),
             per_seq={s.seq_id: dict(frames=s.n_frames, critical=int(sum(s.gt[t].critical.sum() for t in range(s.n_frames))))
                      for s in seqs})
(out / "dataset_stats.json").write_text(json.dumps(stats, indent=1)); print(json.dumps({k: v for k, v in stats.items() if k != "per_seq"}))
