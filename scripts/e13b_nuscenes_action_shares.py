"""E13b: action shares of the frozen (zero-shot) KITTI-tuned MDP and heuristic on nuScenes mini, by time of day.
Reads E10 cache, E12 profile and E11 zero_shot_params.json; no tuning, no inference.
Usage: .venv/bin/python scripts/e13b_nuscenes_action_shares.py  (writes results/E13b_nuscenes_action_shares/action_shares.json)
"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; import os; os.chdir(ROOT); sys.path.insert(0, str(ROOT / "src"))
from ea710 import datasets as D, policy_eval as PE, scheduling as sch
man = json.loads(Path("results/E10_nuscenes_mini/manifest.json").read_text())
seqs = D.load_nuscenes(man["root"], man["version"], scenes=man["seq_ids"], critical="depth20")
models = [f"yolo11{m}" for m in "nsml"]
trs = PE.load_traces(seqs, Path("results/E10_nuscenes_mini/cache"), models, "fp16")
costs = PE.costs_from_profile("results/E12_profile_nuscenes_mini/runs.jsonl", models, "fp16")
p = json.loads(Path("results/E11_kitti_to_nuscenes_mini/zero_shot_params.json").read_text())
pols = {"MDP": sch.MDPPolicy(np.array(p["mdp_pi"])), "heur": sch.TemporalHeuristic(**p["heuristic"])}
tod = {s.seq_id: s.meta["timeofday"] for s in seqs}
out = ROOT / "results/E13b_nuscenes_action_shares"; out.mkdir(parents=True, exist_ok=False); res = {}
for name, pol in pols.items():
    for t in ["day", "night"]:
        acts = np.concatenate([r.actions for r in PE.run(pol, [x for x in trs if tod[x.seq_id] == t], costs)])
        res[f"{name}|{t}"] = dict(frames=int(len(acts)), **{sch.ACTIONS[a]: float((acts == a).mean()) for a in range(5)})
(out / "action_shares.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res))
