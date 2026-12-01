"""V04b (post hoc): are critical objects present on SKIP frames missed BECAUSE of the skip? For every (policy, SKIP frame, critical
object) in V04's replay, compare with (i) the same policy's outcome for that object on the previous frame and (ii) fixed-l's outcome on
the same frame. Reads results/V04_posthoc_safety_stats/objects_by_policy.csv.gz only.
Usage: .venv/bin/python scripts/v04b_skip_counterfactual.py --out results/V04b_skip_counterfactual
"""
import argparse, json
from pathlib import Path
import pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
O = pd.read_csv("results/V04_posthoc_safety_stats/objects_by_policy.csv.gz", dtype={"seq": str})
C = O[O.crit]; L = C[C.policy == "fixed-l"].set_index(["seq", "frame", "tid"]).hit
res = {}
for p in ["temporal heuristic", "MDP (value iteration)", "MDP without safety floor"]:
    P = C[C.policy == p].set_index(["seq", "frame", "tid"]); sk = P[P.action == 0]
    prev = P.hit.reindex([(s, f - 1, t) for s, f, t in sk.index])
    lh = L.reindex(sk.index)
    res[p] = dict(skip_critical_object_frames=int(len(sk)), missed_on_skip=int((~sk.hit).sum()),
                  of_which_also_missed_by_policy_prev_frame=int(((~sk.hit).values & (prev.values == False)).sum()),
                  of_which_detected_by_fixed_l_same_frame=int(((~sk.hit).values & (lh.values == True)).sum()),
                  skip_induced_upper_bound=int(((~sk.hit).values & (prev.values == True)).sum()))
(out / "skip_counterfactual.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
