"""V04: post-hoc analyses of the E04 YOLO11 FP16 held-out results from stored actions + cached detections (no inference, no re-tuning).
All analyses here are POST HOC (designed after the primary results were known) and are labelled as such in the report.

(1) Exact replay: every policy's stored E04 action sequence is replayed through the E04 simulator (same constraints, same cached
    detections); pooled energy and critical recall must equal E04 per_sequence.csv (asserted).
(2) Temporal missed-detection analysis on the PRIMARY critical definition (persons + vehicles with depth < 20 m), per critical track
    (sequence, KITTI track id), over the frames in which the object is evaluable and critical:
      - consecutive-miss runs (frames; 1 frame = 100 ms): rate of runs >= 3 and >= 5 frames per 1,000 critical-object frames, max;
      - time to first detection after a track first becomes critical (frames; never-detected tracks counted separately);
      - per-track coverage (share of critical frames detected) and persistent misses (tracks never detected while critical);
      - SKIP frames: critical miss rate on SKIP frames vs. detector frames; frames to recovery after a miss on a SKIP frame.
(3) Ontology / criticality sensitivity: pooled dCR vs fixed-l (cluster bootstrap over sequences) under alternative critical sets:
    primary; cyclists excluded; pedestrians only; nearby vehicles only (<20 m); persons + vehicles < 10 m; persons + vehicles < 30 m.
    Policies were tuned on the primary definition; only the scoring changes.
(4) One-sided paired non-inferiority vs fixed-l at the PRESPECIFIED margin 0.5 pp: one-sided 95% lower bound of pooled dCR
    (5th percentile of a paired cluster bootstrap, B=10000) and the proportion of resamples with dCR >= -0.5 pp.
(5) Energy-cost variability: savings recomputed with each detector's cost drawn from its three E01 repetitions, jointly with the
    sequence bootstrap (B=10000), vs. the fixed-cost bootstrap.
Usage: .venv/bin/python scripts/v04_posthoc_safety_stats.py --out results/V04_posthoc_safety_stats
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ea710 import datasets as D, policy_eval as PE, scheduling as sch  # noqa: E402
from ea710.kitti_tracking import KITTI_TO_ONT, KITTI_IGNORE, MIN_BOX_HEIGHT, MAX_OCCLUSION  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--boot", type=int, default=10000)
ap.add_argument("--seed", type=int, default=0); args = ap.parse_args()
out = ROOT / args.out; out.mkdir(parents=True, exist_ok=False)
MODELS = [f"yolo11{m}" for m in "nsml"]; E04 = ROOT / "results/E04_v11_fp16"
costs = PE.costs_from_profile(ROOT / "results/E01_profile/runs.jsonl", MODELS, "fp16")
seqs = D.load_kitti(ROOT / "data/kitti_tracking"); traces = PE.load_traces(seqs, ROOT / "results/E02_cache", MODELS, "fp16")
acts_all = np.load(E04 / "traces_actions.npz")
POLS = ["fixed-l", "fixed-m", "per-frame adaptive", "temporal heuristic", "MDP (value iteration)", "MDP without safety floor"]


def types_in_parser_order(path):
    """KITTI type of each evaluable object, in exactly the order ea710.kitti_tracking.parse_label_file emits them."""
    t = defaultdict(list)
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) < 17 or p[2] in KITTI_IGNORE or p[2] not in KITTI_TO_ONT:
            continue
        y1, y2 = float(p[7]), float(p[9])
        if (y2 - y1) < MIN_BOX_HEIGHT or int(p[4]) > MAX_OCCLUSION:
            continue
        t[int(p[0])].append(p[2])
    return t


class Replay(sch.Policy):
    def __init__(self, a):
        self.a = a

    def act(self, t, a_prev, last_obs, trace):
        return int(self.a[t])


rows = []; chk = []
for s, tr in zip(seqs, traces):
    ty = types_in_parser_order(ROOT / "data/kitti_tracking/training/label_02" / f"{s.seq_id}.txt")
    for p in POLS:
        a = acts_all[f"{p}|{s.seq_id}"]; r = sch.simulate(Replay(a), tr, costs)
        assert np.array_equal(r.actions, a), (p, s.seq_id)
        chk.append(dict(policy=p, seq=s.seq_id, energy=r.energy_j, frames=len(a)))
        for t, m in enumerate(r.matches):
            g = s.gt[t]; types = ty.get(t, [])
            assert len(types) == len(g.classes), (s.seq_id, t)
            for j in range(len(g.classes)):
                rows.append((p, s.seq_id, t, int(g.track_ids[j]), types[j], int(g.classes[j]), float(g.depth[j]), bool(g.critical[j]),
                             bool(m.gt_best_conf[j] >= 0.25), int(a[t])))
O = pd.DataFrame(rows, columns=["policy", "seq", "frame", "tid", "type", "cls", "depth", "crit", "hit", "action"])
O.to_csv(out / "objects_by_policy.csv.gz", index=False)
# (1) replay check against E04 per_sequence
ps = pd.read_csv(E04 / "per_sequence.csv", dtype={"seq": str}); ps["seq"] = ps.seq.str.zfill(4)
for p in POLS:
    d = O[(O.policy == p) & O.crit]; cr = d.hit.mean(); e = ps[ps.policy == p]
    cr4 = (e.critical_recall * e.n_critical).sum() / e.n_critical.sum()
    assert abs(cr - cr4) < 1e-9, (p, cr, cr4)
ck = pd.DataFrame(chk); en = ck.groupby("policy").energy.sum() / ck.groupby("policy").frames.sum()
for p in POLS:
    e = ps[ps.policy == p]; e4 = (e.energy_j_per_frame * e.frames).sum() / e.frames.sum(); assert abs(en[p] - e4) < 1e-9
print("replay reproduces E04 energy and critical recall exactly", flush=True)

SEQ = sorted(O.seq.unique()); rng = np.random.default_rng(args.seed)
Wb = np.stack([np.bincount(rng.integers(0, len(SEQ), len(SEQ)), minlength=len(SEQ)) for _ in range(args.boot)]).astype(float)


def pooled_ratio_boot(num, den):
    """num, den: arrays over SEQ -> point, bootstrap draws of sum(num)/sum(den)."""
    return num.sum() / max(den.sum(), 1e-12), (Wb @ num) / np.maximum(Wb @ den, 1e-12)


# (3) ontology / criticality sensitivity
DEFS = {"primary (persons + vehicles <20 m)": lambda d: d.crit,
        "cyclists excluded": lambda d: d.crit & (d.type != "Cyclist"),
        "pedestrians only": lambda d: d.type.isin(["Pedestrian", "Person_sitting"]),
        "nearby vehicles only (<20 m)": lambda d: (d.cls == 0) & (d.depth < 20),
        "persons + vehicles <10 m": lambda d: (d.cls == 1) | ((d.cls == 0) & (d.depth < 10)),
        "persons + vehicles <30 m": lambda d: (d.cls == 1) | ((d.cls == 0) & (d.depth < 30))}
sens = []
for dn, f in DEFS.items():
    sel = O[f(O)]; G = sel.groupby(["policy", "seq"]).hit.agg(["sum", "count"]).unstack(fill_value=0)
    hl, nl = G.loc["fixed-l", "sum"].reindex(SEQ, fill_value=0).values, G.loc["fixed-l", "count"].reindex(SEQ, fill_value=0).values
    pl, bl = pooled_ratio_boot(hl, nl)
    for p in POLS:
        h, n = G.loc[p, "sum"].reindex(SEQ, fill_value=0).values, G.loc[p, "count"].reindex(SEQ, fill_value=0).values
        pp, bp = pooled_ratio_boot(h, n); d = 100 * (bp - bl)
        sens.append(dict(definition=dn, policy=p, n_critical=int(n.sum()), cr_fixed_l=100 * pl, cr=100 * pp, d_cr=100 * (pp - pl),
                         lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5), lb95_one_sided=np.percentile(d, 5),
                         prop_ge_minus_0_5=float((d >= -0.5).mean())))
sens = pd.DataFrame(sens); sens.to_csv(out / "criticality_sensitivity.csv", index=False)
print(sens[sens.policy.isin(["fixed-m", "per-frame adaptive", "temporal heuristic", "MDP (value iteration)"])][
    ["definition", "policy", "n_critical", "d_cr", "lo", "hi"]].round(2).to_string(), flush=True)

# (4) non-inferiority on the primary definition = the 'primary' rows (one-sided lower bound, margin -0.5 pp prespecified)
ni = sens[sens.definition.str.startswith("primary")][["policy", "d_cr", "lb95_one_sided", "prop_ge_minus_0_5"]].copy()
ni["noninferior_at_0_5pp"] = ni.lb95_one_sided > -0.5; ni.to_csv(out / "noninferiority.csv", index=False); print(ni.round(3).to_string())

# (2) temporal analysis (primary definition), per critical track
C = O[O.crit].sort_values(["policy", "seq", "tid", "frame"])
tm = []
for (p, sq, tid), g in C.groupby(["policy", "seq", "tid"], sort=False):
    f = g.frame.values; h = g.hit.values; a = g.action.values
    seg = np.concatenate([[0], np.cumsum(np.diff(f) != 1)])      # contiguous critical segments
    runs = []
    for sg in np.unique(seg):
        hh = h[seg == sg]; r = 0
        for x in hh:
            if not x:
                r += 1
            elif r:
                runs.append(r); r = 0
        if r:
            runs.append(r)
    first = np.argmax(h) if h.any() else -1
    # recovery after a miss on a SKIP frame: frames until the object is next detected (within the same segment)
    rec = []
    for i in np.where((~h) & (a == 0))[0]:
        nxt = np.where(h[i + 1:] & (seg[i + 1:] == seg[i]))[0]
        rec.append(int(nxt[0] + 1) if len(nxt) else np.nan)
    tm.append(dict(policy=p, seq=sq, tid=tid, n_frames=len(h), n_hit=int(h.sum()), runs=runs, ttfd=(first if first >= 0 else np.nan),
                   never=not h.any(), coverage=h.mean(), skip_frames=int((a == 0).sum()), skip_miss=int(((a == 0) & ~h).sum()),
                   det_frames=int((a != 0).sum()), det_miss=int(((a != 0) & ~h).sum()), recovery=rec))
TM = pd.DataFrame(tm)
summ = []
for p in POLS:
    t = TM[TM.policy == p]; nf = t.n_frames.sum(); allruns = np.concatenate([np.array(r, int) for r in t.runs if len(r)] or [np.zeros(0, int)])
    ttfd = t.ttfd.dropna().values; rec = np.concatenate([np.array(r, float) for r in t.recovery if len(r)] or [np.zeros(0)])
    by = t.groupby("seq")
    r3 = by.apply(lambda x: sum(int((np.array(r) >= 3).sum()) for r in x.runs)).reindex(SEQ, fill_value=0).values
    r5 = by.apply(lambda x: sum(int((np.array(r) >= 5).sum()) for r in x.runs)).reindex(SEQ, fill_value=0).values
    nfs = by.n_frames.sum().reindex(SEQ, fill_value=0).values
    p3, b3 = pooled_ratio_boot(1000 * r3, nfs); p5, b5 = pooled_ratio_boot(1000 * r5, nfs)
    summ.append(dict(policy=p, tracks=len(t), critical_object_frames=int(nf), miss_runs=len(allruns),
                     runs_ge3_per_1000=p3, runs_ge3_lo=np.percentile(b3, 2.5), runs_ge3_hi=np.percentile(b3, 97.5),
                     runs_ge5_per_1000=p5, runs_ge5_lo=np.percentile(b5, 2.5), runs_ge5_hi=np.percentile(b5, 97.5),
                     max_run=int(allruns.max()) if len(allruns) else 0, p95_run=float(np.percentile(allruns, 95)) if len(allruns) else 0,
                     ttfd_median=float(np.median(ttfd)), ttfd_p90=float(np.percentile(ttfd, 90)), ttfd_le2_share=float((ttfd <= 2).mean()),
                     tracks_never_detected=int(t.never.sum()), mean_track_coverage=float(t.coverage.mean()),
                     tracks_cov_ge_50=float((t.coverage >= 0.5).mean()),
                     skip_frame_obj=int(t.skip_frames.sum()), skip_miss_rate=float(t.skip_miss.sum() / max(t.skip_frames.sum(), 1)),
                     det_miss_rate=float(t.det_miss.sum() / max(t.det_frames.sum(), 1)),
                     skip_recovery_median=float(np.nanmedian(rec)) if len(rec) else np.nan,
                     skip_recovery_unrecovered=int(np.isnan(rec).sum()) if len(rec) else 0, skip_misses=len(rec)))
S = pd.DataFrame(summ); S.to_csv(out / "temporal_miss_summary.csv", index=False)
print(S.round(3).T.to_string(), flush=True)
# by type for persistent misses (pedestrian vs vehicle vs cyclist) for fixed-l and MDP
ttype = C[["seq", "tid", "type"]].drop_duplicates(["seq", "tid"]).set_index(["seq", "tid"]).type
TM["type"] = [ttype.get((a, b), "?") for a, b in zip(TM.seq, TM.tid)]
TM.groupby(["policy", "type"]).agg(tracks=("tid", "size"), never=("never", "sum"), coverage=("coverage", "mean")).to_csv(out / "track_coverage_by_type.csv")

# (5) energy-cost variability (E01 three repetitions)
e1 = pd.read_json(ROOT / "results/E01_profile/runs.jsonl", lines=True); e1 = e1[e1.precision == "fp16"]
reps = np.stack([e1[e1.model == m].sort_values("rep").j_per_frame.values for m in MODELS])     # (4, 3)
cnt = {}
for p in POLS + ["fixed-n", "fixed-s"]:
    cnt[p] = np.stack([np.bincount(acts_all[f"{p}|{sq}"], minlength=5) for sq in SEQ]).astype(float)  # (S, 5)
draw = rng.integers(0, 3, size=(args.boot, 4)); Cdraw = np.concatenate([np.zeros((args.boot, 1)), reps[np.arange(4), draw]], axis=1)  # (B,5)
med = np.concatenate([[0], np.median(reps, 1)]); ev = []
for p in POLS + ["fixed-n", "fixed-s"]:
    Ep = (Wb @ cnt[p]) * Cdraw; El = (Wb @ cnt["fixed-l"]) * Cdraw
    sav = 100 * (1 - Ep.sum(1) / El.sum(1))
    Ep0 = (Wb @ cnt[p]) @ med; El0 = (Wb @ cnt["fixed-l"]) @ med; sav0 = 100 * (1 - Ep0 / El0)
    pt = 100 * (1 - cnt[p].sum(0) @ med / (cnt["fixed-l"].sum(0) @ med))
    ev.append(dict(policy=p, savings_point=pt, ci_fixed_costs=(np.percentile(sav0, 2.5), np.percentile(sav0, 97.5)),
                   ci_with_cost_variability=(np.percentile(sav, 2.5), np.percentile(sav, 97.5))))
ev = pd.DataFrame(ev); ev.to_csv(out / "energy_cost_variability.csv", index=False); print(ev.to_string())
(out / "meta.json").write_text(json.dumps(dict(args=vars(args), policies=POLS, e04=str(E04), n_objects_rows=len(O), posthoc=True), indent=1))
