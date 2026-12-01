"""V05 (final QA; no inference, no re-tuning beyond reconstructing a documented selection):

(1) Reconstruct the PROSPECTIVELY SPECIFIED (run-1 grid, w_sw in {0, 0.05}) MDP for YOLO11 FP16: per E04 fold, re-estimate the MDP from
    the fold's training traces (counts must equal the stored E04 mdp_counts_fold*.npy), solve with the per-fold parameters selected
    from that grid (results/V02_sensitivity_final/mdp_grid_sensitivity.csv), replay on the fold's test sequences, and verify against the
    stored E04 test sweep for the same parameters. Also re-solve the exploratory (reported) configuration and check it equals the stored
    E04 policy tables.
(2) Full Table-IV row for the original-grid MDP: J/frame, savings and Delta-CR with cluster-bootstrap CIs (B=2000, seed 0, same estimator
    as E04), CR, mAP50, switches/100 frames, action mix, one-sided non-inferiority bound (B=10000), and a paired comparison with the
    heuristic.
(3) Unobserved (state, action) pairs: how often held-out frames reach a state whose chosen action had < 5 training counts or whose
    large-detector action was never observed (zero-future-value convention), for both MDP configurations.
(4) Exact SKIP counterfactual: a critical miss on a SKIP frame is attributable to the skip iff the detector that produced the stale output,
    run fresh on the current frame, detects the object (gt_best_conf >= 0.25).
(5) Temporal-miss metrics for the original-grid MDP and paired sequence-bootstrap CIs of differences vs fixed-l for all policies
    (from results/V04_posthoc_safety_stats/objects_by_policy.csv.gz plus the original-grid replay).
Usage: .venv/bin/python scripts/v05_original_grid_and_checks.py --out results/V05_original_grid_and_checks
"""
import argparse, ast, json, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ea710 import datasets as D, policy_eval as PE, scheduling as sch  # noqa: E402
from ea710.metrics import summarize  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--seed", type=int, default=0); args = ap.parse_args()
out = ROOT / args.out; out.mkdir(parents=True, exist_ok=False)
E04 = ROOT / "results/E04_v11_fp16"; meta = json.loads((E04 / "meta.json").read_text()); fold_of = meta["fold_of"]
MODELS = [f"yolo11{m}" for m in "nsml"]; costs = PE.costs_from_profile(ROOT / "results/E01_profile/runs.jsonl", MODELS, "fp16")
seqs = D.load_kitti(ROOT / "data/kitti_tracking"); trs = PE.load_traces(seqs, ROOT / "results/E02_cache", MODELS, "fp16")
TR = {t.seq_id: t for t in trs}; SEQ = sorted(TR)
g = pd.read_csv(ROOT / "results/V02_sensitivity_final/mdp_grid_sensitivity.csv")
orig = ast.literal_eval(g[g.grid.str.startswith("run-1")].chosen.iloc[0]); expl = ast.literal_eval(g[g.grid.str.startswith("run-2")].chosen.iloc[0])
sweeps = pd.read_csv(E04 / "test_sweeps.csv")
log = {}
res = {"MDP original grid": [], "MDP exploratory (reported)": []}; pis = {}; models = {}
for f in range(3):
    tr = [TR[s] for s in SEQ if fold_of[s] != f]; te = [TR[s] for s in SEQ if fold_of[s] == f]
    mdl = sch.estimate_mdp(tr); models[f] = mdl
    stored = np.load(E04 / f"mdp_counts_fold{f}.npy")
    assert np.array_equal(mdl.count, stored), f"counts differ fold {f}"
    for name, plist in [("MDP original grid", orig), ("MDP exploratory (reported)", expl)]:
        p = plist[f]; pi, V, Q, it = sch.solve_mdp(mdl, costs, w_energy=p["w_energy"], w_switch=p["w_switch"], safety_floor=p["safety_floor"])
        pis[(name, f)] = pi
        if name.startswith("MDP exploratory"):
            assert np.array_equal(pi, np.load(E04 / f"mdp_policy_fold{f}.npy")), f"exploratory policy differs fold {f}"
        rr = PE.run(sch.MDPPolicy(pi), te, costs); res[name] += rr
        e = sum(r.energy_j for r in rr); n = sum(len(r.actions) for r in rr)
        ch = sum(int(((m.gt_best_conf >= 0.25) & m.gt_critical).sum()) for r in rr for m in r.matches)
        sw = sweeps[(sweeps.policy == "mdp") & (sweeps.fold == f)]
        key = [x for x in sw.params if json.loads(x) == {"w_energy": p["w_energy"], "w_switch": p["w_switch"], "safety_floor": p["safety_floor"]}
               or json.loads(x) == p]
        if key:
            r0 = sw[sw.params == key[0]].iloc[0]
            assert abs(r0.energy_j - e) < 1e-6 and int(r0.crit_hit) == ch, (name, f)
            log[f"{name}|fold{f}|matches_E04_test_sweep"] = True
        else:
            log[f"{name}|fold{f}|matches_E04_test_sweep"] = "params not in sweep table"
print(json.dumps(log, indent=1), flush=True)

# baseline runs (fixed-l, heuristic from stored E04 actions) via replay
acts = np.load(E04 / "traces_actions.npz")


class Replay(sch.Policy):
    def __init__(self, a): self.a = a
    def act(self, t, a_prev, last_obs, trace): return int(self.a[t])


for p in ["fixed-l", "fixed-m", "temporal heuristic", "per-frame adaptive"]:
    res[p] = [sch.simulate(Replay(acts[f"{p}|{s}"]), TR[s], costs) for s in SEQ]
by = {k: PE.suff_stats(v) for k, v in res.items()}
bs = PE.cluster_bootstrap(by, B=2000, seed=args.seed).set_index("policy")
rows = []
for k, rr in res.items():
    a = np.concatenate([r.actions for r in rr]); n = len(a); sw = sum(r.n_switches for r in rr)
    m = summarize([x for r in rr for x in r.matches])
    rows.append(dict(policy=k, j_per_frame=sum(r.energy_j for r in rr) / n, savings=bs.loc[k, "savings_pct"], sav_lo=bs.loc[k, "savings_lo"],
                     sav_hi=bs.loc[k, "savings_hi"], cr=100 * m["critical_recall"], d_cr=bs.loc[k, "d_cr_pp"], dcr_lo=bs.loc[k, "d_cr_lo"],
                     dcr_hi=bs.loc[k, "d_cr_hi"], map50=m["mAP50"], sw_per_100=100 * sw / n,
                     **{f"share_{x}": 100 * float((a == i).mean()) for i, x in enumerate(sch.ACTIONS)}))
np.savez_compressed(out / "actions_mdp_original_grid.npz", **{f"MDP original grid|{r.seq_id}": r.actions for r in res["MDP original grid"]})
for row in rows:
    rr = res[row["policy"]]; a = np.concatenate([r.actions for r in rr])
    runs = [len(x) for r in rr for x in np.split(r.actions, np.where(np.diff(r.actions) != 0)[0] + 1)]
    row["residence"] = float(np.mean(runs)); row["lat_ms"] = float(np.mean(costs.latency_ms[a]))
T = pd.DataFrame(rows); T.to_csv(out / "table_iv_rows.csv", index=False); print(T.round(3).to_string(), flush=True)
# one-sided NI and paired difference vs heuristic (B=10000)
rng = np.random.default_rng(args.seed); B = 10000
W = np.stack([np.bincount(rng.integers(0, len(SEQ), len(SEQ)), minlength=len(SEQ)) for _ in range(B)]).astype(float)
M = {k: np.stack([by[k][s] for s in SEQ]) for k in by}
def pooled(k): v = M[k]; return (W @ v[:, 0]) / (W @ v[:, 1]), 100 * (W @ v[:, 3]) / (W @ v[:, 2])
eL, cL = pooled("fixed-l"); ni = {}
for k in ["MDP original grid", "MDP exploratory (reported)", "temporal heuristic"]:
    e, c = pooled(k); d = c - cL; ni[k] = dict(lb95_one_sided=float(np.percentile(d, 5)), prop_ge_minus_0_5=float((d >= -0.5).mean()))
eo, co = pooled("MDP original grid"); eh, chh = pooled("temporal heuristic")
dsav = 100 * (eo - eh) / eL  # positive = heuristic uses more energy -> MDP orig saves more
pt = lambda k: (M[k][:, 0].sum() / M[k][:, 1].sum(), 100 * M[k][:, 3].sum() / M[k][:, 2].sum())  # noqa: E731
(peo, pco), (peh, pch), (pel, pcl) = pt("MDP original grid"), pt("temporal heuristic"), pt("fixed-l")
paired = dict(heur_minus_mdporig_savings_pp=float(100 * (peo - peh) / pel), ci=[float(np.percentile(dsav, 2.5)), float(np.percentile(dsav, 97.5))],
              heur_minus_mdporig_dcr_pp=float(pch - pco), ci_dcr=[float(np.percentile(chh - co, 2.5)), float(np.percentile(chh - co, 97.5))])
log.update(noninferiority=ni, paired_heuristic_vs_mdp_original=paired)

# (3) unobserved pairs on held-out frames
unobs = {}
for name in ["MDP original grid", "MDP exploratory (reported)"]:
    cnt_low = 0; zero_l = 0; tot = 0
    for s in SEQ:
        f = fold_of[s]; mdl = models[f]; pi = pis[(name, f)]; tr = TR[s]
        r = sch.simulate(sch.MDPPolicy(pi), tr, costs); a = r.actions; a_prev = sch.L; obs = None; last = None
        for t in range(tr.T):
            if obs is not None:
                st = sch.state_index(obs, a_prev); tot += 1
                cnt_low += int(mdl.count[st, a[t]] < 5); zero_l += int(mdl.count[st, sch.L] == 0)
            if a[t] == sch.SKIP:
                obs = tr.obs[last][t - 1]
            else:
                last = a[t] - 1; obs = tr.obs[last][t]
            a_prev = a[t]
    unobs[name] = dict(heldout_decisions=tot, chosen_action_count_below_5=cnt_low, state_with_unobserved_large_action=zero_l)
log["unobserved_pairs"] = unobs
# how many (s, l) pairs have zero counts in training, per fold
log["zero_count_large_pairs_per_fold"] = {f: int((models[f].count[:, sch.L] == 0).sum()) for f in range(3)}

# (4) exact SKIP counterfactual
skip = {}
for name in ["MDP original grid", "MDP exploratory (reported)"]:
    n_skip_crit = n_miss = n_attr = n_lhit = 0
    for r in res[name]:
        tr = TR[r.seq_id]; last = None
        for t, a in enumerate(r.actions):
            if a == sch.SKIP:
                stale = r.matches[t]; fresh = tr.match(last, t, stale=False); lfresh = tr.match(3, t, stale=False)
                crit = stale.gt_critical; miss = crit & (stale.gt_best_conf < 0.25)
                n_skip_crit += int(crit.sum()); n_miss += int(miss.sum())
                n_attr += int((miss & (fresh.gt_best_conf >= 0.25)).sum()); n_lhit += int((miss & (lfresh.gt_best_conf >= 0.25)).sum())
            else:
                last = a - 1
    skip[name] = dict(critical_object_frames_on_skip=n_skip_crit, missed=n_miss, attributable_same_detector_fresh=n_attr, detected_by_fixed_l_fresh=n_lhit)
log["skip_counterfactual_exact"] = skip
print(json.dumps({k: log[k] for k in ["noninferiority", "paired_heuristic_vs_mdp_original", "unobserved_pairs", "zero_count_large_pairs_per_fold", "skip_counterfactual_exact"]}, indent=1), flush=True)

# (5) temporal metrics with paired sequence-bootstrap differences vs fixed-l
O = pd.read_csv(ROOT / "results/V04_posthoc_safety_stats/objects_by_policy.csv.gz", dtype={"seq": str})
rows = []
for r in res["MDP original grid"]:
    s = r.seq_id; sq = next(x for x in seqs if x.seq_id == s)
    for t, m in enumerate(r.matches):
        gt = sq.gt[t]
        for j in range(len(gt.classes)):
            if gt.critical[j]:
                rows.append(("MDP original grid", s, t, int(gt.track_ids[j]), "", int(gt.classes[j]), float(gt.depth[j]), True,
                             bool(m.gt_best_conf[j] >= 0.25), int(r.actions[t])))
O = pd.concat([O[O.crit], pd.DataFrame(rows, columns=O.columns)])


def per_seq(df):
    out = {}
    for s, g2 in df.groupby("seq"):
        runs3 = 0; nf = 0; never = 0; tracks = 0; cov = []
        for tid, gg in g2.sort_values("frame").groupby("tid"):
            f = gg.frame.values; h = gg.hit.values; seg = np.concatenate([[0], np.cumsum(np.diff(f) != 1)]); tracks += 1; nf += len(h)
            never += int(not h.any()); cov.append(h.mean())
            for sg in np.unique(seg):
                rr = 0
                for x in np.append(h[seg == sg], True):
                    if not x: rr += 1
                    else:
                        runs3 += int(rr >= 3); rr = 0
        out[s] = np.array([runs3, nf, never, tracks, np.sum(cov)], float)
    return out


PS = {p: per_seq(O[O.policy == p]) for p in O.policy.unique()}
Wt = W[:2000]
ref = np.stack([PS["fixed-l"].get(s, np.zeros(5)) for s in SEQ])
trows = []
for p, d in PS.items():
    v = np.stack([d.get(s, np.zeros(5)) for s in SEQ])
    def stat(x): return np.stack([1000 * (Wt @ x[:, 0]) / (Wt @ x[:, 1]), Wt @ x[:, 2], 100 * (Wt @ x[:, 4]) / (Wt @ x[:, 3])], 1)
    diff = stat(v) - stat(ref); point = [1000 * v[:, 0].sum() / v[:, 1].sum() - 1000 * ref[:, 0].sum() / ref[:, 1].sum(),
                                         v[:, 2].sum() - ref[:, 2].sum(), 100 * v[:, 4].sum() / v[:, 3].sum() - 100 * ref[:, 4].sum() / ref[:, 3].sum()]
    trows.append(dict(policy=p, runs3_per1000=1000 * v[:, 0].sum() / v[:, 1].sum(), d_runs3=point[0], d_runs3_lo=np.percentile(diff[:, 0], 2.5),
                      d_runs3_hi=np.percentile(diff[:, 0], 97.5), never=int(v[:, 2].sum()), d_never=point[1], d_never_lo=np.percentile(diff[:, 1], 2.5),
                      d_never_hi=np.percentile(diff[:, 1], 97.5), coverage=100 * v[:, 4].sum() / v[:, 3].sum(), d_cov=point[2],
                      d_cov_lo=np.percentile(diff[:, 2], 2.5), d_cov_hi=np.percentile(diff[:, 2], 97.5)))
TT = pd.DataFrame(trows); TT.to_csv(out / "temporal_paired_vs_fixed_l.csv", index=False); print(TT.round(2).to_string())
(out / "summary.json").write_text(json.dumps(log, indent=1, default=float))
