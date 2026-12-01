"""E04: trace-driven comparison of scheduling policies on KITTI tracking with sequence-grouped CV.

Each of the 21 sequences is a test sequence exactly once (k-fold over sequences). Tunable policies
(per-frame adaptive, temporal heuristic, MDP) are tuned on the training sequences of each fold with
one common selection rule:
    minimise mean energy/frame  s.t.  critical_recall_train >= critical_recall_train(fixed-l) - delta
Energy per action = measured GPU J/frame from E01 (median over repetitions). Skip = 0 J of GPU
inference (detections reused). This is a trace-driven simulation using cached real detector outputs
and real measured costs. It is not an end-to-end run (see E05 for the closed-loop validation).

Usage: .venv/bin/python scripts/e04_policies.py --family v11 --precision fp16 --out results/E04_v11_fp16
"""
import argparse, itertools, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ea710 import scheduling as sch  # noqa: E402
from ea710.detectors import FAMILIES, Detections  # noqa: E402
from ea710.kitti_tracking import load_sequences  # noqa: E402
from ea710.metrics import summarize  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--family", default="v11"); ap.add_argument("--precision", default="fp16")
ap.add_argument("--cache", default="results/E02_cache"); ap.add_argument("--profile", default="results/E01_profile")
ap.add_argument("--out", required=True); ap.add_argument("--folds", type=int, default=3)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--delta", type=float, default=0.005)
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--shuffle-folds", action="store_true",
                help="greedy frame balancing over the SHUFFLED order (seed-dependent folds). Default (as used for E04): "
                     "greedy over sequences sorted by length, which makes the folds independent of --seed")
ap.add_argument("--energy-source", default="", help="override: comma list of 4 J/frame values n,s,m,l")
args = ap.parse_args()
out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
rng = np.random.default_rng(args.seed)
models = FAMILIES[args.family]

# ---------------------------------------------------------------- costs from E01
prof = pd.read_json(Path(args.profile) / "runs.jsonl", lines=True)
E = np.zeros(5); LAT = np.zeros(5); P95 = np.zeros(5)
for i, m in enumerate(models):
    r = prof[(prof.model == m) & (prof.precision == args.precision)]
    assert len(r), f"no profile for {m} {args.precision}"
    E[i + 1] = r.j_per_frame.median(); LAT[i + 1] = r.lat_mean_ms.median(); P95[i + 1] = r.lat_p95_ms.median()
if args.energy_source:
    E[1:] = [float(x) for x in args.energy_source.split(",")]
LAT[0] = 0.0; P95[0] = 0.0
costs = sch.Costs(E, LAT, P95)

# ---------------------------------------------------------------- traces
def load_dets(path, T):
    z = np.load(path); n = z["n"]; assert len(n) == T, (path, len(n), T)
    idx = np.concatenate([[0], np.cumsum(n)])
    return [Detections(z["boxes"][idx[t]:idx[t + 1]], z["conf"][idx[t]:idx[t + 1]], z["cls"][idx[t]:idx[t + 1]])
            for t in range(T)]

seqs = load_sequences("data/kitti_tracking")
traces = []
for s in seqs:
    gts = [s.gt[f] for f in range(s.n_frames)]
    dets = [load_dets(Path(args.cache) / f"{m}_{args.precision}" / f"{s.seq_id}.npz", s.n_frames) for m in models]
    feats = np.load(Path(args.cache) / "features" / f"{s.seq_id}.npy")
    tr = sch.SeqTrace(s.seq_id, dets, gts, feats); tr.prepare(); traces.append(tr)
print("loaded", len(traces), "sequences,", sum(t.T for t in traces), "frames", flush=True)

# folds balanced by frame count (greedy on shuffled order)
order = rng.permutation(len(traces)); fold_of = np.zeros(len(traces), int); load = np.zeros(args.folds)
for i in (order if args.shuffle_folds else sorted(order, key=lambda i: -traces[i].T)):
    f = int(np.argmin(load)); fold_of[i] = f; load[f] += traces[i].T


def run(policy, trs):
    return [sch.simulate(policy, t, costs) for t in trs]


def agg(results):
    s = summarize([m for r in results for m in r.matches])
    T = sum(len(r.actions) for r in results)
    acts = np.concatenate([r.actions for r in results])
    s["energy_j_per_frame"] = sum(r.energy_j for r in results) / T
    s["switches_per_100f"] = 100 * sum(r.n_switches for r in results) / T
    runs = []
    for r in results:
        a = r.actions; b = np.flatnonzero(np.diff(a)) + 1; runs += list(np.diff(np.concatenate([[0], b, [len(a)]])))
    s["mean_residence_frames"] = float(np.mean(runs))
    s["lat_mean_ms"] = float(np.mean(np.concatenate([r.latency_ms for r in results])))
    used = [a for a in range(5) if (acts == a).any()]
    s["lat_p95_worst_ms"] = float(max(costs.latency_p95_ms[a] for a in used))
    for a in range(5):
        s[f"share_{sch.ACTIONS[a]}"] = float((acts == a).mean())
    return s


def select(cands, train_tr, ref_cr):
    """cands: list of (name, params, policy). Returns best per rule + table of all on train."""
    rows = []
    for name, params, pol in cands:
        s = agg(run(pol, train_tr)); rows.append(dict(policy=name, params=json.dumps(params), **s))
    df = pd.DataFrame(rows)
    ok = df[df.critical_recall >= ref_cr - args.delta]
    best = (ok if len(ok) else df.sort_values("critical_recall", ascending=False).head(1)).sort_values(
        ["energy_j_per_frame", "critical_recall"], ascending=[True, False]).iloc[0]
    return best, df


heur_grid = [dict(crit_level=c, busy_level=b, some_level=so, empty_level=sch.N, dwell=d, allow_skip=k)
             for c, b, so, d, k in itertools.product([sch.M, sch.L], [sch.S, sch.M, sch.L], [sch.N, sch.S, sch.M],
                                                     [0, 2, 5, 10], [False, True]) if c >= b >= so]
mdp_grid = [dict(w_energy=w, safety_floor=f, w_switch=sw) for w, f, sw in
            itertools.product(np.round(np.logspace(-2, 1.5, 15), 4), [False, True], [0.0, 0.05, 0.2, 0.5])]

from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: E402

test_results = {}; selected = []; train_tables = []; test_sweeps = []
for f in range(args.folds):
    tr_tr = [traces[i] for i in range(len(traces)) if fold_of[i] != f]
    te_tr = [traces[i] for i in range(len(traces)) if fold_of[i] == f]
    ref = agg(run(sch.FixedPolicy(sch.L), tr_tr))["critical_recall"]
    fold_pols = {}
    for a in (sch.N, sch.S, sch.M, sch.L):
        fold_pols[f"fixed-{sch.ACTIONS[a]}"] = sch.FixedPolicy(a)
    fold_pols["oracle (non-deployable)"] = sch.OraclePolicy(costs)
    # per-frame adaptive: label = light model misses a critical object that the heavy model finds
    X = np.concatenate([t.img_feats for t in tr_tr]); y = np.concatenate([(t.miss_fresh[0] > t.miss_fresh[3]) for t in tr_tr]).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=args.seed).fit(X, y)
    # thresholds are tuned on OUT-OF-FOLD probabilities of the training sequences (nested, grouped by sequence),
    # so that in-sample overfitting of the classifier does not make the thresholds over-aggressive
    probs = {}
    inner = np.arange(len(tr_tr)) % 3
    for k in range(3):
        fit_idx = [i for i in range(len(tr_tr)) if inner[i] != k]
        Xi = np.concatenate([tr_tr[i].img_feats for i in fit_idx])
        yi = np.concatenate([(tr_tr[i].miss_fresh[0] > tr_tr[i].miss_fresh[3]) for i in fit_idx]).astype(int)
        ci = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=args.seed).fit(Xi, yi)
        for i in range(len(tr_tr)):
            if inner[i] == k:
                probs[tr_tr[i].seq_id] = ci.predict_proba(tr_tr[i].img_feats)[:, 1]
    for t in te_tr:  # test sequences: the classifier fit on all training sequences
        probs[t.seq_id] = clf.predict_proba(t.img_feats)[:, 1]
    ptr = np.concatenate([probs[t.seq_id] for t in tr_tr])
    qs = np.quantile(ptr, [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    cands = [("per-frame", dict(th=[float(a), float(b), float(c)]), sch.PerFrameAdaptive(clf, (a, b, c), prob_cache=probs))
             for a, b, c in itertools.combinations(sorted(set(np.round(qs, 6))), 3)]
    cands += [("per-frame", dict(th=[0.0, 0.0, 0.0]), sch.PerFrameAdaptive(clf, (0.0, 0.0, 0.0), prob_cache=probs))]
    print(f"fold {f}: classifier fit, {len(cands)} per-frame candidates", time.strftime("%H:%M:%S"), flush=True)
    best_pf, df_pf = select(cands, tr_tr, ref)
    print(f"fold {f}: per-frame selected", time.strftime("%H:%M:%S"), flush=True)
    fold_pols["per-frame adaptive"] = sch.PerFrameAdaptive(clf, tuple(json.loads(best_pf.params)["th"]), prob_cache=probs)
    # temporal heuristic
    best_h, df_h = select([("temporal-heuristic", g, sch.TemporalHeuristic(**g)) for g in heur_grid], tr_tr, ref)
    fold_pols["temporal heuristic"] = sch.TemporalHeuristic(**json.loads(best_h.params))
    # MDP
    model = sch.estimate_mdp(tr_tr)
    mdp_c = []
    for g in mdp_grid:
        pi, V, Q, it = sch.solve_mdp(model, costs, g["w_energy"], g["w_switch"], safety_floor=g["safety_floor"])
        mdp_c.append(("mdp", g, sch.MDPPolicy(pi)))
    best_m, df_m = select(mdp_c, tr_tr, ref)
    gm = json.loads(best_m.params)
    pi, V, Q, it = sch.solve_mdp(model, costs, gm["w_energy"], gm["w_switch"], safety_floor=gm["safety_floor"])
    fold_pols["MDP (value iteration)"] = sch.MDPPolicy(pi)
    np.save(out / f"mdp_policy_fold{f}.npy", pi); np.save(out / f"mdp_counts_fold{f}.npy", model.count)
    # MDP ablation: same tuning restricted to configurations WITHOUT the safety floor
    best_mf, _ = select([c for c in mdp_c if not c[1]["safety_floor"]], tr_tr, ref)
    gmf = json.loads(best_mf.params)
    pif, *_ = sch.solve_mdp(model, costs, gmf["w_energy"], gmf["w_switch"], safety_floor=False)
    fold_pols["MDP without safety floor"] = sch.MDPPolicy(pif)
    # MDP ablation: switching penalty fixed at 0 (to measure the stability effect of w_switch)
    best_m0, _ = select([c for c in mdp_c if c[1]["w_switch"] == 0.0], tr_tr, ref)
    gm0 = json.loads(best_m0.params)
    pi0, *_ = sch.solve_mdp(model, costs, gm0["w_energy"], 0.0, safety_floor=gm0["safety_floor"])
    fold_pols["MDP without switch penalty"] = sch.MDPPolicy(pi0)
    for d in (df_pf, df_h, df_m):
        d["fold"] = f; train_tables.append(d)
    selected.append(dict(fold=f, test_seqs=[t.seq_id for t in te_tr], ref_train_cr=ref,
                         per_frame=json.loads(best_pf.params), heuristic=json.loads(best_h.params),
                         mdp=gm, mdp_nofloor=gmf, mdp_noswitch=gm0, clf_train_pos_rate=float(y.mean())))
    for name, pol in fold_pols.items():
        test_results.setdefault(name, []).extend(run(pol, te_tr))
    # test-set sweeps for Pareto visualisation only (never used for selection)
    for name, params, pol in cands[::7] + [("temporal-heuristic", g, sch.TemporalHeuristic(**g)) for g in heur_grid] + mdp_c:
        rs = run(pol, te_tr)
        test_sweeps.append(dict(policy=name, params=json.dumps(params), fold=f,
                                energy_j=sum(r.energy_j for r in rs), frames=sum(len(r.actions) for r in rs),
                                crit_tot=sum(int(m.gt_critical.sum()) for r in rs for m in r.matches),
                                crit_hit=sum(int(((m.gt_best_conf >= 0.25) & m.gt_critical).sum()) for r in rs for m in r.matches)))
    print(f"fold {f} done", selected[-1], flush=True)

# ---------------------------------------------------------------- aggregate + stats
summ = []; per_seq = []
for name, rs in test_results.items():
    s = agg(rs); s["policy"] = name; summ.append(s)
    for r in rs:
        q = agg([r]); q.update(policy=name, seq=r.seq_id); per_seq.append(q)
summ = pd.DataFrame(summ).set_index("policy")
ref_E = summ.loc["fixed-l", "energy_j_per_frame"]
summ["energy_savings_vs_l_pct"] = 100 * (1 - summ.energy_j_per_frame / ref_E)
summ.to_csv(out / "summary.csv"); pd.DataFrame(per_seq).to_csv(out / "per_sequence.csv", index=False)
pd.concat(train_tables).to_csv(out / "train_selection_tables.csv", index=False)
pd.DataFrame(test_sweeps).to_csv(out / "test_sweeps.csv", index=False)
(out / "selected_params.json").write_text(json.dumps(selected, indent=2, default=float))

# cluster bootstrap over sequences: resample sequences, pooled metrics
seq_ids = [t.seq_id for t in traces]
by = {name: {r.seq_id: r for r in rs} for name, rs in test_results.items()}
# per-sequence sufficient statistics: (energy, frames, critical GT, critical hits)
suff = {name: {sid: np.array([r.energy_j, len(r.actions),
                              sum(int(m.gt_critical.sum()) for m in r.matches),
                              sum(int(((m.gt_best_conf >= 0.25) & m.gt_critical).sum()) for m in r.matches)], float)
               for sid, r in d.items()} for name, d in by.items()}
def pooled(name, ids):
    v = np.sum([suff[name][i] for i in ids], axis=0)
    return v[0] / v[1], (v[3] / v[2]) if v[2] else np.nan
boot = []
B = args.boot; draws = [rng.choice(seq_ids, len(seq_ids), replace=True) for _ in range(B)]
base = {tuple(d): pooled("fixed-l", d) for d in map(tuple, draws)}
for name in by:
    sav, dcr = [], []
    for d in map(tuple, draws):
        e, c = pooled(name, d); e0, c0 = base[d]; sav.append(100 * (1 - e / e0)); dcr.append(100 * (c - c0))
    e, c = pooled(name, seq_ids); e0, c0 = pooled("fixed-l", seq_ids)
    boot.append(dict(policy=name, savings_pct=100 * (1 - e / e0), savings_ci_lo=np.percentile(sav, 2.5),
                     savings_ci_hi=np.percentile(sav, 97.5), d_crit_recall_pp=100 * (c - c0),
                     d_crit_ci_lo=np.percentile(dcr, 2.5), d_crit_ci_hi=np.percentile(dcr, 97.5)))
pd.DataFrame(boot).to_csv(out / "bootstrap_vs_fixed_l.csv", index=False)

# paired per-sequence Wilcoxon tests
from scipy.stats import wilcoxon  # noqa: E402
ps = pd.DataFrame(per_seq); tests = []
pairs = [("MDP (value iteration)", "per-frame adaptive"), ("temporal heuristic", "per-frame adaptive"),
         ("MDP (value iteration)", "temporal heuristic"), ("MDP (value iteration)", "fixed-l"),
         ("temporal heuristic", "fixed-l"), ("per-frame adaptive", "fixed-l"), ("MDP (value iteration)", "fixed-m"),
         ("temporal heuristic", "fixed-m"), ("MDP without safety floor", "MDP (value iteration)"),
         ("MDP without switch penalty", "MDP (value iteration)")]
for a, b in pairs:
    A = ps[ps.policy == a].set_index("seq"); Bq = ps[ps.policy == b].set_index("seq")
    for metric in ["energy_j_per_frame", "critical_recall", "mAP50", "switches_per_100f"]:
        x = (A[metric] - Bq[metric]).dropna()
        try:
            p = wilcoxon(x).pvalue if (x != 0).any() else 1.0
        except ValueError:
            p = float("nan")
        tests.append(dict(a=a, b=b, metric=metric, median_diff=float(x.median()), n=len(x), p_wilcoxon=float(p)))
pd.DataFrame(tests).to_csv(out / "paired_tests.csv", index=False)
# example traces for plotting
np.savez(out / "traces_actions.npz", **{f"{name}|{r.seq_id}": r.actions for name, rs in test_results.items() for r in rs})
(out / "meta.json").write_text(json.dumps(dict(family=args.family, precision=args.precision, energy_j=E.tolist(),
    latency_ms=LAT.tolist(), p95_ms=P95.tolist(), folds=args.folds, seed=args.seed, delta=args.delta, shuffle_folds=args.shuffle_folds,
    fold_of={traces[i].seq_id: int(fold_of[i]) for i in range(len(traces))}, t=time.strftime("%Y-%m-%dT%H:%M:%S")), indent=2))
pd.set_option("display.width", 250)
print(summ[["energy_j_per_frame", "energy_savings_vs_l_pct", "critical_recall", "mAP50", "recall", "precision",
            "switches_per_100f", "mean_residence_frames", "share_skip", "share_n", "share_s", "share_m", "share_l"]].round(4))
print(pd.DataFrame(boot).round(3))
