"""Reusable policy tuning / evaluation (extracted from scripts/e04_policies.py for cross-dataset use, E11).

Identical rules to E04:
  * selection: minimise mean energy/frame s.t. pooled critical recall on TRAINING traces >= fixed-l's - delta
  * per-frame adaptive: HistGB on 7 causal image features; label = n misses a critical object that l finds;
    thresholds = triples of quantiles of inner out-of-fold probabilities (inner 3-fold by sequence)
  * temporal heuristic grid (104 configurations) and MDP grid (15 w_E x floor on/off x w_sw in {0,.05,.2,.5})
`tests/test_policy_eval.py` and `scripts/e11_transfer.py --reproduce-e04` check that it reproduces E04 on KITTI exactly.
"""
from __future__ import annotations

import itertools, json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence as Seq

import numpy as np
import pandas as pd

from . import scheduling as sch
from .detectors import Detections
from .metrics import summarize

HEUR_GRID = [dict(crit_level=c, busy_level=b, some_level=so, empty_level=sch.N, dwell=d, allow_skip=k)
             for c, b, so, d, k in itertools.product([sch.M, sch.L], [sch.S, sch.M, sch.L], [sch.N, sch.S, sch.M],
                                                     [0, 2, 5, 10], [False, True]) if c >= b >= so]
MDP_GRID = [dict(w_energy=w, safety_floor=f, w_switch=sw) for w, f, sw in
            itertools.product(np.round(np.logspace(-2, 1.5, 15), 4), [False, True], [0.0, 0.05, 0.2, 0.5])]


def load_dets(path, T):
    z = np.load(path); n = z["n"]; assert len(n) == T, (path, len(n), T)
    idx = np.concatenate([[0], np.cumsum(n)])
    return [Detections(z["boxes"][idx[t]:idx[t + 1]], z["conf"][idx[t]:idx[t + 1]], z["cls"][idx[t]:idx[t + 1]]) for t in range(T)]


def load_traces(seqs, cache_dir, models, precision) -> List[sch.SeqTrace]:
    out = []
    for s in seqs:
        gts = [s.gt[f] for f in range(s.n_frames)]
        dets = [load_dets(Path(cache_dir) / f"{m}_{precision}" / f"{s.seq_id}.npz", s.n_frames) for m in models]
        feats = np.load(Path(cache_dir) / "features" / f"{s.seq_id}.npy")
        tr = sch.SeqTrace(s.seq_id, dets, gts, feats); tr.prepare(); out.append(tr)
    return out


def costs_from_profile(profile_jsonl, models, precision) -> sch.Costs:
    prof = pd.read_json(profile_jsonl, lines=True)
    E = np.zeros(5); LAT = np.zeros(5); P95 = np.zeros(5)
    for i, m in enumerate(models):
        r = prof[(prof.model == m) & (prof.precision == precision)]; assert len(r), (m, precision)
        E[i + 1] = r.j_per_frame.median(); LAT[i + 1] = r.lat_mean_ms.median(); P95[i + 1] = r.lat_p95_ms.median()
    return sch.Costs(E, LAT, P95)


def run(policy, trs, costs):
    return [sch.simulate(policy, t, costs) for t in trs]


def agg(results, costs):
    s = summarize([m for r in results for m in r.matches]); T = sum(len(r.actions) for r in results)
    acts = np.concatenate([r.actions for r in results])
    s["energy_j_per_frame"] = sum(r.energy_j for r in results) / T
    s["switches_per_100f"] = 100 * sum(r.n_switches for r in results) / T
    s["lat_mean_ms"] = float(np.mean(np.concatenate([r.latency_ms for r in results])))
    for a in range(5):
        s[f"share_{sch.ACTIONS[a]}"] = float((acts == a).mean())
    return s


def select(cands, train_tr, ref_cr, costs, delta):
    rows = []
    for name, params, pol in cands:
        s = agg(run(pol, train_tr, costs), costs); rows.append(dict(policy=name, params=json.dumps(params), **s))
    df = pd.DataFrame(rows)
    ok = df[df.critical_recall >= ref_cr - delta]
    best = (ok if len(ok) else df.sort_values("critical_recall", ascending=False).head(1)).sort_values(
        ["energy_j_per_frame", "critical_recall"], ascending=[True, False]).iloc[0]
    return best, df


@dataclass
class TunedPolicies:
    policies: Dict[str, sch.Policy]
    params: Dict[str, object]
    clf: object


def tune_on(tr_tr: Seq[sch.SeqTrace], costs: sch.Costs, delta=0.005, seed=0) -> TunedPolicies:
    """Tune per-frame, heuristic and MDP on training traces only (exactly as one E04 fold)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    ref = agg(run(sch.FixedPolicy(sch.L), tr_tr, costs), costs)["critical_recall"]
    X = np.concatenate([t.img_feats for t in tr_tr]); y = np.concatenate([(t.miss_fresh[0] > t.miss_fresh[3]) for t in tr_tr]).astype(int)
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed).fit(X, y)
    probs = {}; inner = np.arange(len(tr_tr)) % 3
    for k in range(3):
        fit_idx = [i for i in range(len(tr_tr)) if inner[i] != k]
        Xi = np.concatenate([tr_tr[i].img_feats for i in fit_idx])
        yi = np.concatenate([(tr_tr[i].miss_fresh[0] > tr_tr[i].miss_fresh[3]) for i in fit_idx]).astype(int)
        ci = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed).fit(Xi, yi)
        for i in range(len(tr_tr)):
            if inner[i] == k:
                probs[tr_tr[i].seq_id] = ci.predict_proba(tr_tr[i].img_feats)[:, 1]
    ptr = np.concatenate([probs[t.seq_id] for t in tr_tr])
    qs = np.quantile(ptr, [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
    cands = [("per-frame", dict(th=[float(a), float(b), float(c)]), sch.PerFrameAdaptive(clf, (a, b, c), prob_cache=probs))
             for a, b, c in itertools.combinations(sorted(set(np.round(qs, 6))), 3)]
    cands += [("per-frame", dict(th=[0.0, 0.0, 0.0]), sch.PerFrameAdaptive(clf, (0.0, 0.0, 0.0), prob_cache=probs))]
    best_pf, _ = select(cands, tr_tr, ref, costs, delta)
    th = tuple(json.loads(best_pf.params)["th"])
    best_h, _ = select([("temporal-heuristic", g, sch.TemporalHeuristic(**g)) for g in HEUR_GRID], tr_tr, ref, costs, delta)
    gh = json.loads(best_h.params)
    model = sch.estimate_mdp(tr_tr); mdp_c = []
    for g in MDP_GRID:
        pi, *_ = sch.solve_mdp(model, costs, g["w_energy"], g["w_switch"], safety_floor=g["safety_floor"])
        mdp_c.append(("mdp", g, sch.MDPPolicy(pi)))
    best_m, _ = select(mdp_c, tr_tr, ref, costs, delta); gm = json.loads(best_m.params)
    pi, *_ = sch.solve_mdp(model, costs, gm["w_energy"], gm["w_switch"], safety_floor=gm["safety_floor"])
    best_mf, _ = select([c for c in mdp_c if not c[1]["safety_floor"]], tr_tr, ref, costs, delta); gmf = json.loads(best_mf.params)
    pif, *_ = sch.solve_mdp(model, costs, gmf["w_energy"], gmf["w_switch"], safety_floor=False)
    pols = {f"fixed-{sch.ACTIONS[a]}": sch.FixedPolicy(a) for a in (sch.N, sch.S, sch.M, sch.L)}
    pols["per-frame adaptive"] = sch.PerFrameAdaptive(clf, th)      # fresh cache: test probabilities from clf fit on training
    pols["temporal heuristic"] = sch.TemporalHeuristic(**gh)
    pols["MDP (value iteration)"] = sch.MDPPolicy(pi); pols["MDP without safety floor"] = sch.MDPPolicy(pif)
    pols["oracle (non-deployable)"] = sch.OraclePolicy(costs)
    return TunedPolicies(pols, dict(ref_train_cr=ref, per_frame=dict(th=list(th)), heuristic=gh, mdp=gm, mdp_nofloor=gmf,
                                    mdp_pi=pi.tolist(), mdp_nofloor_pi=pif.tolist()), clf)


def policies_from_params(params, clf, costs) -> Dict[str, sch.Policy]:
    """Re-instantiate tuned policies (zero-shot transfer: parameters frozen, only the per-frame classifier's test probabilities
    are recomputed on the target data, from the frozen classifier)."""
    pols = {f"fixed-{sch.ACTIONS[a]}": sch.FixedPolicy(a) for a in (sch.N, sch.S, sch.M, sch.L)}
    pols["per-frame adaptive"] = sch.PerFrameAdaptive(clf, tuple(params["per_frame"]["th"]))
    pols["temporal heuristic"] = sch.TemporalHeuristic(**params["heuristic"])
    pols["MDP (value iteration)"] = sch.MDPPolicy(np.array(params["mdp_pi"]))
    pols["MDP without safety floor"] = sch.MDPPolicy(np.array(params["mdp_nofloor_pi"]))
    pols["oracle (non-deployable)"] = sch.OraclePolicy(costs)
    return pols


def suff_stats(results):
    """Per-sequence sufficient statistics: (energy, frames, critical GT, critical hits)."""
    return {r.seq_id: np.array([r.energy_j, len(r.actions), sum(int(m.gt_critical.sum()) for m in r.matches),
                                sum(int(((m.gt_best_conf >= 0.25) & m.gt_critical).sum()) for m in r.matches)], float) for r in results}


def cluster_bootstrap(by_policy: Dict[str, Dict[str, np.ndarray]], ref="fixed-l", B=2000, seed=0):
    rng = np.random.default_rng(seed); ids = sorted(next(iter(by_policy.values())))
    Wb = np.stack([np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)) for _ in range(B)]).astype(float)
    M = {p: np.stack([d[i] for i in ids]) for p, d in by_policy.items()}; L = M[ref]
    eL = Wb @ L[:, 0] / (Wb @ L[:, 1]); cL = Wb @ L[:, 3] / np.maximum(Wb @ L[:, 2], 1)
    rows = []
    for p, v in M.items():
        e = Wb @ v[:, 0] / (Wb @ v[:, 1]); c = Wb @ v[:, 3] / np.maximum(Wb @ v[:, 2], 1)
        s = v.sum(0); sl = L.sum(0)
        sav = 100 * (1 - e / eL); dcr = 100 * (c - cL)
        rows.append(dict(policy=p, n_seqs=len(ids), frames=int(s[1]), n_critical=int(s[2]), energy_j_per_frame=s[0] / s[1],
                         savings_pct=100 * (1 - (s[0] / s[1]) / (sl[0] / sl[1])), savings_lo=np.percentile(sav, 2.5),
                         savings_hi=np.percentile(sav, 97.5), critical_recall=s[3] / max(s[2], 1),
                         d_cr_pp=100 * (s[3] / max(s[2], 1) - sl[3] / max(sl[2], 1)), d_cr_lo=np.percentile(dcr, 2.5),
                         d_cr_hi=np.percentile(dcr, 97.5)))
    return pd.DataFrame(rows)
