"""V02: sensitivity of the E04 headline to analyst choices (read-only; no new inference).

(a) MDP grid sensitivity. The w_switch grid was widened from {0, 0.05} (run 1) to {0, 0.05, 0.2, 0.5} (run 2) AFTER run 1's
    held-out results had been seen. Using the stored per-fold TRAINING tables and the stored per-fold TEST
    sweeps of run 2, we re-apply the same selection rule restricted to sub-grids, so we can quantify how much of the reported
    MDP savings depends on that post-hoc grid change. No test data is used for selection.
(b) Fold-assignment sensitivity: summarises E08 re-runs of E04 with other fold seeds and leave-one-sequence-out, if present.
Usage: .venv/bin/python scripts/v02_selection_sensitivity.py --out results/V02_sensitivity
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; R = ROOT / "results"
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--e04", default="results/E04_v11_fp16")
args = ap.parse_args(); OUT = ROOT / args.out; OUT.mkdir(parents=True, exist_ok=False)
E04 = ROOT / args.e04
tr = pd.read_csv(E04 / "train_selection_tables.csv"); te = pd.read_csv(E04 / "test_sweeps.csv")
sel = json.loads((E04 / "selected_params.json").read_text()); meta = json.loads((E04 / "meta.json").read_text())
summ = pd.read_csv(E04 / "summary.csv", index_col=0)
E_l = summ.loc["fixed-l", "energy_j_per_frame"]; CR_l = summ.loc["fixed-l", "critical_recall"]
delta = meta["delta"]


def select(df, ref):
    ok = df[df.critical_recall >= ref - delta]
    pick = ok if len(ok) else df.sort_values("critical_recall", ascending=False).head(1)
    return pick.sort_values(["energy_j_per_frame", "critical_recall"], ascending=[True, False]).iloc[0]


def evaluate(filter_fn, policy="mdp"):
    E = 0.0; F = 0; H = 0; N = 0; chosen = []
    for s in sel:
        f = s["fold"]; d = tr[(tr.fold == f) & (tr.policy == policy)]
        d = d[[filter_fn(json.loads(p)) for p in d.params]]
        b = select(d, s["ref_train_cr"]); chosen.append(json.loads(b.params))
        t = te[(te.fold == f) & (te.policy == policy) & (te.params == b.params)]
        assert len(t) == 1, (f, b.params, len(t))
        t = t.iloc[0]; E += t.energy_j; F += t.frames; H += t.crit_hit; N += t.crit_tot
    return dict(savings_pct=100 * (1 - E / F / E_l), d_crit_pp=100 * (H / N - CR_l), chosen=chosen)


rows = []
grids = {"run-2 grid (reported): w_sw in {0,.05,.2,.5}, floor on/off": lambda p: True,
         "run-1 grid: w_sw in {0,.05}, floor on/off": lambda p: p["w_switch"] in (0.0, 0.05),
         "w_sw = 0 only": lambda p: p["w_switch"] == 0.0, "w_sw = 0.05 only": lambda p: p["w_switch"] == 0.05,
         "w_sw = 0.2 only": lambda p: p["w_switch"] == 0.2, "w_sw = 0.5 only": lambda p: p["w_switch"] == 0.5,
         "floor on only (all w_sw)": lambda p: p["safety_floor"], "floor off only (all w_sw)": lambda p: not p["safety_floor"]}
for name, fn in grids.items():
    r = evaluate(fn); rows.append(dict(grid=name, **r))
# consistency: the reported MDP row must be reproduced exactly by the full grid
rep = rows[0]
check = dict(reproduced_savings=rep["savings_pct"], reported_savings=float(summ.loc["MDP (value iteration)", "energy_savings_vs_l_pct"]),
             reproduced_dcr=rep["d_crit_pp"], reported_dcr=100 * float(summ.loc["MDP (value iteration)", "critical_recall"] - CR_l))
df = pd.DataFrame(rows); df.to_csv(OUT / "mdp_grid_sensitivity.csv", index=False)
print(df[["grid", "savings_pct", "d_crit_pp"]].round(2).to_string()); print(check)
# per-frame/heuristic re-selection reproduces too (sanity)
for pol, key in [("temporal-heuristic", "temporal heuristic"), ("per-frame", "per-frame adaptive")]:
    try:
        r = evaluate(lambda p: True, policy=pol); check[f"{key}_reproduced"] = r["savings_pct"]
        check[f"{key}_reported"] = float(summ.loc[key, "energy_savings_vs_l_pct"])
    except AssertionError as e:  # per-frame test sweeps contain only every 7th candidate
        check[f"{key}_reproduced"] = f"not in test sweep ({e})"

# (b) E08 fold sensitivity
e08 = []
for d in sorted((R).glob("E08*")):
    if not (d / "bootstrap_vs_fixed_l.csv").exists():
        continue
    b = pd.read_csv(d / "bootstrap_vs_fixed_l.csv", index_col=0); m = json.loads((d / "meta.json").read_text())
    for p in ["fixed-m", "per-frame adaptive", "temporal heuristic", "MDP (value iteration)", "MDP without safety floor", "MDP without switch penalty"]:
        e08.append(dict(run=d.name, folds=m["folds"], seed=m["seed"], policy=p, savings=b.loc[p, "savings_pct"], lo=b.loc[p, "savings_ci_lo"],
                        hi=b.loc[p, "savings_ci_hi"], dcr=b.loc[p, "d_crit_recall_pp"], dcr_lo=b.loc[p, "d_crit_ci_lo"], dcr_hi=b.loc[p, "d_crit_ci_hi"]))
if e08:
    e = pd.DataFrame(e08); e.to_csv(OUT / "fold_sensitivity.csv", index=False)
    print(e.round(2).to_string())
    check["fold_sensitivity_range"] = {p: [float(g.savings.min()), float(g.savings.max()), float(g.dcr.min()), float(g.dcr.max())]
                                       for p, g in e.groupby("policy")}
(OUT / "summary.json").write_text(json.dumps(dict(check=check, grids=rows), indent=1, default=float))
print(json.dumps(check, indent=1, default=float))
