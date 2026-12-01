"""E11: cross-domain transfer of scheduling policies (trace-driven, measured per-model costs).

Modes (reported SEPARATELY, never pooled):
  zero-shot  (A+B+D+E): every tunable policy (per-frame classifier + thresholds, heuristic, MDP) is tuned on ALL source
             sequences with the source costs, then frozen and run on EVERY target sequence. No target labels are used for
             anything except scoring.
  adapted    (C+D+E): policies are re-tuned on target TRAINING sequences only (sequence-grouped k-fold CV within the target),
             scored on the held-out target sequences. Source data are not used.
Fixed-model baselines are reported in both modes (they need no tuning).
Energy: the target costs (--target-profile, E12 profile on target-domain frames) are used to score both modes; tuning uses
the costs of the domain it trains on. If no target profile exists the script refuses unless --allow-source-costs is given,
in which case every output is labelled "SOURCE COSTS (domain shift in energy not modelled)".

--reproduce-e04: runs the 'adapted' mode on KITTI with E04's own fold assignment and checks equality with E04 (pipeline test).
Usage examples:
  .venv/bin/python scripts/e11_transfer.py --reproduce-e04 --out results/E11_reproduce_e04
  .venv/bin/python scripts/e11_transfer.py --source kitti --target results/E10_bdd100k_val --target-profile results/E12_profile_bdd100k/runs.jsonl \
      --critical size-proxy --out results/E11_kitti_to_bdd100k
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ea710 import datasets as D, policy_eval as PE, scheduling as sch  # noqa: E402
from ea710.detectors import FAMILIES  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--reproduce-e04", action="store_true")
ap.add_argument("--source", default="kitti"); ap.add_argument("--source-seqs", default="", help="comma list (default: all)")
ap.add_argument("--target", default="", help="E10 directory with manifest.json and cache/, or 'kitti'")
ap.add_argument("--target-seqs", default="", help="for target=kitti: comma list of sequences")
ap.add_argument("--target-profile", default=""); ap.add_argument("--allow-source-costs", action="store_true")
ap.add_argument("--critical", default="depth20"); ap.add_argument("--family", default="v11"); ap.add_argument("--precision", default="fp16")
ap.add_argument("--folds", type=int, default=3); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--boot", type=int, default=2000)
args = ap.parse_args(); out = ROOT / args.out; out.mkdir(parents=True, exist_ok=False)
models = FAMILIES[args.family]
K_COSTS = PE.costs_from_profile(ROOT / "results/E01_profile/runs.jsonl", models, args.precision)
K_CACHE = ROOT / "results/E02_cache"


def kitti_traces(ids=None, critical="depth20"):
    seqs = D.load_kitti(ROOT / "data/kitti_tracking", critical=critical)
    if ids:
        seqs = [s for s in seqs if s.seq_id in set(ids)]
    return PE.load_traces(seqs, K_CACHE, models, args.precision)


def evaluate(pols, trs, costs):
    res = {name: PE.run(p, trs, costs) for name, p in pols.items()}
    by = {name: PE.suff_stats(rs) for name, rs in res.items()}
    bs = PE.cluster_bootstrap(by, B=args.boot, seed=args.seed)
    extra = {name: PE.agg(rs, costs) for name, rs in res.items()}
    for c in ["mAP50", "recall_vehicle", "recall_person", "switches_per_100f", "lat_mean_ms", "share_skip", "share_n", "share_s", "share_m", "share_l"]:
        bs[c] = bs.policy.map(lambda p: extra[p][c])
    per_seq = pd.DataFrame([dict(policy=n, seq=s, energy=v[0], frames=v[1], n_crit=v[2], hit=v[3]) for n, d in by.items() for s, v in d.items()])
    return bs, per_seq, res


def grouped_folds(trs, k):
    order = sorted(range(len(trs)), key=lambda i: -trs[i].T); load = np.zeros(k); fold = np.zeros(len(trs), int)
    for i in order:
        f = int(np.argmin(load)); fold[i] = f; load[f] += trs[i].T
    return fold


def adapted(trs, costs, fold=None):
    fold = grouped_folds(trs, args.folds) if fold is None else fold
    allres = {}; params = []
    for f in sorted(set(fold)):
        tr = [t for t, ff in zip(trs, fold) if ff != f]; te = [t for t, ff in zip(trs, fold) if ff == f]
        tp = PE.tune_on(tr, costs, seed=args.seed)
        params.append(dict(fold=int(f), test=[t.seq_id for t in te], **{k: v for k, v in tp.params.items() if not k.endswith("_pi")}))
        for name, p in tp.policies.items():
            allres.setdefault(name, []).extend(PE.run(p, te, costs))
        print(f"adapted fold {f} done", time.strftime("%H:%M:%S"), flush=True)
    by = {name: PE.suff_stats(rs) for name, rs in allres.items()}
    bs = PE.cluster_bootstrap(by, B=args.boot, seed=args.seed)
    extra = {name: PE.agg(rs, costs) for name, rs in allres.items()}
    for c in ["mAP50", "recall_vehicle", "recall_person", "switches_per_100f", "share_skip", "share_m", "share_l"]:
        bs[c] = bs.policy.map(lambda p: extra[p][c])
    return bs, params


meta = dict(args=vars(args), started=time.strftime("%Y-%m-%dT%H:%M:%S"))
if args.reproduce_e04:
    e04 = ROOT / "results/E04_v11_fp16"; fo = json.loads((e04 / "meta.json").read_text())["fold_of"]
    trs = kitti_traces()
    bs, params = adapted(trs, K_COSTS, fold=np.array([fo[t.seq_id] for t in trs]))
    ref = pd.read_csv(e04 / "bootstrap_vs_fixed_l.csv", index_col=0)
    bs = bs.set_index("policy"); cmp = pd.DataFrame(dict(savings_e11=bs.savings_pct, savings_e04=ref.savings_pct,
                                                         dcr_e11=bs.d_cr_pp, dcr_e04=ref.d_crit_recall_pp)).dropna()
    cmp.to_csv(out / "reproduction_check.csv"); bs.to_csv(out / "summary.csv")
    meta["max_abs_savings_diff"] = float((cmp.savings_e11 - cmp.savings_e04).abs().max())
    meta["max_abs_dcr_diff"] = float((cmp.dcr_e11 - cmp.dcr_e04).abs().max())
    print(cmp.round(4).to_string()); print(meta)
else:
    src_ids = args.source_seqs.split(",") if args.source_seqs else None
    if args.target == "kitti":
        tgt = kitti_traces(args.target_seqs.split(","), args.critical); tgt_name = "kitti"
        assert not (set(src_ids or []) & {t.seq_id for t in tgt}), "source and target sequences overlap"
        t_costs = K_COSTS; cost_label = "KITTI E01 costs (same domain)"
    else:
        tdir = ROOT / args.target; man = json.loads((tdir / "manifest.json").read_text()); tgt_name = man["dataset"]
        man["critical"] = args.critical
        loader_args = dict(kitti=lambda: D.load_kitti(man["root"], critical=args.critical),
                           bdd100k_mot=lambda: D.load_bdd100k_mot(man["root"], man["split"], man.get("attributes"), videos=man["seq_ids"], critical=args.critical),
                           nuscenes=lambda: D.load_nuscenes(man["root"], man["version"], scenes=man["seq_ids"], critical=args.critical),
                           waymo_v2=lambda: D.load_waymo_v2(man["root"], man["split"], critical=args.critical))
        seqs = [s for s in loader_args[man["dataset"]]() if s.seq_id in set(man["seq_ids"])]
        tgt = PE.load_traces(seqs, tdir / "cache", models, args.precision)
        if args.target_profile:
            t_costs = PE.costs_from_profile(ROOT / args.target_profile, models, args.precision); cost_label = f"target-domain profile {args.target_profile}"
        elif args.allow_source_costs:
            t_costs = K_COSTS; cost_label = "SOURCE COSTS (domain shift in energy not modelled)"
        else:
            raise SystemExit("no target-domain energy profile (E12); pass --target-profile or --allow-source-costs")
    meta.update(target=tgt_name, n_target_seqs=len(tgt), n_target_frames=sum(t.T for t in tgt), cost_label=cost_label,
                target_costs=t_costs.energy_j.tolist(), source_costs=K_COSTS.energy_j.tolist(), critical=args.critical)
    # ---- zero-shot: tune on all source sequences, freeze, run on every target sequence
    src = kitti_traces(src_ids, args.critical)
    tp = PE.tune_on(src, K_COSTS, seed=args.seed)
    (out / "zero_shot_params.json").write_text(json.dumps(tp.params, indent=1, default=float))
    zs, zs_seq, _ = evaluate(PE.policies_from_params(tp.params, tp.clf, t_costs), tgt, t_costs)
    zs.insert(0, "mode", "zero-shot (source-tuned, frozen)"); zs.to_csv(out / "zero_shot_summary.csv", index=False); zs_seq.to_csv(out / "zero_shot_per_seq.csv", index=False)
    print(zs[["policy", "savings_pct", "savings_lo", "savings_hi", "d_cr_pp", "d_cr_lo", "d_cr_hi", "switches_per_100f"]].round(2).to_string(), flush=True)
    # ---- adapted: grouped CV within the target
    if len(tgt) >= 2 * args.folds:
        ad, params = adapted(tgt, t_costs)
        ad.insert(0, "mode", f"adapted ({args.folds}-fold grouped CV within target)"); ad.to_csv(out / "adapted_summary.csv", index=False)
        (out / "adapted_params.json").write_text(json.dumps(params, indent=1, default=float))
        print(ad[["policy", "savings_pct", "savings_lo", "savings_hi", "d_cr_pp", "d_cr_lo", "d_cr_hi", "switches_per_100f"]].round(2).to_string())
    else:
        meta["adapted"] = f"skipped: only {len(tgt)} target sequences"
    # ---- per-frame classifier transfer (A): AUC on the target of the frozen source classifier vs target base rate
    from sklearn.metrics import roc_auc_score
    y = np.concatenate([(t.miss_fresh[0] > t.miss_fresh[3]) for t in tgt]).astype(int); X = np.concatenate([t.img_feats for t in tgt])
    meta["clf_target_pos_rate"] = float(y.mean())
    meta["clf_zero_shot_auc"] = float(roc_auc_score(y, tp.clf.predict_proba(X)[:, 1])) if 0 < y.mean() < 1 else None
meta["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
(out / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
