"""V01: independent validation of the CSCI 710 results (read-only with respect to all earlier results).

Re-derives the principal numbers through code paths that do NOT go through scheduling.simulate,
the original bootstrap, or (where stated) metrics.match_frame:
  A. energy: E01 J/frame recomputed from the raw counter values; E04 cost vectors; counter vs integration
  B. independent KITTI label parser (keeps the KITTI type), cross-checked against ea710.kitti_tracking
  C. E04 policies re-scored from the stored action sequences only (energy from E01 medians; critical recall with an
     independent Hungarian matcher), compared with per_sequence.csv / summary.csv
  D. statistics: fresh cluster bootstrap (B=10000, new seed), paired policy-difference CIs, Wilcoxon,
     rank-biserial effect sizes, Hodges-Lehmann shifts, Holm adjustment over a declared family
  E. disaggregated accuracy by KITTI type (Car/Van/Truck/Tram/Pedestrian/Person_sitting/Cyclist), cyclist IoU analysis,
     person-class AP with cyclists ignored; disaggregated critical recall per scheduling policy
  F. reference AP: pycocotools (COCOeval, IoU 0.5, crowd = ignore regions) vs the custom AP
  G. quantisation / backend decomposition (E01 + E03 + E04 cross configs)
  H. E05 checks: window lengths, action agreement, representativeness of the online subset; E05b summary if present
  I. MDP training-count leakage check (counts must equal 36 * sum over TRAINING sequences of (T-2))
Output: results/V01_validation/ (new directory; refuses to overwrite).
Usage: .venv/bin/python scripts/v01_independent_validation.py --out results/V01_validation
"""
import argparse, contextlib, io, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ea710.kitti_tracking import load_sequences, FrameGT  # noqa: E402  (only for cross-checks)
from ea710.metrics import match_frame, summarize, average_precision  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--boot", type=int, default=10000)
ap.add_argument("--seed", type=int, default=12345)
ap.add_argument("--resume", action="store_true", help="re-use an existing output dir and its E_detector_disaggregated.csv")
args = ap.parse_args()
OUT = ROOT / args.out; OUT.mkdir(parents=True, exist_ok=args.resume)
R = ROOT / "results"; KIT = ROOT / "data/kitti_tracking/training"
REPORT = {}
FAM = {"v11": ["yolo11n", "yolo11s", "yolo11m", "yolo11l"], "v8": ["yolov8n", "yolov8s", "yolov8m", "yolov8l"],
       "v5u": ["yolov5nu", "yolov5su", "yolov5mu", "yolov5lu"]}
OPC = 0.25


def log(k, v):
    REPORT[k] = v; print(k, "=", v if not isinstance(v, (dict, list)) else json.dumps(v, default=float)[:400], flush=True)


# =============================================================== A. energy
prof = pd.read_json(R / "E01_profile/runs.jsonl", lines=True)
prof["jpf_re"] = prof.energy_counter_j / prof.frames
log("A_max_abs_diff_jpf_recomputed", float((prof.jpf_re - prof.j_per_frame).abs().max()))
prof["integ_rel"] = (prof.energy_integrated_j - prof.energy_counter_j) / prof.energy_counter_j
log("A_integ_vs_counter_rel_median_pct", float(100 * prof.integ_rel.median()))
log("A_integ_vs_counter_absrel_median_pct", float(100 * prof.integ_rel.abs().median()))
log("A_integ_vs_counter_absrel_max_pct", float(100 * prof.integ_rel.abs().max()))
log("A_min_window_s", float(prof.wall_s.min())); log("A_rejected_samples_total", int(prof.n_rejected.sum()))
log("A_runs", int(len(prof)))
med = prof.groupby(["model", "precision"]).agg(j=("jpf_re", "median"), jmin=("jpf_re", "min"), jmax=("jpf_re", "max"),
                                                lat=("lat_mean_ms", "median"), util=("util", "median"),
                                                clk=("sm_clock_mhz", "median"), w=("mean_w", "median")).reset_index()
med["spread_pct"] = 100 * (med.jmax - med.jmin) / med.j
med.to_csv(OUT / "A_e01_recomputed.csv", index=False)
log("A_rep_spread_median_pct", float(med.spread_pct.median())); log("A_rep_spread_max_pct", float(med.spread_pct.max()))
# latency arrays vs logged means
lat_err = []
for _, r in prof.iterrows():
    a = np.load(R / "E01_profile" / f"lat_{r.model}_{r.precision}_rep{r.rep}.npy")
    lat_err.append(abs(a.mean() - r.lat_mean_ms)); assert len(a) == r.frames
log("A_lat_array_vs_logged_max_abs_ms", float(max(lat_err)))
# E04 cost vectors must equal E01 medians
e04_dirs = {"v11_fp16": ("v11", "fp16"), "v8_fp16": ("v8", "fp16"), "v5u_fp16": ("v5u", "fp16"), "v11_fp32": ("v11", "fp32"),
            "v11_trtfp16": ("v11", "trtfp16"), "v11_trtint8": ("v11", "trtint8")}
cost_err = {}
for k, (f, p) in e04_dirs.items():
    meta = json.loads((R / f"E04_{k}/meta.json").read_text())
    mine = [float(med[(med.model == m) & (med.precision == p)].j.iloc[0]) for m in FAM[f]]
    cost_err[k] = float(np.max(np.abs(np.array(meta["energy_j"][1:]) - mine)))
log("A_e04_cost_vs_e01_median_maxabs", cost_err)
COST = {k: np.array(json.loads((R / f"E04_{k}/meta.json").read_text())["energy_j"]) for k in e04_dirs}
for m in ["yolo11n", "yolo11l"]:
    r = med[(med.model == m) & (med.precision == "fp16")].iloc[0]
    log(f"A_{m}_fp16_util_clock_W", dict(util=float(r.util), clk=float(r.clk), w=float(r.w), lat=float(r.lat)))
meta01 = json.loads((R / "E01_profile/meta.json").read_text())
log("A_idle_w_before_after", [meta01["idle_w_before"], meta01["idle_w_after"]])


# =============================================================== B. independent label parser
IGN = {"DontCare", "Misc"}; ONT = {"Car": 0, "Van": 0, "Truck": 0, "Tram": 0, "Pedestrian": 1, "Person_sitting": 1, "Cyclist": 1}


def parse_independent(path):
    """Returns {frame: dict(boxes, cls, type, crit, ign_boxes, ign_cls)} using pandas, not ea710 code."""
    cols = ["frame", "tid", "type", "trunc", "occ", "alpha", "x1", "y1", "x2", "y2", "h", "w", "l", "X", "Y", "Z", "ry"]
    df = pd.read_csv(path, sep=" ", header=None, names=cols, usecols=range(17))
    out = {}
    for fr, g in df.groupby("frame"):
        ev = g[g.type.isin(ONT) & ((g.y2 - g.y1) >= 25) & (g.occ <= 2)]
        ig_c = g[g.type.isin(ONT) & ~(((g.y2 - g.y1) >= 25) & (g.occ <= 2))]
        ig_a = g[g.type.isin(IGN)]
        cls = ev.type.map(ONT).to_numpy()
        out[int(fr)] = dict(boxes=ev[["x1", "y1", "x2", "y2"]].to_numpy(np.float32), cls=cls, type=ev.type.to_numpy(),
                            crit=(cls == 1) | (ev.Z.to_numpy() < 20.0),
                            ign_boxes=np.concatenate([ig_c[["x1", "y1", "x2", "y2"]].to_numpy(np.float32),
                                                      ig_a[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)]).reshape(-1, 4),
                            ign_cls=np.concatenate([ig_c.type.map(ONT).to_numpy(), -np.ones(len(ig_a), int)]).astype(int))
    return out


seqs = load_sequences(ROOT / "data/kitti_tracking")
IND = {}; mism = 0; ntot = defaultdict(int)
for s in seqs:
    d = parse_independent(KIT / "label_02" / f"{s.seq_id}.txt"); IND[s.seq_id] = d
    for t in range(s.n_frames):
        g = s.gt[t]; q = d.get(t)
        qb = q["boxes"] if q else np.zeros((0, 4)); qc = q["crit"] if q else np.zeros(0, bool)
        if len(qb) != len(g.boxes) or not np.allclose(qb, g.boxes) or not (qc == g.critical).all():
            mism += 1
        if q:
            for ty in q["type"]:
                ntot[ty] += 1
log("B_frames_with_parser_mismatch", mism)
log("B_evaluable_gt_by_type", dict(ntot))
crit_by_type = defaultdict(int)
for sid, d in IND.items():
    for q in d.values():
        for ty, c in zip(q["type"], q["crit"]):
            crit_by_type[ty] += int(c)
log("B_critical_gt_by_type", dict(crit_by_type))
seq_T = {s.seq_id: s.n_frames for s in seqs}


def gt_of(sid, t):
    q = IND[sid].get(t)
    if q is None:
        return dict(boxes=np.zeros((0, 4), np.float32), cls=np.zeros(0, int), type=np.zeros(0, object), crit=np.zeros(0, bool),
                    ign_boxes=np.zeros((0, 4), np.float32), ign_cls=np.zeros(0, int))
    return q


# =============================================================== independent matcher (recall at OPC)
def iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    ua = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None] + ((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))[None] - inter
    return inter / np.maximum(ua, 1e-9)


def hungarian_hits(boxes, conf, cls, q):
    """Boolean per GT: matched (IoU>=0.5, same class) to a detection with conf>=OPC under maximum-cardinality assignment."""
    hit = np.zeros(len(q["boxes"]), bool)
    keep = conf >= OPC
    for c in (0, 1):
        di = np.flatnonzero(keep & (cls == c)); gi = np.flatnonzero(q["cls"] == c)
        if len(di) == 0 or len(gi) == 0:
            continue
        M = iou(q["boxes"][gi], boxes[di]); ok = M >= 0.5
        if not ok.any():
            continue
        r, k = linear_sum_assignment(-(ok.astype(float) * 1000 + M))
        good = ok[r, k]; hit[gi[r[good]]] = True
    return hit


def load_cache(name):
    out = {}
    for s in seqs:
        z = np.load(R / "E02_cache" / name / f"{s.seq_id}.npz"); idx = np.concatenate([[0], np.cumsum(z["n"])])
        out[s.seq_id] = [(z["boxes"][idx[t]:idx[t + 1]], z["conf"][idx[t]:idx[t + 1]], z["cls"][idx[t]:idx[t + 1]])
                         for t in range(s.n_frames)]
    return out


# =============================================================== C. re-score E04 main from actions only
CACHE = {}
def cache(name):
    if name not in CACHE:
        CACHE[name] = load_cache(name)
    return CACHE[name]

TYPES = ["Car", "Van", "Truck", "Tram", "Pedestrian", "Person_sitting", "Cyclist"]


def rescore_e04(key):
    fam, prec = e04_dirs[key]
    dets = [cache(f"{m}_{prec}") for m in FAM[fam]]
    acts = np.load(R / f"E04_{key}/traces_actions.npz")
    rows = []
    for k in acts.files:
        pol, sid = k.split("|"); a = acts[k]; T = len(a)
        assert T == seq_T[sid]
        last = None; hits = 0; ncrit = 0; per_type = defaultdict(lambda: [0, 0])
        for t in range(T):
            if a[t] == 0:
                assert last is not None and t > 0 and a[t - 1] != 0, "skip constraint violated"
                b, c, l = dets[last][sid][t - 1]
            else:
                last = a[t] - 1; b, c, l = dets[last][sid][t]
            q = gt_of(sid, t); h = hungarian_hits(b, c, l, q)
            hits += int((h & q["crit"]).sum()); ncrit += int(q["crit"].sum())
            for ty, hh, cc in zip(q["type"], h, q["crit"]):
                if cc:
                    per_type[ty][0] += int(hh); per_type[ty][1] += 1
        rows.append(dict(policy=pol, seq=sid, frames=T, energy=float(COST[key][a].sum()), crit_hit=hits, crit_n=ncrit,
                         **{f"hit_{ty}": per_type[ty][0] for ty in TYPES}, **{f"n_{ty}": per_type[ty][1] for ty in TYPES}))
    return pd.DataFrame(rows)


main = rescore_e04("v11_fp16"); main.to_csv(OUT / "C_e04_v11_fp16_rescored_per_seq.csv", index=False)
orig_ps = pd.read_csv(R / "E04_v11_fp16/per_sequence.csv", dtype={"seq": str}); orig_ps["seq"] = orig_ps.seq.str.zfill(4)
mm = main.merge(orig_ps[["policy", "seq", "energy_j_per_frame", "critical_recall", "n_critical"]], on=["policy", "seq"])
mm["e_diff"] = mm.energy / mm.frames - mm.energy_j_per_frame
mm["cr_diff_pp"] = 100 * (mm.crit_hit / mm.crit_n.replace(0, np.nan) - mm.critical_recall)
log("C_rows_compared", int(len(mm)))
log("C_energy_per_frame_maxabs_diff", float(mm.e_diff.abs().max()))
log("C_crit_n_mismatch_rows", int((mm.crit_n != mm.n_critical).sum()))
log("C_crit_recall_per_seq_maxabs_diff_pp", float(mm.cr_diff_pp.abs().max()))
summ = pd.read_csv(R / "E04_v11_fp16/summary.csv", index_col=0)
pooled = main.groupby("policy")[["energy", "frames", "crit_hit", "crit_n"]].sum()
pooled["e"] = pooled.energy / pooled.frames; pooled["cr"] = pooled.crit_hit / pooled.crit_n
El = pooled.loc["fixed-l", "e"]
pooled["sav"] = 100 * (1 - pooled.e / El); pooled["dcr"] = 100 * (pooled.cr - pooled.loc["fixed-l", "cr"])
pooled["orig_sav"] = summ.energy_savings_vs_l_pct; pooled["orig_cr"] = summ.critical_recall
pooled["orig_dcr"] = 100 * (summ.critical_recall - summ.loc["fixed-l", "critical_recall"])
pooled.to_csv(OUT / "C_e04_v11_fp16_pooled_independent.csv")
log("C_pooled_independent", pooled[["sav", "orig_sav", "dcr", "orig_dcr"]].round(3).to_dict("index"))


# =============================================================== D. statistics
rng = np.random.default_rng(args.seed)
SEQ = sorted(main.seq.unique()); nS = len(SEQ)
suff = {p: g.set_index("seq").loc[SEQ, ["energy", "frames", "crit_hit", "crit_n"]].to_numpy(float) for p, g in main.groupby("policy")}
draws = rng.integers(0, nS, size=(args.boot, nS))
W = np.stack([np.bincount(d, minlength=nS) for d in draws]).astype(float)  # (B, nS) multiplicities


def pooled_bs(p):
    v = suff[p]; e = W @ v[:, 0] / (W @ v[:, 1]); c = W @ v[:, 2] / (W @ v[:, 3]); return e, c


def point(p):
    v = suff[p].sum(0); return v[0] / v[1], v[2] / v[3]


eL, cL = pooled_bs("fixed-l"); e0L, c0L = point("fixed-l")
rows = []
for p in suff:
    e, c = pooled_bs(p); pe, pc = point(p)
    sav = 100 * (1 - e / eL); dcr = 100 * (c - cL)
    rows.append(dict(policy=p, savings=100 * (1 - pe / e0L), sav_lo=np.percentile(sav, 2.5), sav_hi=np.percentile(sav, 97.5),
                     dcr=100 * (pc - c0L), dcr_lo=np.percentile(dcr, 2.5), dcr_hi=np.percentile(dcr, 97.5),
                     p_dcr_ge0=float((dcr >= 0).mean()), p_dcr_ge_minus05=float((dcr >= -0.5).mean())))
bs = pd.DataFrame(rows).set_index("policy"); bs.to_csv(OUT / "D_bootstrap_vs_fixed_l_B10000.csv")
orig_bs = pd.read_csv(R / "E04_v11_fp16/bootstrap_vs_fixed_l.csv", index_col=0)
bs_cmp = bs.join(orig_bs.add_suffix("_orig").rename(columns=lambda c: c[:-5] if c[:-5] in ("savings_ci_lo","savings_ci_hi","d_crit_ci_lo","d_crit_ci_hi") else c))
log("D_bootstrap_compare", bs_cmp[["savings", "sav_lo", "savings_ci_lo", "sav_hi", "savings_ci_hi", "dcr", "dcr_lo", "d_crit_ci_lo",
                                   "dcr_hi", "d_crit_ci_hi"]].round(2).to_dict("index"))

PAIRS = [("MDP (value iteration)", "per-frame adaptive"), ("temporal heuristic", "per-frame adaptive"),
         ("MDP (value iteration)", "temporal heuristic"), ("MDP (value iteration)", "fixed-l"),
         ("temporal heuristic", "fixed-l"), ("per-frame adaptive", "fixed-l"), ("MDP (value iteration)", "fixed-m"),
         ("temporal heuristic", "fixed-m"), ("MDP without safety floor", "MDP (value iteration)"),
         ("MDP without switch penalty", "MDP (value iteration)")]


def hodges_lehmann(x):
    x = np.asarray(x); w = (x[:, None] + x[None, :]) / 2; return float(np.median(w[np.triu_indices(len(x))]))


def rank_biserial(x):
    x = np.asarray(x); x = x[x != 0]
    if len(x) == 0:
        return 0.0
    r = pd.Series(np.abs(x)).rank().to_numpy(); return float((r[x > 0].sum() - r[x < 0].sum()) / r.sum())


prow = []
for a, b in PAIRS:
    ea, ca = pooled_bs(a); eb, cb = pooled_bs(b); pea, pca = point(a); peb, pcb = point(b)
    d_sav = 100 * (eb - ea) / eL; d_cr = 100 * (ca - cb)  # positive d_sav = a saves more (pp of fixed-l energy)
    va, vb = suff[a], suff[b]
    x_e = 100 * (vb[:, 0] / vb[:, 1] - va[:, 0] / va[:, 1]) / (e0L)  # per-seq savings difference, pp of pooled fixed-l J/frame
    ok = (va[:, 3] > 0)
    x_c = 100 * (va[ok, 2] / va[ok, 3] - vb[ok, 2] / vb[ok, 3])
    for metric, x, pt, dist in [("energy_savings_pp", x_e, 100 * (peb - pea) / e0L, d_sav), ("critical_recall_pp", x_c, 100 * (pca - pcb), d_cr)]:
        try:
            pw = wilcoxon(x).pvalue if (x != 0).any() else 1.0
        except ValueError:
            pw = np.nan
        prow.append(dict(a=a, b=b, metric=metric, pooled_diff=pt, boot_lo=np.percentile(dist, 2.5), boot_hi=np.percentile(dist, 97.5),
                         per_seq_median=float(np.median(x)), hodges_lehmann=hodges_lehmann(x), rank_biserial=rank_biserial(x),
                         n=int(len(x)), n_nonzero=int((x != 0).sum()), p_wilcoxon=float(pw)))
pt = pd.DataFrame(prow)
# Holm over the declared family: all 10 pairs x {energy, critical recall} = 20 two-sided tests
pv = pt.p_wilcoxon.to_numpy(); order = np.argsort(pv); m = len(pv); adj = np.empty(m); run = 0.0
for i, j in enumerate(order):
    run = max(run, min(1.0, (m - i) * pv[j])); adj[j] = run
pt["p_holm_family20"] = adj
pt["sig_raw_05"] = pt.p_wilcoxon < 0.05; pt["sig_holm_05"] = pt.p_holm_family20 < 0.05
pt.to_csv(OUT / "D_paired_comparisons_effects_holm.csv", index=False)
log("D_paired", pt[["a", "b", "metric", "pooled_diff", "boot_lo", "boot_hi", "rank_biserial", "p_wilcoxon", "p_holm_family20"]].round(4).to_dict("records"))
log("D_seqs_without_critical", [s for s, v in zip(SEQ, suff["fixed-l"]) if v[3] == 0])
# check original paired tests: identical p-values recomputed from per_sequence.csv
ot = pd.read_csv(R / "E04_v11_fp16/paired_tests.csv")
ps = orig_ps; chk = []
for _, r in ot.iterrows():
    if r.metric not in ("energy_j_per_frame", "critical_recall"):
        continue
    A = ps[ps.policy == r.a].set_index("seq")[r.metric]; B = ps[ps.policy == r.b].set_index("seq")[r.metric]
    x = (A - B).dropna(); p = wilcoxon(x).pvalue if (x != 0).any() else 1.0
    chk.append(abs(p - r.p_wilcoxon))
log("D_orig_wilcoxon_recompute_maxabs", float(max(chk)))


# =============================================================== E. disaggregated accuracy
def detector_disagg(name):
    dc = load_cache(name) if name not in CACHE else CACHE[name]; res = defaultdict(lambda: [0, 0]); ious_cyc = []
    ms_all, ms_nocyc, ms_ped_only = [], [], []
    for s in seqs:
        for t in range(s.n_frames):
            b, c, l = dc[s.seq_id][t]; q = gt_of(s.seq_id, t); g = s.gt[t]
            fm = match_frame(b, c, l, g); hit = fm.gt_best_conf >= OPC
            for ty, hh, cc in zip(q["type"], hit, q["crit"]):
                res[ty][0] += int(hh); res[ty][1] += 1
                if cc:
                    res["crit_" + ty][0] += int(hh); res["crit_" + ty][1] += 1
            # cyclists: best IoU with any confident person detection
            cyc = np.flatnonzero(q["type"] == "Cyclist")
            if len(cyc):
                pdets = b[(c >= OPC) & (l == 1)]
                M = iou(q["boxes"][cyc], pdets)
                ious_cyc += list(M.max(1) if M.shape[1] else np.zeros(len(cyc)))
            ms_all.append(fm)
            # variant: cyclists -> same-class ignore regions (neither TP nor FN; matched person dets are ignored)
            isc = q["type"] == "Cyclist"
            if isc.any():
                g2 = FrameGT(g.boxes[~isc], g.classes[~isc], g.critical[~isc], g.track_ids[~isc], g.depth[~isc],
                             np.concatenate([g.ignore_boxes, g.boxes[isc]]).reshape(-1, 4),
                             np.concatenate([g.ignore_classes, g.classes[isc]]))
            else:
                g2 = g
            ms_nocyc.append(match_frame(b, c, l, g2))
    sa = summarize(ms_all); sn = summarize(ms_nocyc)
    row = dict(config=name, AP50_vehicle=sa["AP50_vehicle"], AP50_person=sa["AP50_person"], AP50_person_cyclists_ignored=sn["AP50_person"],
               critical_recall=sa["critical_recall"], critical_recall_cyclists_ignored=sn["critical_recall"])
    for ty in TYPES:
        row[f"recall_{ty}"] = res[ty][0] / max(res[ty][1], 1); row[f"n_{ty}"] = res[ty][1]
        row[f"crit_recall_{ty}"] = res["crit_" + ty][0] / res["crit_" + ty][1] if res["crit_" + ty][1] else np.nan
    ic = np.array(ious_cyc)
    row.update(cyc_n=len(ic), cyc_iou_ge05=float((ic >= 0.5).mean()), cyc_iou_03_05=float(((ic >= 0.3) & (ic < 0.5)).mean()),
               cyc_iou_lt03=float((ic < 0.3).mean()), cyc_iou_median=float(np.median(ic)))
    return row


if args.resume and (OUT / "E_detector_disaggregated.csv").exists():
    dis = pd.read_csv(OUT / "E_detector_disaggregated.csv")
else:
    dis = pd.DataFrame([detector_disagg(f"{m}_{p}") for m, p in
                        [(m, "fp16") for f in FAM for m in FAM[f]] + [(m, p) for m in FAM["v11"] for p in ("fp32", "trtfp16", "trtint8")]])
    dis.to_csv(OUT / "E_detector_disaggregated.csv", index=False)
log("E_yolo11l_fp16_disagg", dis[dis.config == "yolo11l_fp16"].iloc[0].drop("config").astype(float).round(4).to_dict())
log("E_yolo11n_fp16_disagg", dis[dis.config == "yolo11n_fp16"].iloc[0].drop("config").astype(float).round(4).to_dict())
# policy-level critical recall by type (E04 main), with cluster-bootstrap CI for the change vs fixed-l
prow = []
for pol, g in main.groupby("policy"):
    g = g.set_index("seq").loc[SEQ]; gl = main[main.policy == "fixed-l"].set_index("seq").loc[SEQ]
    for grp, tys in [("vehicle(<20m)", ["Car", "Van", "Truck", "Tram"]), ("pedestrian", ["Pedestrian", "Person_sitting"]), ("cyclist", ["Cyclist"])]:
        h = g[[f"hit_{t}" for t in tys]].sum(1).to_numpy(float); n = g[[f"n_{t}" for t in tys]].sum(1).to_numpy(float)
        hl = gl[[f"hit_{t}" for t in tys]].sum(1).to_numpy(float)
        d = 100 * (W @ h - W @ hl) / np.maximum(W @ n, 1)
        prow.append(dict(policy=pol, group=grp, n_critical=int(n.sum()), crit_recall=100 * h.sum() / n.sum(),
                         d_vs_fixed_l_pp=100 * (h.sum() - hl.sum()) / n.sum(), ci_lo=np.percentile(d, 2.5), ci_hi=np.percentile(d, 97.5)))
pdis = pd.DataFrame(prow); pdis.to_csv(OUT / "E_policy_critical_recall_by_type.csv", index=False)
log("E_policy_by_type", pdis[pdis.policy.isin(["fixed-l", "fixed-m", "MDP (value iteration)", "temporal heuristic", "per-frame adaptive",
                                              "MDP without safety floor"])].round(2).to_dict("records"))


# =============================================================== F. pycocotools reference
from pycocotools.coco import COCO  # noqa: E402
from pycocotools.cocoeval import COCOeval  # noqa: E402


def ap101(confs, tps, n_gt):
    o = np.argsort(-confs, kind="stable"); tp = tps[o].astype(float); ctp = np.cumsum(tp); cfp = np.cumsum(1 - tp)
    rec = ctp / n_gt; prec = ctp / np.maximum(ctp + cfp, 1e-12)
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    rs = np.linspace(0, 1, 101); idx = np.searchsorted(rec, rs, side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0.0 for i in idx]))


def coco_check(name):
    dc = load_cache(name) if name not in CACHE else CACHE[name]; images, anns, dts = [], [], []; aid = 1; iid = 0; ms = []
    for s in seqs:
        for t in range(s.n_frames):
            iid += 1; images.append(dict(id=iid, width=1242, height=375)); g = s.gt[t]
            for bx, c in zip(g.boxes, g.classes):
                w, h = bx[2] - bx[0], bx[3] - bx[1]
                anns.append(dict(id=aid, image_id=iid, category_id=int(c) + 1, bbox=[float(bx[0]), float(bx[1]), float(w), float(h)], area=float(w * h), iscrowd=0)); aid += 1
            for bx, c in zip(g.ignore_boxes, g.ignore_classes):
                w, h = bx[2] - bx[0], bx[3] - bx[1]
                for cc in ([0, 1] if c == -1 else [int(c)]):
                    anns.append(dict(id=aid, image_id=iid, category_id=cc + 1, bbox=[float(bx[0]), float(bx[1]), float(w), float(h)], area=float(w * h), iscrowd=1)); aid += 1
            b, c, l = dc[s.seq_id][t]
            for bx, cf, cl in zip(b, c, l):
                dts.append(dict(image_id=iid, category_id=int(cl) + 1, bbox=[float(bx[0]), float(bx[1]), float(bx[2] - bx[0]), float(bx[3] - bx[1])], score=float(cf)))
            ms.append(match_frame(b, c, l, g))
    gt = COCO(); gt.dataset = dict(images=images, annotations=anns, categories=[dict(id=1, name="vehicle"), dict(id=2, name="person")])
    with contextlib.redirect_stdout(io.StringIO()):
        gt.createIndex(); dt = gt.loadRes(dts); E = COCOeval(gt, dt, "bbox")
        E.params.iouThrs = np.array([0.5]); E.params.areaRng = [[0, 1e10]]; E.params.areaRngLbl = ["all"]; E.params.maxDets = [100]
        E.evaluate(); E.accumulate()
    pr = E.eval["precision"][0, :, :, 0, 0]  # (R=101, K)
    coco_ap = [float(np.mean(pr[:, k][pr[:, k] > -1])) for k in range(2)]
    s = summarize(ms); res = dict(config=name, coco_AP50_vehicle=coco_ap[0], coco_AP50_person=coco_ap[1],
                                  custom_allpoint_vehicle=s["AP50_vehicle"], custom_allpoint_person=s["AP50_person"])
    for c, nm in enumerate(["vehicle", "person"]):
        cf = np.concatenate([m.det_conf[(m.det_cls == c) & (m.det_state >= 0)] for m in ms])
        tp = np.concatenate([m.det_state[(m.det_cls == c) & (m.det_state >= 0)] for m in ms])
        res[f"custom_101pt_{nm}"] = ap101(cf, tp, s[f"nGT_{nm}"])
    return res


coco = pd.DataFrame([coco_check(n) for n in ["yolo11n_fp16", "yolo11l_fp16", "yolov8l_fp16", "yolo11l_trtint8"]])
coco.to_csv(OUT / "F_pycocotools_reference.csv", index=False); log("F_coco", coco.round(4).to_dict("records"))
# independent (Hungarian) vs greedy recall, per detector, all frames
hr = []
for n in ["yolo11n_fp16", "yolo11l_fp16"]:
    dc = load_cache(n) if n not in CACHE else CACHE[n]; hg = 0; hh = 0; N = 0; cg = 0; ch = 0; CN = 0
    for s in seqs:
        for t in range(s.n_frames):
            b, c, l = dc[s.seq_id][t]; q = gt_of(s.seq_id, t); g = s.gt[t]
            h1 = match_frame(b, c, l, g).gt_best_conf >= OPC; h2 = hungarian_hits(b, c, l, q)
            hg += h1.sum(); hh += h2.sum(); N += len(h1); cg += (h1 & g.critical).sum(); ch += (h2 & q["crit"]).sum(); CN += g.critical.sum()
    hr.append(dict(config=n, recall_greedy=hg / N, recall_hungarian=hh / N, crit_greedy=cg / CN, crit_hungarian=ch / CN))
log("F_greedy_vs_hungarian", pd.DataFrame(hr).round(5).to_dict("records"))


# =============================================================== G. quantisation / backend decomposition
acc = pd.read_csv(R / "E03_accuracy/accuracy.csv")
q = []
for m in FAM["v11"]:
    g = lambda p: med[(med.model == m) & (med.precision == p)].iloc[0]  # noqa: E731
    a = lambda p: acc[(acc.model == m) & (acc.precision == p)].iloc[0]  # noqa: E731
    E = {p: float(g(p).j) for p in ("fp32", "fp16", "trtfp16", "trtint8")}
    q.append(dict(model=m, **{f"J_{p}": v for p, v in E.items()}, **{f"lat_{p}": float(g(p).lat) for p in E},
                  **{f"mAP_{p}": float(a(p).mAP50) for p in E}, **{f"CR_{p}": float(a(p).critical_recall) for p in E},
                  precision_PT_fp32_to_fp16_pct=100 * (E["fp16"] / E["fp32"] - 1),
                  backend_PTfp16_to_TRTfp16_pct=100 * (E["trtfp16"] / E["fp16"] - 1),
                  precision_TRTfp16_to_int8_pct=100 * (E["trtint8"] / E["trtfp16"] - 1),
                  combined_PTfp16_to_TRTint8_pct=100 * (E["trtint8"] / E["fp16"] - 1)))
qd = pd.DataFrame(q); qd.to_csv(OUT / "G_quantisation_decomposition.csv", index=False)
log("G_decomp", qd[["model", "precision_PT_fp32_to_fp16_pct", "backend_PTfp16_to_TRTfp16_pct", "precision_TRTfp16_to_int8_pct", "combined_PTfp16_to_TRTint8_pct"]].round(1).to_dict("records"))
cross = []
for k in e04_dirs:
    s = pd.read_csv(R / f"E04_{k}/summary.csv", index_col=0); b = pd.read_csv(R / f"E04_{k}/bootstrap_vs_fixed_l.csv", index_col=0)
    for p in ["fixed-m", "per-frame adaptive", "temporal heuristic", "MDP (value iteration)"]:
        cross.append(dict(config=k, policy=p, J=s.loc[p, "energy_j_per_frame"], J_fixed_l=s.loc["fixed-l", "energy_j_per_frame"],
                          sav=b.loc[p, "savings_pct"], lo=b.loc[p, "savings_ci_lo"], hi=b.loc[p, "savings_ci_hi"],
                          dcr=b.loc[p, "d_crit_recall_pp"], dcr_lo=b.loc[p, "d_crit_ci_lo"], dcr_hi=b.loc[p, "d_crit_ci_hi"]))
cr = pd.DataFrame(cross); cr.to_csv(OUT / "G_within_backend_scheduling.csv", index=False)
log("G_cross", cr.round(3).to_dict("records"))
try:  # input-shape equivalence of PyTorch (auto letterbox) and the static 224x640 engines
    from ultralytics.data.augment import LetterBox
    im = np.zeros((375, 1242, 3), np.uint8)
    log("G_letterbox_pt_auto", list(LetterBox(new_shape=(640, 640), auto=True, stride=32)(image=im).shape))
    log("G_letterbox_engine", list(LetterBox(new_shape=(224, 640), auto=False, stride=32)(image=im).shape))
except Exception as e:  # pragma: no cover
    log("G_letterbox_error", repr(e))


# =============================================================== H. E05 checks
e5 = pd.read_json(R / "E05_online/runs.jsonl", lines=True); e5["seq"] = e5.seq.astype(str).str.zfill(4)
log("H_e05_unpaced_window_s_range", [float(e5[e5["mode"] == "unpaced"].wall_s.min()), float(e5[e5["mode"] == "unpaced"].wall_s.max())])
log("H_e05_paced_window_s_range", [float(e5[e5["mode"] == "paced"].wall_s.min()), float(e5[e5["mode"] == "paced"].wall_s.max())])
acts = np.load(R / "E04_v11_fp16/traces_actions.npz"); agree = []; pred = {}
for _, r in e5.iterrows():
    f = R / "E05_online" / f"actions_{r.seq}_{r['mode']}_{r.policy.replace(' ', '_')}.npy"
    a = np.load(f); b = acts[f"{r.policy}|{r.seq}"]; agree.append(float((a == b).mean()))
log("H_e05_action_agreement_min", float(min(agree)))
for mode in ("unpaced", "paced"):
    g = e5[e5["mode"] == mode].groupby("policy")[["gpu_energy_j", "frames"]].sum()
    log(f"H_e05_{mode}_savings_vs_fixed_l_pct", (100 * (1 - g.gpu_energy_j / g.loc["fixed-l", "gpu_energy_j"])).round(2).to_dict())
E5S = sorted(e5.seq.unique()); trace_sav = {}
for p in ["MDP (value iteration)", "temporal heuristic", "fixed-m"]:
    sub = main[(main.policy == p) & main.seq.isin(E5S)].energy.sum(); subl = main[(main.policy == "fixed-l") & main.seq.isin(E5S)].energy.sum()
    trace_sav[p] = dict(e05_subset=100 * (1 - sub / subl), all21=float(pooled.loc[p, "sav"]))
log("H_trace_savings_e05_subset_vs_all", trace_sav)
# rank of the E05 subset among all 5-sequence subsets (MDP savings): how typical is it?
from itertools import combinations  # noqa: E402
ems = main[main.policy == "MDP (value iteration)"].set_index("seq").energy; els = main[main.policy == "fixed-l"].set_index("seq").energy
allsub = np.array([1 - ems[list(c)].sum() / els[list(c)].sum() for c in combinations(SEQ, 5)])
mine = 1 - ems[E5S].sum() / els[E5S].sum()
log("H_e05_subset_percentile_among_all_5subsets", float(100 * (allsub < mine).mean()))
e5b_p = R / "E05b_online_long/runs.jsonl"
if e5b_p.exists():
    b = pd.read_json(e5b_p, lines=True); b["seq"] = b.seq.astype(str).str.zfill(4)
    log("H_e05b_runs", int(len(b))); log("H_e05b_window_s_min", float(b.wall_s.min()))
    agg_ = b.groupby(["seq", "policy"]).j_per_frame.agg(["median", "min", "max"]); agg_["spread_pct"] = 100 * (agg_["max"] - agg_["min"]) / agg_["median"]
    agg_.to_csv(OUT / "H_e05b_per_seq_policy.csv")
    log("H_e05b_rep_spread_median_max_pct", [float(agg_.spread_pct.median()), float(agg_.spread_pct.max())])
    # pooled savings: frame-weighted over sequences, using the per-(seq,policy) median J/frame and one pass of frames
    fr = {s: seq_T[s] for s in E5S}; md = agg_["median"].unstack("policy")
    tot = {p: sum(md.loc[s, p] * fr[s] for s in E5S) for p in md.columns}
    log("H_e05b_savings_vs_fixed_l_pct", {p: round(100 * (1 - tot[p] / tot["fixed-l"]), 2) for p in tot})
    # per-rep savings (pooled) to give a spread
    per_rep = b.pivot_table(index=["rep", "seq"], columns="policy", values="j_per_frame").reset_index()
    rs = {}
    for rep, g in per_rep.groupby("rep"):
        T = g.seq.map(fr).to_numpy()
        rs[int(rep)] = {p: round(100 * (1 - (g[p] * T).sum() / (g["fixed-l"] * T).sum()), 2) for p in md.columns}
    log("H_e05b_savings_per_rep", rs)
    # trace prediction for the same actions with E01 costs
    predE = {p: sum(COST["v11_fp16"][np.load(R / "E05b_online_long" / f"actions_{s}_rep0_{p.replace(' ', '_')}.npy")].sum() for s in E5S) /
             sum(fr.values()) for p in md.columns}
    meas = {p: tot[p] / sum(fr.values()) for p in tot}
    log("H_e05b_pred_vs_meas_jpf", {p: [round(predE[p], 4), round(meas[p], 4), round(100 * (meas[p] / predE[p] - 1), 2)] for p in tot})
    ag = [float((np.load(R / "E05b_online_long" / f"actions_{r.seq}_rep{r.rep}_{r.policy.replace(' ', '_')}.npy") == acts[f"{r.policy}|{r.seq}"]).mean())
          for _, r in b.iterrows()]
    log("H_e05b_action_agreement_min", float(min(ag)))
    b["integ_rel"] = (b.j_per_frame_integrated - b.j_per_frame) / b.j_per_frame
    log("H_e05b_integ_vs_counter_median_pct", float(100 * b.integ_rel.median()))
    log("H_e05b_crit_recall_equal_to_trace", {p: round(100 * float(b[b.policy == p].critical_recall.mean()), 3) for p in md.columns})


# =============================================================== I. MDP training-count leakage check
cnt = {}
for k in e04_dirs:
    meta = json.loads((R / f"E04_{k}/meta.json").read_text()); fo = meta["fold_of"]
    for f in range(meta["folds"]):
        c = np.load(R / f"E04_{k}/mdp_counts_fold{f}.npy").sum()
        exp_train = 36 * sum(seq_T[s] - 2 for s, ff in fo.items() if ff != f)
        exp_all = 36 * sum(seq_T[s] - 2 for s in fo)
        cnt[f"{k}/fold{f}"] = dict(count=float(c), expected_train_only=exp_train, expected_if_all=exp_all, ok=bool(c == exp_train))
    sel = json.loads((R / f"E04_{k}/selected_params.json").read_text())
    for s_ in sel:
        assert sorted(s_["test_seqs"]) == sorted(s for s, ff in fo.items() if ff == s_["fold"])
log("I_mdp_counts_train_only", all(v["ok"] for v in cnt.values()))
(OUT / "I_mdp_counts.json").write_text(json.dumps(cnt, indent=1))

(OUT / "validation_summary.json").write_text(json.dumps(REPORT, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
print("DONE")
