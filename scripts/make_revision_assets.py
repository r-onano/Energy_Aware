"""Generates report/generated/revision_numbers.tex and rev_*.tex tables from results/V04_posthoc_safety_stats, V04b_skip_counterfactual
and (if present) E15_paced_repeated. Usage: .venv/bin/python scripts/make_revision_assets.py
"""
import json, re


def _pair(x):
    return [float(v) for v in re.findall(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", x.replace("np.float64", ""))]
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("results"); G = Path("report/generated"); NUM = {}


def num(k, v, f="{:.2f}"):
    assert re.fullmatch(r"R[A-Za-z]+", k) and k not in NUM, k
    NUM[k] = v if isinstance(v, str) else f.format(v)


PK = {"fixed-l": "FixL", "fixed-m": "FixM", "per-frame adaptive": "PerFrame", "temporal heuristic": "Heur", "MDP (value iteration)": "MDP",
      "MDP without safety floor": "NoFloor"}
SHORT = {"fixed-l": "fixed-$l$", "fixed-m": "fixed-$m$", "per-frame adaptive": "per-frame", "temporal heuristic": "heuristic",
         "MDP (value iteration)": "MDP", "MDP without safety floor": "MDP w/o floor"}
V = R / "V04_posthoc_safety_stats"
# ---- non-inferiority (one-sided, prespecified margin 0.5 pp)
ni = pd.read_csv(V / "noninferiority.csv").set_index("policy")
for p, k in PK.items():
    if p == "fixed-l":
        continue
    num(f"RNILB{k}", ni.loc[p, "lb95_one_sided"], "{:+.2f}"); num(f"RNIProp{k}", 100 * ni.loc[p, "prop_ge_minus_0_5"], "{:.0f}")
# ---- energy-cost variability
ev = pd.read_csv(V / "energy_cost_variability.csv").set_index("policy")
for p, k in PK.items():
    lo, hi = _pair(ev.loc[p, "ci_with_cost_variability"])
    flo, fhi = _pair(ev.loc[p, "ci_fixed_costs"])
    num(f"RCVLo{k}", lo, "{:.1f}"); num(f"RCVHi{k}", hi, "{:.1f}"); num(f"RFCLo{k}", flo, "{:.1f}"); num(f"RFCHi{k}", fhi, "{:.1f}")
# ---- temporal miss analysis table
S = pd.read_csv(V / "temporal_miss_summary.csv").set_index("policy")
L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
     r"Policy & Miss runs $\geq$3 fr.\ /1k [95\% CI] & Runs $\geq$5 fr.\ /1k & First det.\ $\leq$2 fr.\ (\%) & Tracks never det. & Mean track cov.\ (\%) & Crit.\ obj.-frames on \textsc{skip} \\",
     r"\midrule"]
for p in PK:
    r = S.loc[p]
    L.append(f"{SHORT[p]} & {r.runs_ge3_per_1000:.1f} [{r.runs_ge3_lo:.1f}, {r.runs_ge3_hi:.1f}] & {r.runs_ge5_per_1000:.1f} & {100 * r.ttfd_le2_share:.1f} & "
             f"{int(r.tracks_never_detected)} & {100 * r.mean_track_coverage:.1f} & {int(r.skip_frame_obj)} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; (G / "rev_temporal_table.tex").write_text("\n".join(L))
num("RNTracks", int(S.loc["fixed-l", "tracks"]), "{:d}"); num("RNCritFrames", f"{int(S.loc['fixed-l', 'critical_object_frames']):,}".replace(",", "{,}"))
for p, k in PK.items():
    r = S.loc[p]
    num(f"RRunsThree{k}", r.runs_ge3_per_1000, "{:.1f}"); num(f"RRunsFive{k}", r.runs_ge5_per_1000, "{:.1f}")
    num(f"RNever{k}", int(r.tracks_never_detected), "{:d}"); num(f"RCov{k}", 100 * r.mean_track_coverage, "{:.1f}")
    num(f"RFirstTwo{k}", 100 * r.ttfd_le2_share, "{:.1f}"); num(f"RSkipObj{k}", int(r.skip_frame_obj), "{:d}")
    num(f"RTTFDNinety{k}", r.ttfd_p90, "{:.0f}")
sk = json.loads((R / "V04b_skip_counterfactual/skip_counterfactual.json").read_text())
for p, k in [("MDP (value iteration)", "MDP"), ("MDP without safety floor", "NoFloor"), ("temporal heuristic", "Heur")]:
    d = sk[p]; num(f"RSkMiss{k}", d["missed_on_skip"], "{:d}"); num(f"RSkPrevMiss{k}", d["of_which_also_missed_by_policy_prev_frame"], "{:d}")
    num(f"RSkInduced{k}", d["skip_induced_upper_bound"], "{:d}"); num(f"RSkLHit{k}", d["of_which_detected_by_fixed_l_same_frame"], "{:d}")
# ---- criticality / ontology sensitivity table
C = pd.read_csv(V / "criticality_sensitivity.csv")
DEFS = list(dict.fromkeys(C.definition))
L = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule",
     r"Critical set (post hoc except first row) & $n_{crit}$ & CR fixed-$l$ (\%) & fixed-$m$ $\Delta$CR & heuristic $\Delta$CR & MDP $\Delta$CR [95\% CI] \\", r"\midrule"]
for d in DEFS:
    q = C[C.definition == d].set_index("policy")
    L.append(f"{d.replace('<', '$<$')} & {int(q.loc['fixed-l', 'n_critical'])} & {q.loc['fixed-l', 'cr_fixed_l']:.1f} & {q.loc['fixed-m', 'd_cr']:+.2f} & "
             f"{q.loc['temporal heuristic', 'd_cr']:+.2f} & {q.loc['MDP (value iteration)', 'd_cr']:+.2f} [{q.loc['MDP (value iteration)', 'lo']:+.2f}, {q.loc['MDP (value iteration)', 'hi']:+.2f}] \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; (G / "rev_sensitivity_table.tex").write_text("\n".join(L))
mdp = C[C.policy == "MDP (value iteration)"]
num("RSensMDPMin", mdp.d_cr.min(), "{:+.2f}"); num("RSensMDPMax", mdp.d_cr.max(), "{:+.2f}")
num("RSensMDPHiMax", mdp.hi.max(), "{:+.2f}")
# ---- E15 repeated paced (if present)
E = R / "E15_paced_repeated"
if (E / "meta.json").exists():  # only once the campaign has finished
    b = pd.read_json(E / "runs.jsonl", lines=True); b["seq"] = b.seq.astype(str).str.zfill(4)
    complete = b.groupby(["config", "rep"]).size()
    num("REFifteenRuns", len(b), "{:d}")
    rows = []
    for cfg, g in b.groupby("config"):
        per = g.groupby(["rep", "policy"]).apply(lambda x: x.gpu_energy_j.sum() / x.frames.sum()).unstack()
        per = per.dropna()
        sav = 100 * (1 - per.div(per["fixed-l"], axis=0))
        for p in ["fixed-m", "temporal heuristic", "MDP (value iteration)", "fixed-l"]:
            rows.append(dict(config=cfg, policy=p, reps=len(per), j_mean=per[p].mean(), sav_mean=sav[p].mean(), sav_min=sav[p].min(), sav_max=sav[p].max(),
                             w_mean=g[g.policy == p].mean_w.mean(), idle_min=g.idle_w_before.min(), idle_max=g.idle_w_before.max(),
                             pstates=",".join(map(str, sorted(g.pstate_before.unique()))), late_max=g.final_frame_late_s.max(),
                             cr=(g[g.policy == p].critical_recall * g[g.policy == p].n_critical).sum() / g[g.policy == p].n_critical.sum()))
    T = pd.DataFrame(rows); T.to_csv(G / "rev_paced_summary.csv", index=False)
    CK = {"v11_fp16": "PT", "v11_trtint8": "TRT"}
    L = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule", r"Detector pool & Policy & J/frame (paced) & Savings vs.\ fixed-$l$ \% (min--max over reps) & Mean W & Crit.\ rec.\ (\%) \\", r"\midrule"]
    for _, r in T.iterrows():
        L.append(f"{'YOLO11 PyTorch FP16' if r.config == 'v11_fp16' else 'YOLO11 TensorRT INT8'} & {SHORT[r.policy]} & {r.j_mean:.3f} & "
                 f"{r.sav_mean:.1f} ({r.sav_min:.1f}--{r.sav_max:.1f}) & {r.w_mean:.1f} & {100 * r.cr:.1f} \\\\")
        k = CK[r.config] + PK[r.policy]
        num(f"RP{k}Sav", r.sav_mean, "{:.1f}"); num(f"RP{k}SavMin", r.sav_min, "{:.1f}"); num(f"RP{k}SavMax", r.sav_max, "{:.1f}")
        num(f"RP{k}J", r.j_mean, "{:.3f}"); num(f"RP{k}W", r.w_mean, "{:.1f}")
    L += [r"\bottomrule", r"\end{tabular}"]; (G / "rev_paced_table.tex").write_text("\n".join(L))
    num("RPReps", int(T.reps.min()), "{:d}"); num("RPIdleMin", T.idle_min.min(), "{:.1f}"); num("RPIdleMax", T.idle_max.max(), "{:.1f}")
    num("RPStates", ",".join(sorted(set(",".join(T.pstates).split(",")))))
    num("RPLateMax", 1000 * T.late_max.max(), "{:.0f}")
    pt = T[(T.config == "v11_fp16")].set_index("policy"); ti = T[(T.config == "v11_trtint8")].set_index("policy")
    num("RPTRTvsPTL", 100 * (1 - ti.loc["fixed-l", "j_mean"] / pt.loc["fixed-l", "j_mean"]), "{:.1f}")
    num("RPTRTMDPvsPTL", 100 * (1 - ti.loc["MDP (value iteration)", "j_mean"] / pt.loc["fixed-l", "j_mean"]), "{:.1f}")
# ---- H1: like-for-like large/small energy ratios (E01 medians, PyTorch)
e1 = pd.read_json(R / "E01_profile/runs.jsonl", lines=True); med = e1.groupby(["model", "precision"]).j_per_frame.median()
rat = {}
for fam, (sm, lg) in {"FiveU": ("yolov5su", "yolov5lu"), "Eight": ("yolov8s", "yolov8l"), "Eleven": ("yolo11s", "yolo11l")}.items():
    for pr, pk in [("fp32", "ThirtyTwo"), ("fp16", "Sixteen")]:
        rat[(fam, pk)] = med[(lg, pr)] / med[(sm, pr)]; num(f"RLS{fam}{pk}", rat[(fam, pk)], "{:.2f}")
num("RLSMin", min(rat.values()), "{:.1f}"); num("RLSMax", max(rat.values()), "{:.1f}")
# ---- V05: original-grid MDP row, paired comparison, exact SKIP counterfactual, unobserved pairs, temporal paired CIs
V5 = R / "V05_original_grid_and_checks"
if (V5 / "summary.json").exists():
    sj = json.loads((V5 / "summary.json").read_text()); T5 = pd.read_csv(V5 / "table_iv_rows.csv").set_index("policy")
    o = T5.loc["MDP original grid"]
    for k, v, f in [("ROJ", o.j_per_frame, "{:.3f}"), ("ROSav", o.savings, "{:.1f}"), ("ROSavLo", o.sav_lo, "{:.1f}"), ("ROSavHi", o.sav_hi, "{:.1f}"),
                    ("ROCR", o.cr, "{:.2f}"), ("RODCR", o.d_cr, "{:+.2f}"), ("RODCRLo", o.dcr_lo, "{:+.2f}"), ("RODCRHi", o.dcr_hi, "{:+.2f}"),
                    ("ROMap", o.map50, "{:.3f}"), ("ROSw", o.sw_per_100, "{:.1f}"), ("ROShareL", o.share_l, "{:.0f}"), ("ROShareM", o.share_m, "{:.0f}"),
                    ("ROSkipShare", o.share_skip, "{:.0f}")]:
        num(k, v, f)
    num("ROExplSavLo", T5.loc["MDP exploratory (reported)", "sav_lo"], "{:.1f}"); num("ROExplSavHi", T5.loc["MDP exploratory (reported)", "sav_hi"], "{:.1f}")
    ni5 = sj["noninferiority"]; num("RONILB", ni5["MDP original grid"]["lb95_one_sided"], "{:+.2f}"); num("RONIProp", 100 * ni5["MDP original grid"]["prop_ge_minus_0_5"], "{:.0f}")
    pc = sj["paired_heuristic_vs_mdp_original"]
    num("ROHeurMinusSav", pc["heur_minus_mdporig_savings_pp"], "{:+.1f}"); num("ROHeurMinusSavLo", pc["ci"][0], "{:+.1f}"); num("ROHeurMinusSavHi", pc["ci"][1], "{:+.1f}")
    num("ROHeurMinusDCR", pc["heur_minus_mdporig_dcr_pp"], "{:+.2f}"); num("ROHeurMinusDCRLo", pc["ci_dcr"][0], "{:+.2f}"); num("ROHeurMinusDCRHi", pc["ci_dcr"][1], "{:+.2f}")
    sk5 = sj["skip_counterfactual_exact"]
    for nm, kk in [("MDP original grid", "Orig"), ("MDP exploratory (reported)", "Expl")]:
        num(f"RSX{kk}Miss", sk5[nm]["missed"], "{:d}"); num(f"RSX{kk}Attr", sk5[nm]["attributable_same_detector_fresh"], "{:d}")
        num(f"RSX{kk}LHit", sk5[nm]["detected_by_fixed_l_fresh"], "{:d}"); num(f"RSX{kk}Frames", sk5[nm]["critical_object_frames_on_skip"], "{:d}")
    un = sj["unobserved_pairs"]["MDP exploratory (reported)"]; num("RUnobsDecisions", f"{un['heldout_decisions']:,}".replace(",", "{,}"))
    num("RUnobsZeroL", int(sj["zero_count_large_pairs_per_fold"]["0"]), "{:d}")
    TP = pd.read_csv(V5 / "temporal_paired_vs_fixed_l.csv").set_index("policy")
    for p_, k in [("MDP (value iteration)", "MDP"), ("MDP original grid", "Orig"), ("temporal heuristic", "Heur"), ("MDP without safety floor", "NoFloor")]:
        r = TP.loc[p_]
        num(f"RTP{k}Runs", r.d_runs3, "{:+.2f}"); num(f"RTP{k}RunsLo", r.d_runs3_lo, "{:+.2f}"); num(f"RTP{k}RunsHi", r.d_runs3_hi, "{:+.2f}")
        num(f"RTP{k}Cov", r.d_cov, "{:+.2f}"); num(f"RTP{k}CovLo", r.d_cov_lo, "{:+.2f}"); num(f"RTP{k}CovHi", r.d_cov_hi, "{:+.2f}")
        num(f"RTP{k}Never", r.d_never, "{:+.0f}"); num(f"RTP{k}NeverLo", r.d_never_lo, "{:+.0f}"); num(f"RTP{k}NeverHi", r.d_never_hi, "{:+.0f}")
    # Table IV with labeled MDP rows and a one-sided NI lower-bound column
    lines = (G / "e04_main_table.tex").read_text().splitlines(); outl = []
    LB = {"fixed-$m$": ni.loc["fixed-m", "lb95_one_sided"], "per-frame adaptive": ni.loc["per-frame adaptive", "lb95_one_sided"],
          "temporal heuristic": ni.loc["temporal heuristic", "lb95_one_sided"], "MDP (value iteration)": ni.loc["MDP (value iteration)", "lb95_one_sided"],
          "MDP without safety floor": ni.loc["MDP without safety floor", "lb95_one_sided"]}
    for ln in lines:
        if ln.startswith(r"\begin{tabular}"):
            ln = ln.replace("}", "r}", 1) if False else ln.replace("@{}lrrrrrrrrr@{}", "@{}lrrrrrrrrrr@{}")
        elif ln.startswith("Policy &"):
            ln = ln.replace(r" \\", r" & NI LB \\")
        elif ln.strip().endswith(r"\\") and "&" in ln:
            name = ln.split("&")[0].strip()
            lb = LB.get(name)
            ln = ln.replace(r" \\", (f" & {lb:+.2f}" if lb is not None else " & --") + r" \\")
            if name == "MDP (value iteration)":
                orow = (f"MDP, prospective grid$^\\S$ & {o.j_per_frame:.3f} & {o.savings:.1f} [{o.sav_lo:.1f}, {o.sav_hi:.1f}] & {o.cr / 100:.4f} & "
                        f"{o.d_cr:+.2f} [{o.dcr_lo:+.2f}, {o.dcr_hi:+.2f}] & {o.map50:.3f} & {o.sw_per_100:.1f} & {o.residence:.1f} & {o.lat_ms:.1f} & "
                        f"{o.share_skip:.0f}/{o.share_n:.0f}/{o.share_s:.0f}/{o.share_m:.0f}/{o.share_l:.0f} & {ni5['MDP original grid']['lb95_one_sided']:+.2f} \\\\")
                ln = ln.replace("MDP (value iteration)", "MDP, exploratory grid$^\\ddagger$")
                outl.append(orow)
        outl.append(ln)
    (G / "rev_e04_main_table.tex").write_text("\n".join(outl))

# ---- online recall change and latency (E05, E15)
if (R / "E15_paced_repeated/meta.json").exists():
    b15 = pd.read_json(R / "E15_paced_repeated/runs.jsonl", lines=True)
    crp = b15.groupby(["config", "policy"]).apply(lambda x: (x.critical_recall * x.n_critical).sum() / x.n_critical.sum())
    num("RPPTMDPdCR", 100 * (crp[("v11_fp16", "MDP (value iteration)")] - crp[("v11_fp16", "fixed-l")]), "{:+.1f}")
    num("RPTRTMDPdCR", 100 * (crp[("v11_trtint8", "MDP (value iteration)")] - crp[("v11_trtint8", "fixed-l")]), "{:+.1f}")
    num("RPPFifteenMaxPNinetyFive", b15.lat_p95_ms.max(), "{:.1f}")
e5 = pd.read_json(R / "E05_online/runs.jsonl", lines=True)
num("RLatMaxPaced", e5[e5["mode"] == "paced"].lat_max_ms.max(), "{:.1f}"); num("RLatMaxUnpaced", e5[e5["mode"] == "unpaced"].lat_max_ms.max(), "{:.1f}")
num("RLatPNinetyFivePacedMDP", e5[(e5["mode"] == "paced") & (e5.policy == "MDP (value iteration)")].lat_p95_ms.max(), "{:.1f}")

# ---- Final-QA consistency items (close-vehicle dCR from exact replay; Table VI with E05c; E01 FPS)
O4 = pd.read_csv(R / "V04_posthoc_safety_stats/objects_by_policy.csv.gz", dtype={"seq": str}); C4 = O4[O4.crit]
for grp, k, f in [("veh", "Veh", lambda d: (d.cls == 0) & (d.depth < 20)), ("ped", "Ped", lambda d: d.type.isin(["Pedestrian", "Person_sitting"])),
                  ("cyc", "Cyc", lambda d: d.type == "Cyclist")]:
    l4 = C4[(C4.policy == "fixed-l") & f(C4)].hit.mean(); m4 = C4[(C4.policy == "MDP (value iteration)") & f(C4)].hit.mean()
    num(f"RGrp{k}DCRMDP", 100 * (m4 - l4), "{:+.2f}")
cs = pd.read_csv(V / "criticality_sensitivity.csv"); vrow = cs[(cs.definition == "nearby vehicles only (<20 m)") & (cs.policy == "MDP (value iteration)")].iloc[0]
assert abs(float(NUM["RGrpVehDCRMDP"]) - round(vrow.d_cr, 2)) < 1e-9, "close-vehicle dCR mismatch between replay and Table X source"
e1 = pd.read_json(R / "E01_profile/runs.jsonl", lines=True)
num("RFPSEOneElevenLSixteen", float(e1[(e1.model == "yolo11l") & (e1.precision == "fp16")].fps.median()) if "fps" in e1 else
    float((e1[(e1.model == "yolo11l") & (e1.precision == "fp16")].frames / e1[(e1.model == "yolo11l") & (e1.precision == "fp16")].wall_s).median()), "{:.0f}")
e5 = pd.read_json(R / "E05_online/runs.jsonl", lines=True); e5["seq"] = e5.seq.astype(str).str.zfill(4)
bc = pd.read_json(R / "E05c_online_long_mains/runs.jsonl", lines=True); bc["seq"] = bc.seq.astype(str).str.zfill(4)
Tn = e5[(e5["mode"] == "unpaced") & (e5.policy == "fixed-l")].set_index("seq").frames
mdc = bc.groupby(["seq", "policy"]).j_per_frame.median().unstack()
acts4 = np.load(R / "E04_v11_fp16/traces_actions.npz"); E4 = np.array(json.loads((R / "E04_v11_fp16/meta.json").read_text())["energy_j"])
PSH = {"MDP (value iteration)": "MDP", "fixed-l": "fixed-l", "fixed-m": "fixed-m", "temporal heuristic": "temporal heuristic"}
def agg5(d):
    return dict(frames=int(d.frames.sum()), E=d.gpu_energy_j.sum() / d.frames.sum(), W=np.average(d.mean_w, weights=d.wall_s),
                lat=np.average(d.lat_mean_ms, weights=d.frames), ovh=np.average(d.sched_overhead_mean_ms, weights=d.frames),
                cr=np.average(d.critical_recall, weights=d.n_critical))
L = [r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
     r"Campaign & Policy & Frames & J/frame & Savings vs $l$ (\%) & Mean W$^{*}$ & ms mean & Sched.\ ovh.\ (ms) & Crit.\ rec. & Trace diff.\ (\%) \\", r"\midrule"]
for mode, lab in [("unpaced", "E05 unpaced (superseded)")]:
    d = e5[e5["mode"] == mode]; ref = agg5(d[d.policy == "fixed-l"])["E"]
    for pol in PSH:
        a5 = agg5(d[d.policy == pol])
        L.append(f"{lab} & {PSH[pol]} & {a5['frames']} & {a5['E']:.3f} & {100 * (1 - a5['E'] / ref):.1f} & {a5['W']:.1f} & {a5['lat']:.1f} & {a5['ovh']:.3f} & {a5['cr']:.4f} & -- \\\\")
L.append(r"\addlinespace[2pt]")
totc = {p_: float((mdc[p_] * Tn.reindex(mdc.index)).sum()) for p_ in mdc.columns}; nT = float(Tn.reindex(mdc.index).sum())
for pol in PSH:
    g = bc[bc.policy == pol]; Ec = totc[pol] / nT
    pred = sum(E4[acts4[f"{pol}|{sq}"]].sum() for sq in mdc.index) / nT
    crc = np.average(g.critical_recall, weights=g.n_critical); Wc = np.average(g.mean_w, weights=g.wall_s)
    L.append(f"E05c unpaced, $\\geq$15\\,s, 3 reps (reference) & {PSH[pol]} & {int(g.frames.sum())} & {Ec:.3f} & {100 * (1 - Ec / (totc['fixed-l'] / nT)):.1f} & {Wc:.1f} & -- & -- & {crc:.4f} & {100 * (Ec / pred - 1):+.1f} \\\\")
    num("RCW" + {"MDP": "MDP", "fixed-l": "FixL", "fixed-m": "FixM", "temporal heuristic": "Heur"}[PSH[pol]], Wc, "{:.1f}")
L.append(r"\addlinespace[2pt]")
d = e5[e5["mode"] == "paced"]; ref = agg5(d[d.policy == "fixed-l"])["E"]
for pol in PSH:
    a5 = agg5(d[d.policy == pol])
    L.append(f"E05 paced 10\\,Hz & {PSH[pol]} & {a5['frames']} & {a5['E']:.3f} & {100 * (1 - a5['E'] / ref):.1f} & {a5['W']:.1f} & {a5['lat']:.1f} & {a5['ovh']:.3f} & {a5['cr']:.4f} & -- \\\\")
L += [r"\bottomrule", r"\end{tabular}"]; (G / "rev_e05_table.tex").write_text("\n".join(L))

ap11 = json.loads((R / "E11_kitti_to_nuscenes_mini/adapted_params.json").read_text())
ths = {tuple(x["per_frame"]["th"]) for x in ap11}; assert len(ths) == 1, ths
num("RNuADPFTh", "(" + ", ".join(f"{v:g}" for v in next(iter(ths))) + ")")

(G / "revision_numbers.tex").write_text("% AUTO-GENERATED by scripts/make_revision_assets.py -- do not edit\n" +
                                        "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(NUM.items())) + "\n")
(G / "revision_numbers.json").write_text(json.dumps(NUM, indent=1)); print(len(NUM), "revision numbers")
