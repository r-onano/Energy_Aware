"""Generates report/generated/validation_numbers.tex and report/generated/val_*.tex from the independent-validation
outputs (results/V01_validation, results/V02_sensitivity_final, results/E05b_online_long, results/E08b_*).
Every number in the report's validation section comes from here.
Usage: .venv/bin/python scripts/make_validation_assets.py
"""
import json, re
from pathlib import Path

import numpy as np
import pandas as pd

R = Path("results"); G = Path("report/generated"); V1 = R / "V01_validation"; V2 = R / "V02_sensitivity_final"
S = json.loads((V1 / "validation_summary.json").read_text())
NUM = {}


def num(name, value, fmt="{:.2f}"):
    assert re.fullmatch(r"V[A-Za-z]+", name), name
    assert name not in NUM, name
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


def pct(x, d=1):
    return f"{x:.{d}f}"


# ---------------------------------------------------------------- A energy
num("VIntegAgreeMed", S["A_integ_vs_counter_absrel_median_pct"], "{:.1f}")
num("VIntegAgreeMax", S["A_integ_vs_counter_absrel_max_pct"], "{:.1f}")
num("VRepSpreadMed", S["A_rep_spread_median_pct"], "{:.1f}"); num("VRepSpreadMax", S["A_rep_spread_max_pct"], "{:.1f}")
num("VEOneRuns", S["A_runs"], "{:d}"); num("VEOneMinWin", S["A_min_window_s"], "{:.1f}")
num("VIdleBefore", S["A_idle_w_before_after"][0], "{:.1f}"); num("VIdleAfter", S["A_idle_w_before_after"][1], "{:.1f}")
med = pd.read_csv(V1 / "A_e01_recomputed.csv")
worst = med.loc[med.spread_pct.idxmax()]
num("VRepSpreadMaxCfg", f"{worst.model} {worst.precision.upper().replace('TRTFP16', 'TRT FP16').replace('TRTINT8', 'TRT INT8')}")

# ---------------------------------------------------------------- B parser / GT
num("VParserMismatch", S["B_frames_with_parser_mismatch"], "{:d}")
ev = S["B_evaluable_gt_by_type"]; cr = S["B_critical_gt_by_type"]
for k, n in [("Car", "Car"), ("Van", "Van"), ("Truck", "Truck"), ("Tram", "Tram"), ("Pedestrian", "Ped"), ("Cyclist", "Cyc")]:
    num(f"VN{n}", f"{ev.get(k, 0):,}".replace(",", "{,}")); num(f"VCrit{n}", f"{cr.get(k, 0):,}".replace(",", "{,}"))
num("VNSit", f"{ev.get('Person_sitting', 0):d}")
tot_crit = sum(cr.values()); num("VCycShareCritPct", 100 * cr["Cyclist"] / tot_crit, "{:.1f}")

# ---------------------------------------------------------------- C re-scoring
num("VRescoreEMax", S["C_energy_per_frame_maxabs_diff"], "{:.0e}")
pi = pd.read_csv(V1 / "C_e04_v11_fp16_pooled_independent.csv", index_col=0)
num("VIndepdCRMDP", pi.loc["MDP (value iteration)", "dcr"], "{:+.2f}")
num("VIndepSavMDP", pi.loc["MDP (value iteration)", "sav"], "{:.1f}")
num("VRescoreCRSeqMax", S["C_crit_recall_per_seq_maxabs_diff_pp"], "{:.1f}")
gh = pd.DataFrame(S["F_greedy_vs_hungarian"])
num("VGreedyHungMaxPP", 100 * max((gh.recall_hungarian - gh.recall_greedy).abs().max(), (gh.crit_hungarian - gh.crit_greedy).abs().max()), "{:.2f}")

# ---------------------------------------------------------------- D statistics
bs = pd.read_csv(V1 / "D_bootstrap_vs_fixed_l_B10000.csv", index_col=0)
m = bs.loc["MDP (value iteration)"]
num("VSavLoMDPB", m.sav_lo, "{:.1f}"); num("VSavHiMDPB", m.sav_hi, "{:.1f}")
num("VdCRLoMDPB", m.dcr_lo, "{:+.2f}"); num("VdCRHiMDPB", m.dcr_hi, "{:+.2f}")
num("VPNonInfMDP", 100 * m.p_dcr_ge_minus05, "{:.0f}")
h = bs.loc["temporal heuristic"]; num("VPNonInfHeur", 100 * h.p_dcr_ge_minus05, "{:.0f}")
pt = pd.read_csv(V1 / "D_paired_comparisons_effects_holm.csv")
SH = {"MDP (value iteration)": "MDP", "temporal heuristic": "heuristic", "per-frame adaptive": "per-frame", "fixed-l": "fixed-$l$",
      "fixed-m": "fixed-$m$", "MDP without safety floor": "MDP w/o floor", "MDP without switch penalty": "MDP w/o $w_{sw}$"}


def fp(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


L = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
     r"Comparison ($a$ vs.\ $b$) & Metric & $a-b$ pooled [95\% CI] & HL & $r_{rb}$ & $p$ & $p_{\text{Holm}}$ \\", r"\midrule"]
for (a, b), d in pt.groupby(["a", "b"], sort=False):
    first = True
    for _, r in d.iterrows():
        met = "savings (pp)" if r.metric.startswith("energy") else "crit.\\ recall (pp)"
        star = r"$^{*}$" if r.p_holm_family20 < 0.05 else ""
        L.append(f"{SH[a] + ' vs. ' + SH[b] if first else ''} & {met} & {r.pooled_diff:+.2f} [{r.boot_lo:+.2f}, {r.boot_hi:+.2f}] & "
                 f"{r.hodges_lehmann:+.2f} & {r.rank_biserial:+.2f} & {fp(r.p_wilcoxon)} & {fp(r.p_holm_family20)}{star} \\\\")
        first = False
L += [r"\bottomrule", r"\end{tabular}"]
(G / "val_paired_table.tex").write_text("\n".join(L))
num("VNSigRaw", int((pt.p_wilcoxon < 0.05).sum()), "{:d}"); num("VNSigHolm", int((pt.p_holm_family20 < 0.05).sum()), "{:d}")
crp = pt[pt.metric == "critical_recall_pp"]
num("VNSigRawCR", int((crp.p_wilcoxon < 0.05).sum()), "{:d}"); num("VNSigHolmCR", int((crp.p_holm_family20 < 0.05).sum()), "{:d}")


def prow(a, b, metric):
    return pt[(pt.a == a) & (pt.b == b) & (pt.metric == metric)].iloc[0]


r = prow("MDP (value iteration)", "temporal heuristic", "energy_savings_pp")
num("VMDPvsHeurSav", r.pooled_diff, "{:.1f}"); num("VMDPvsHeurSavLo", r.boot_lo, "{:+.1f}"); num("VMDPvsHeurSavHi", r.boot_hi, "{:+.1f}")
r = prow("MDP (value iteration)", "fixed-m", "energy_savings_pp")
num("VMDPvsFixMHolm", r.p_holm_family20, "{:.3f}")
r = prow("MDP (value iteration)", "per-frame adaptive", "energy_savings_pp"); num("VMDPvsPFRrb", r.rank_biserial, "{:.2f}")
num("VMDPvsPFSav", r.pooled_diff, "{:.1f}")
r = prow("temporal heuristic", "per-frame adaptive", "critical_recall_pp"); num("VHeurvsPFCRHolm", r.p_holm_family20, "{:.2f}")
r = prow("MDP (value iteration)", "fixed-l", "critical_recall_pp"); num("VMDPvsLCRHolm", r.p_holm_family20, "{:.2f}"); num("VMDPvsLCRp", r.p_wilcoxon, "{:.3f}")
r = prow("MDP without safety floor", "MDP (value iteration)", "critical_recall_pp"); num("VNoFloorCRHolm", r.p_holm_family20, "{:.3f}")

# ---------------------------------------------------------------- E disaggregation
dis = pd.read_csv(V1 / "E_detector_disaggregated.csv").set_index("config")
NAME = {"yolo11n_fp16": "YOLO11n FP16", "yolo11s_fp16": "YOLO11s FP16", "yolo11m_fp16": "YOLO11m FP16", "yolo11l_fp16": "YOLO11l FP16",
        "yolo11l_trtint8": "YOLO11l TRT INT8", "yolov8l_fp16": "YOLOv8l FP16", "yolov5lu_fp16": "YOLOv5lu FP16"}
L = [r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
     r"Detector & Car & Van & Truck & Tram & Ped. & Cyc. & Cyc.\ IoU$\geq$.5 & AP\textsubscript{50} person (excl.\ cyc.) & CR (excl.\ cyc.) \\", r"\midrule"]
for c, nm in NAME.items():
    d = dis.loc[c]
    L.append(f"{nm} & {100 * d.recall_Car:.1f} & {100 * d.recall_Van:.1f} & {100 * d.recall_Truck:.1f} & {100 * d.recall_Tram:.1f} & "
             f"{100 * d.recall_Pedestrian:.1f} & {100 * d.recall_Cyclist:.1f} & {100 * d.cyc_iou_ge05:.1f} & "
             f"{d.AP50_person:.3f} ({d.AP50_person_cyclists_ignored:.3f}) & {100 * d.critical_recall:.1f} ({100 * d.critical_recall_cyclists_ignored:.1f}) \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(G / "val_detector_type_table.tex").write_text("\n".join(L))
d = dis.loc["yolo11l_fp16"]
num("VRecCycElevenL", 100 * d.recall_Cyclist, "{:.1f}"); num("VRecPedElevenL", 100 * d.recall_Pedestrian, "{:.1f}")
num("VRecCarElevenL", 100 * d.recall_Car, "{:.1f}"); num("VRecTramElevenL", 100 * d.recall_Tram, "{:.1f}"); num("VRecVanElevenL", 100 * d.recall_Van, "{:.1f}")
num("VCycIouHiElevenL", 100 * d.cyc_iou_ge05, "{:.0f}"); num("VCycIouMidElevenL", 100 * d.cyc_iou_03_05, "{:.0f}")
num("VCycIouMedElevenL", d.cyc_iou_median, "{:.2f}")
num("VAPPNoCycElevenL", d.AP50_person_cyclists_ignored, "{:.3f}"); num("VCRNoCycElevenL", 100 * d.critical_recall_cyclists_ignored, "{:.1f}")
num("VCycRecMin", 100 * dis.recall_Cyclist.min(), "{:.0f}"); num("VCycRecMax", 100 * dis.recall_Cyclist.max(), "{:.0f}")
pty = pd.read_csv(V1 / "E_policy_critical_recall_by_type.csv")
GR = {"vehicle(<20m)": "Veh.\\ $<$20\\,m", "pedestrian": "Pedestrian", "cyclist": "Cyclist"}
POLS = ["fixed-m", "per-frame adaptive", "temporal heuristic", "MDP (value iteration)", "MDP without safety floor"]
L = [r"\begin{tabular}{@{}l" + "r" * 3 + r"@{}}", r"\toprule",
     "Policy & " + " & ".join(GR[g] + " (n=" + f"{int(pty[pty.group == g].n_critical.iloc[0]):,}".replace(",", "{,}") + ")" for g in GR) + r" \\",
     r"\midrule",
     "fixed-$l$ (CR \\%) & " + " & ".join(f"{pty[(pty.policy == 'fixed-l') & (pty.group == g)].crit_recall.iloc[0]:.1f}" for g in GR) + r" \\", r"\midrule"]
for p in POLS:
    cells = []
    for g in GR:
        q = pty[(pty.policy == p) & (pty.group == g)].iloc[0]; cells.append(f"{q.d_vs_fixed_l_pp:+.2f} [{q.ci_lo:+.2f}, {q.ci_hi:+.2f}]")
    L.append(f"{SH.get(p, p)} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
(G / "val_policy_type_table.tex").write_text("\n".join(L))
for p, k in [("MDP (value iteration)", "MDP"), ("temporal heuristic", "Heur")]:
    for g, gk in [("vehicle(<20m)", "Veh"), ("pedestrian", "Ped"), ("cyclist", "Cyc")]:
        q = pty[(pty.policy == p) & (pty.group == g)].iloc[0]
        num(f"VdCR{gk}{k}", q.d_vs_fixed_l_pp, "{:+.2f}"); num(f"VdCRLo{gk}{k}", q.ci_lo, "{:+.2f}"); num(f"VdCRHi{gk}{k}", q.ci_hi, "{:+.2f}")

# ---------------------------------------------------------------- F pycocotools
co = pd.read_csv(V1 / "F_pycocotools_reference.csv")
d_all = max((co.coco_AP50_vehicle - co.custom_allpoint_vehicle).abs().max(), (co.coco_AP50_person - co.custom_allpoint_person).abs().max())
d_101 = max((co.coco_AP50_vehicle - co.custom_101pt_vehicle).abs().max(), (co.coco_AP50_person - co.custom_101pt_person).abs().max())
num("VCocoMaxDiffAll", d_all, "{:.4f}"); num("VCocoMaxDiffOneOOne", d_101, "{:.4f}"); num("VCocoNCfg", len(co), "{:d}")

# ---------------------------------------------------------------- G quantisation
q = pd.read_csv(V1 / "G_quantisation_decomposition.csv")
L = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
     r"& \multicolumn{4}{c}{J/frame} & \multicolumn{4}{c}{Energy change (\%)} \\ \cmidrule(lr){2-5}\cmidrule(l){6-9}",
     r"Model & PT FP32 & PT FP16 & TRT FP16 & TRT INT8 & FP32$\to$FP16 (PT) & PT$\to$TRT (FP16) & FP16$\to$INT8 (TRT) & PT FP16$\to$TRT INT8 \\", r"\midrule"]
for _, r in q.iterrows():
    L.append(f"{r.model.replace('yolo11', 'YOLO11')} & {r.J_fp32:.3f} & {r.J_fp16:.3f} & {r.J_trtfp16:.3f} & {r.J_trtint8:.3f} & "
             f"{r.precision_PT_fp32_to_fp16_pct:+.0f} & {r.backend_PTfp16_to_TRTfp16_pct:+.0f} & {r.precision_TRTfp16_to_int8_pct:+.0f} & {r.combined_PTfp16_to_TRTint8_pct:+.0f} \\\\")
L += [r"\midrule", r"\multicolumn{9}{@{}l}{Critical recall (\%), PT FP32 / PT FP16 / TRT FP16 / TRT INT8: " +
      "; ".join(f"{r.model[-1]}: {100 * r.CR_fp32:.1f}/{100 * r.CR_fp16:.1f}/{100 * r.CR_trtfp16:.1f}/{100 * r.CR_trtint8:.1f}" for _, r in q.iterrows()) + r"} \\",
      r"\bottomrule", r"\end{tabular}"]
(G / "val_quant_table.tex").write_text("\n".join(L))
l = q[q.model == "yolo11l"].iloc[0]
num("VQBackendL", -l.backend_PTfp16_to_TRTfp16_pct, "{:.0f}"); num("VQIntOnTRTL", -l.precision_TRTfp16_to_int8_pct, "{:.0f}")
num("VQCombinedL", -l.combined_PTfp16_to_TRTint8_pct, "{:.0f}"); num("VQPrecPTL", -l.precision_PT_fp32_to_fp16_pct, "{:.0f}")
num("VQBackendMin", -q.backend_PTfp16_to_TRTfp16_pct.max(), "{:.0f}"); num("VQBackendMax", -q.backend_PTfp16_to_TRTfp16_pct.min(), "{:.0f}")
num("VQIntMin", -q.precision_TRTfp16_to_int8_pct.max(), "{:.0f}"); num("VQIntMax", -q.precision_TRTfp16_to_int8_pct.min(), "{:.0f}")
cr = pd.read_csv(V1 / "G_within_backend_scheduling.csv")
# absolute comparison: best PyTorch-FP16 scheduler vs TRT INT8 fixed-l
j_mdp_pt = cr[(cr.config == "v11_fp16") & (cr.policy == "MDP (value iteration)")].J.iloc[0]
j_l_int8 = cr[cr.config == "v11_trtint8"].J_fixed_l.iloc[0]
j_mdp_int8 = cr[(cr.config == "v11_trtint8") & (cr.policy == "MDP (value iteration)")].J.iloc[0]
num("VJMDPPT", j_mdp_pt, "{:.3f}"); num("VJLIntEight", j_l_int8, "{:.3f}"); num("VJMDPIntEight", j_mdp_int8, "{:.3f}")
fm = cr[cr.policy == "fixed-m"].set_index("config").sav; ts = cr[cr.policy.isin(["temporal heuristic", "MDP (value iteration)"])].groupby("config").sav.max()
beats = [k for k in fm.index if fm[k] >= ts[k]]
num("VFixMBeatsCfgs", ", ".join({"v5u_fp16": "YOLOv5u FP16", "v8_fp16": "YOLOv8 FP16"}.get(k, k) for k in beats) if beats else "none")
num("VFixMFiveSav", fm["v5u_fp16"], "{:.1f}"); num("VFixMEightSav", fm["v8_fp16"], "{:.1f}")
num("VBestTempFiveSav", ts["v5u_fp16"], "{:.1f}"); num("VMDPEightSav", cr[(cr.config == "v8_fp16") & (cr.policy == "MDP (value iteration)")].sav.iloc[0], "{:.1f}")
num("VFixMIntEightSav", fm["v11_trtint8"], "{:.1f}")

# ---------------------------------------------------------------- H E05 / E05b
num("VEFiveWinMin", S["H_e05_unpaced_window_s_range"][0], "{:.1f}"); num("VEFiveWinMax", S["H_e05_unpaced_window_s_range"][1], "{:.1f}")
num("VEFiveSubsetPctile", S["H_e05_subset_percentile_among_all_5subsets"], "{:.0f}")
num("VEFiveSubsetSavMDP", S["H_trace_savings_e05_subset_vs_all"]["MDP (value iteration)"]["e05_subset"], "{:.1f}")
num("VEFiveSubsetSavHeur", S["H_trace_savings_e05_subset_vs_all"]["temporal heuristic"]["e05_subset"], "{:.1f}")
num("VBWinMin", S["H_e05b_window_s_min"], "{:.1f}")
sv = S["H_e05b_savings_vs_fixed_l_pct"]
num("VBSavMDP", sv["MDP (value iteration)"], "{:.1f}"); num("VBSavHeur", sv["temporal heuristic"], "{:.1f}"); num("VBSavFixM", sv["fixed-m"], "{:.1f}")
reps = S["H_e05b_savings_per_rep"]
for p, k in [("MDP (value iteration)", "MDP"), ("temporal heuristic", "Heur"), ("fixed-m", "FixM")]:
    v = [reps[r][p] for r in reps]; num(f"VBSavMin{k}", min(v), "{:.1f}"); num(f"VBSavMax{k}", max(v), "{:.1f}")
num("VBSpreadMed", S["H_e05b_rep_spread_median_max_pct"][0], "{:.1f}"); num("VBSpreadMax", S["H_e05b_rep_spread_median_max_pct"][1], "{:.1f}")
pm = S["H_e05b_pred_vs_meas_jpf"]
num("VBPredDiffMin", min(v[2] for v in pm.values()), "{:+.1f}"); num("VBPredDiffMax", max(v[2] for v in pm.values()), "{:+.1f}")
num("VBActAgree", 100 * S["H_e05b_action_agreement_min"], "{:.0f}")
num("VBIntegDiff", S["H_e05b_integ_vs_counter_median_pct"], "{:+.1f}")
b = pd.read_json(R / "E05b_online_long/runs.jsonl", lines=True)
fl = b[b.policy == "fixed-l"]
num("VBFixLFPS", float((fl.frames / fl.wall_s).median()), "{:.0f}")
e5 = pd.read_json(R / "E05_online/runs.jsonl", lines=True); f5 = e5[(e5["mode"] == "unpaced") & (e5.policy == "fixed-l")]
num("VFiveFixLFPS", float((f5.frames / f5.wall_s).median()), "{:.0f}")
num("VBFixLJ", float(fl.j_per_frame.median()), "{:.3f}"); num("VBFixLW", float((fl.gpu_energy_j / fl.wall_s).median()), "{:.1f}")
num("VFiveFixLW", float((f5.gpu_energy_j / f5.wall_s).median()), "{:.1f}")

# ---------------------------------------------------------------- V02 sensitivity
gs = pd.read_csv(V2 / "mdp_grid_sensitivity.csv").set_index("grid")
r1 = gs.loc["run-1 grid: w_sw in {0,.05}, floor on/off"]
num("VGridRunOneSav", r1.savings_pct, "{:.1f}"); num("VGridRunOnedCR", r1.d_crit_pp, "{:+.2f}")
fix_only = gs[gs.index.str.startswith("w_sw =")]
num("VGridFixedSwMin", fix_only.savings_pct.min(), "{:.1f}"); num("VGridFixedSwMax", fix_only.savings_pct.max(), "{:.1f}")
fs = pd.read_csv(V2 / "fold_sensitivity.csv"); fb = fs[fs.run.str.startswith("E08b")]
for p, k in [("MDP (value iteration)", "MDP"), ("temporal heuristic", "Heur"), ("per-frame adaptive", "PerFrame"), ("MDP without safety floor", "MDPNoFloor")]:
    g = fb[fb.policy == p]
    num(f"VFoldSavMin{k}", g.savings.min(), "{:.1f}"); num(f"VFoldSavMax{k}", g.savings.max(), "{:.1f}")
    num(f"VFolddCRMin{k}", g.dcr.min(), "{:+.2f}"); num(f"VFolddCRMax{k}", g.dcr.max(), "{:+.2f}")
num("VFoldNAssign", fb.run.nunique(), "{:d}")
fa = fs[fs.run.str.startswith("E08_")]
num("VBootSeedSpreadMDP", float((fa[fa.policy == "MDP (value iteration)"].lo.max() - fa[fa.policy == "MDP (value iteration)"].lo.min())), "{:.1f}")
# sensitivity table
L = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r"Variant & MDP sav.\ \% & MDP $\Delta$CR & Heur.\ sav.\ \% & Heur.\ $\Delta$CR \\", r"\midrule"]
main_b = pd.read_csv(R / "E04_v11_fp16/bootstrap_vs_fixed_l.csv", index_col=0)
L.append(f"Reported (E04, length-sorted folds, run-2 grid) & {main_b.loc['MDP (value iteration)', 'savings_pct']:.1f} & {main_b.loc['MDP (value iteration)', 'd_crit_recall_pp']:+.2f} & "
         f"{main_b.loc['temporal heuristic', 'savings_pct']:.1f} & {main_b.loc['temporal heuristic', 'd_crit_recall_pp']:+.2f} \\\\")
L.append(f"Same folds, pre-specified run-1 MDP grid ($w_{{sw}}\\in\\{{0,0.05\\}}$) & {r1.savings_pct:.1f} & {r1.d_crit_pp:+.2f} & -- & -- \\\\")
for run, g in fb.groupby("run"):
    sd = run.split("seed")[-1]; mm = g.set_index("policy")
    L.append(f"Random fold assignment, seed {sd} (E08b) & {mm.loc['MDP (value iteration)', 'savings']:.1f} & {mm.loc['MDP (value iteration)', 'dcr']:+.2f} & "
             f"{mm.loc['temporal heuristic', 'savings']:.1f} & {mm.loc['temporal heuristic', 'dcr']:+.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(G / "val_sensitivity_table.tex").write_text("\n".join(L))

(G / "validation_numbers.tex").write_text("% AUTO-GENERATED by scripts/make_validation_assets.py -- do not edit\n" +
                                          "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(NUM.items())) + "\n")
(G / "validation_numbers.json").write_text(json.dumps(NUM, indent=1))
print(len(NUM), "validation numbers written"); print(json.dumps(NUM, indent=0)[:6000])
