"""Generates report/generated/external_numbers.tex, ext_*.tex tables and report/figures/robustness_kitti.pdf
(and cross-dataset tables/figures when E11 cross-dataset outputs exist) from results/E05c*, E09a, E09b, E11*.
Usage: .venv/bin/python scripts/make_external_assets.py
"""
import json, re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path("results"); G = Path("report/generated"); F = Path("report/figures")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
NUM = {}


def num(name, value, fmt="{:.2f}"):
    assert re.fullmatch(r"X[A-Za-z]+", name), name; assert name not in NUM, name
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


# ------------------------------------------------------------------ E05c (mains, long windows)
b = pd.read_json(R / "E05c_online_long_mains/runs.jsonl", lines=True); b["seq"] = b.seq.astype(str).str.zfill(4)
e5 = pd.read_json(R / "E05_online/runs.jsonl", lines=True); e5["seq"] = e5.seq.astype(str).str.zfill(4)
T = e5[(e5["mode"] == "unpaced") & (e5.policy == "fixed-l")].set_index("seq").frames.to_dict()
md = b.groupby(["seq", "policy"]).j_per_frame.median().unstack(); tot = {p: sum(md.loc[s, p] * T[s] for s in T) for p in md.columns}
for p, k in [("MDP (value iteration)", "MDP"), ("temporal heuristic", "Heur"), ("fixed-m", "FixM")]:
    num(f"XCSav{k}", 100 * (1 - tot[p] / tot["fixed-l"]), "{:.1f}")
    reps = []
    for r, g in b.groupby("rep"):
        m = g.pivot_table(index="seq", columns="policy", values="j_per_frame"); tt = {q: sum(m.loc[s, q] * T[s] for s in T) for q in m.columns}
        reps.append(100 * (1 - tt[p] / tt["fixed-l"]))
    num(f"XCSavMin{k}", min(reps), "{:.1f}"); num(f"XCSavMax{k}", max(reps), "{:.1f}")
sp = b.groupby(["seq", "policy"]).j_per_frame.agg(lambda x: 100 * (x.max() - x.min()) / x.median())
num("XCSpreadMed", sp.median(), "{:.1f}"); num("XCSpreadMax", sp.max(), "{:.1f}")
fl = b[b.policy == "fixed-l"]; num("XCFixLFPS", float((fl.frames / fl.wall_s).median()), "{:.0f}"); num("XCFixLW", float((fl.gpu_energy_j / fl.wall_s).median()), "{:.1f}")
num("XCWinMin", float(b.wall_s.min()), "{:.1f}")
acts = np.load(R / "E04_v11_fp16/traces_actions.npz"); E = np.array(json.loads((R / "E04_v11_fp16/meta.json").read_text())["energy_j"])
agree = [float((np.load(R / "E05c_online_long_mains" / f"actions_{r.seq}_rep{r.rep}_{r.policy.replace(' ', '_')}.npy") == acts[f"{r.policy}|{r.seq}"]).mean()) for _, r in b.iterrows()]
num("XCActAgree", 100 * min(agree), "{:.0f}")
pred = {p: sum(E[acts[f"{p}|{s}"]].sum() for s in T) / sum(T.values()) for p in md.columns}; meas = {p: tot[p] / sum(T.values()) for p in tot}
d = [100 * (meas[p] / pred[p] - 1) for p in pred]; num("XCPredDiffMin", min(d), "{:+.1f}"); num("XCPredDiffMax", max(d), "{:+.1f}")
trace_sub = {p: 100 * (1 - sum(E[acts[f'{p}|{s}']].sum() for s in T) / sum(E[acts[f'fixed-l|{s}']].sum() for s in T)) for p in md.columns}
num("XCTraceSavMDP", trace_sub["MDP (value iteration)"], "{:.1f}"); num("XCTraceSavHeur", trace_sub["temporal heuristic"], "{:.1f}")

# ------------------------------------------------------------------ E09a size proxy
c = json.loads((R / "E09a_size_proxy/calibration.json").read_text()); a = c["agreement_at_threshold"]
num("XTau", c["threshold_h_over_w"], "{:.3f}"); num("XTauPx", c["threshold_h_over_w"] * 1242, "{:.0f}")
num("XKappa", a["kappa"], "{:.2f}"); num("XPrec", a["precision"], "{:.2f}"); num("XRec", a["recall"], "{:.2f}")
num("XKappaCVMin", min(c["cv_test_kappa"]), "{:.2f}"); num("XKappaCVMax", max(c["cv_test_kappa"]), "{:.2f}")
num("XKappaPrior", c["a_priori_pinhole"]["kappa"], "{:.2f}"); num("XPrecPrior", c["a_priori_pinhole"]["precision"], "{:.2f}")
num("XNProxy", f"{a['n_proxy']:,}".replace(",", "{,}")); num("XNNear", f"{a['n_near']:,}".replace(",", "{,}"))
ps = pd.read_csv(R / "E09a_size_proxy/e04_v11_fp16_proxy_vs_depth_summary.csv")
for p, k in [("MDP (value iteration)", "MDP"), ("temporal heuristic", "Heur"), ("per-frame adaptive", "PerFrame"), ("fixed-m", "FixM"), ("MDP without safety floor", "MDPNoFloor")]:
    for kind, kk in [("proxy", "Proxy"), ("depth", "Depth")]:
        r = ps[(ps.policy == p) & (ps.critical == kind)].iloc[0]
        num(f"XdCR{kk}{k}", r.d_vs_l, "{:+.2f}")
        if kind == "proxy":
            num(f"XdCRLo{kk}{k}", r.lo, "{:+.2f}"); num(f"XdCRHi{kk}{k}", r.hi, "{:+.2f}")
num("XCRProxyFixL", ps[(ps.policy == "fixed-l") & (ps.critical == "proxy")].cr.iloc[0], "{:.1f}")

# ------------------------------------------------------------------ E09b strata
S = pd.read_csv(R / "E09b_kitti_strata/strata_summary.csv")
ORDER = {"object density": ["0", "1-3", "4-7", "8+"], "brightness (lighting proxy)": ["dark tertile", "middle tertile", "bright tertile"],
         "motion": ["low-motion tertile", "mid-motion tertile", "high-motion tertile"], "object group": ["vehicle<20m", "pedestrian", "cyclist"],
         "distance": ["<10 m", "10-20 m", "20-40 m", ">=40 m"], "occlusion": ["visible", "partly occluded", "largely occluded"],
         "truncation": ["truncated<0.15", "truncated>=0.15"]}
L = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
     r"Dimension & Stratum & $n_{crit}$ (seq.) & CR fixed-$l$ & MDP sav.\ \% & MDP $\Delta$CR [95\% CI] & Heur.\ sav.\ \% & Heur.\ $\Delta$CR [95\% CI] \\", r"\midrule"]
for dim, keys in ORDER.items():
    first = True
    for k in keys:
        m = S[(S.dimension == dim) & (S.stratum == k) & (S.policy == "MDP (value iteration)")]
        h = S[(S.dimension == dim) & (S.stratum == k) & (S.policy == "temporal heuristic")]
        if not len(m):
            continue
        m = m.iloc[0]; h = h.iloc[0]
        sv = lambda r: f"{r.savings:.1f}" if pd.notna(r.get("savings", np.nan)) else "--"  # noqa: E731
        dc = lambda r: (f"{r.d_cr:+.2f} [{r.d_cr_lo:+.2f}, {r.d_cr_hi:+.2f}]" if r.n_critical > 0 else "--")  # noqa: E731
        L.append(f"{dim if first else ''} & {k.replace('<', '$<$').replace('>=', '$\\geq$')} & {int(m.n_critical)} ({int(m.n_seqs)}) & "
                 f"{m.cr_fixed_l:.1f} & {sv(m)} & {dc(m)} & {sv(h)} & {dc(h)} \\\\")
        first = False
    L.append(r"\addlinespace[2pt]")
L += [r"\bottomrule", r"\end{tabular}"]
(G / "ext_strata_table.tex").write_text("\n".join(L))
g = lambda dim, k, p="MDP (value iteration)": S[(S.dimension == dim) & (S.stratum == k) & (S.policy == p)].iloc[0]  # noqa: E731
for k, kk in [("1-3", "Sparse"), ("4-7", "Mid"), ("8+", "Dense")]:
    r = g("object density", k); num(f"XDens{kk}SavMDP", r.savings, "{:.0f}"); num(f"XDens{kk}dCRMDP", r.d_cr, "{:+.2f}")
    num(f"XDens{kk}dCRLoMDP", r.d_cr_lo, "{:+.2f}"); num(f"XDens{kk}dCRHiMDP", r.d_cr_hi, "{:+.2f}")
    rh = g("object density", k, "temporal heuristic"); num(f"XDens{kk}SavHeur", rh.savings, "{:.0f}"); num(f"XDens{kk}dCRHeur", rh.d_cr, "{:+.2f}")
r = g("distance", ">=40 m"); num("XFarN", int(r.n_critical), "{:d}"); num("XFarSeqs", int(r.n_seqs), "{:d}"); num("XFardCRMDP", r.d_cr, "{:+.1f}")
num("XFarCRL", r.cr_fixed_l, "{:.1f}")
r = g("brightness (lighting proxy)", "dark tertile"); num("XDarkdCRMDP", r.d_cr, "{:+.2f}"); num("XDarkSavMDP", r.savings, "{:.0f}")
r = g("brightness (lighting proxy)", "bright tertile"); num("XBrightdCRMDP", r.d_cr, "{:+.2f}"); num("XBrightSavMDP", r.savings, "{:.0f}")
z = S[(S.dimension == "object density") & (S.stratum == "0") & (S.policy == "MDP (value iteration)")]
if len(z) and pd.notna(z.iloc[0].get("savings", np.nan)):
    num("XDensZeroSavMDP", z.iloc[0].savings, "{:.0f}")
# figure: dCR by stratum (MDP + heuristic) and savings by frame-level stratum
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw=dict(width_ratios=[1.35, 1]))
rows = [(dim, k) for dim, ks in ORDER.items() for k in ks if dim != "truncation"]
ax = axes[0]; ylab = []; labelled = set()
for i, (dim, k) in enumerate(rows):
    for p, col, off in [("MDP (value iteration)", "#2563eb", -0.15), ("temporal heuristic", "#059669", 0.15)]:
        q = S[(S.dimension == dim) & (S.stratum == k) & (S.policy == p)]
        if len(q) and q.iloc[0].n_critical > 0:
            q = q.iloc[0]; ax.errorbar(q.d_cr, i + off, xerr=[[q.d_cr - q.d_cr_lo], [q.d_cr_hi - q.d_cr]], fmt="o", ms=3, color=col, lw=0.9,
                                       label=None if p in labelled else ("MDP" if p.startswith("MDP") else "heuristic")); labelled.add(p)
    n = S[(S.dimension == dim) & (S.stratum == k) & (S.policy == "MDP (value iteration)")]
    ylab.append(f"{dim.split(' (')[0]}: {k} (n={int(n.iloc[0].n_critical) if len(n) else 0})")
ax.axvline(0, color="k", lw=0.6); ax.set_yticks(range(len(rows))); ax.set_yticklabels(ylab, fontsize=6); ax.invert_yaxis()
ax.set_xlabel("$\\Delta$ critical recall vs fixed-l (pp), 95% CI"); ax.legend(fontsize=6, loc="lower left"); ax.set_xlim(-16, 4)
ax = axes[1]; fr = [(dim, k) for dim in ["object density", "brightness (lighting proxy)", "motion"] for k in ORDER[dim]]
for i, (dim, k) in enumerate(fr):
    for p, col, off in [("MDP (value iteration)", "#2563eb", -0.15), ("temporal heuristic", "#059669", 0.15)]:
        q = S[(S.dimension == dim) & (S.stratum == k) & (S.policy == p)]
        if len(q) and pd.notna(q.iloc[0].get("savings", np.nan)):
            q = q.iloc[0]; ax.errorbar(q.savings, i + off, xerr=[[q.savings - q.sav_lo], [q.sav_hi - q.savings]], fmt="o", ms=3, color=col, lw=0.9)
ax.set_yticks(range(len(fr))); ax.set_yticklabels([f"{d.split(' (')[0]}: {k}" for d, k in fr], fontsize=6); ax.invert_yaxis()
ax.set_xlabel("Energy savings vs fixed-l (%), 95% CI")
fig.suptitle("KITTI tracking, YOLO11 FP16, held-out (E09b; trace-driven, measured per-model costs)", fontsize=8)
fig.tight_layout(); fig.savefig(F / "robustness_kitti.pdf"); plt.close(fig)

# ------------------------------------------------------------------ E11 pipeline tests
rep = json.loads((R / "E11_reproduce_e04/meta.json").read_text())
num("XReproMaxDiff", max(rep["max_abs_savings_diff"], rep["max_abs_dcr_diff"]), "{:.0e}")
ks = R / "E11_kitti_split_pipeline_test"; km = json.loads((ks / "meta.json").read_text())
zs = pd.read_csv(ks / "zero_shot_summary.csv").set_index("policy"); ad = pd.read_csv(ks / "adapted_summary.csv").set_index("policy")
num("XSplitAUC", km["clf_zero_shot_auc"], "{:.2f}"); num("XSplitPos", 100 * km["clf_target_pos_rate"], "{:.0f}")
for p, k in [("MDP (value iteration)", "MDP"), ("temporal heuristic", "Heur"), ("per-frame adaptive", "PerFrame"), ("MDP without safety floor", "MDPNoFloor")]:
    num(f"XZS{k}Sav", zs.loc[p, "savings_pct"], "{:.1f}"); num(f"XZS{k}dCR", zs.loc[p, "d_cr_pp"], "{:+.2f}")
    num(f"XAD{k}Sav", ad.loc[p, "savings_pct"], "{:.1f}"); num(f"XAD{k}dCR", ad.loc[p, "d_cr_pp"], "{:+.2f}")
    num(f"XAD{k}Sw", ad.loc[p, "switches_per_100f"], "{:.1f}"); num(f"XZS{k}Sw", zs.loc[p, "switches_per_100f"], "{:.1f}")


def transfer_table(zs, ad, fname):
    L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r"& \multicolumn{3}{c}{Zero-shot (source-tuned, frozen)} & \multicolumn{3}{c}{Adapted (target grouped CV)} \\ \cmidrule(lr){2-4}\cmidrule(l){5-7}",
         r"Policy & Sav.\ \% [95\% CI] & $\Delta$CR pp [95\% CI] & Sw/100f & Sav.\ \% [95\% CI] & $\Delta$CR pp [95\% CI] & Sw/100f \\", r"\midrule"]
    for p in ["fixed-m", "per-frame adaptive", "temporal heuristic", "MDP (value iteration)", "MDP without safety floor", "oracle (non-deployable)"]:
        cell = lambda d: (f"{d.loc[p, 'savings_pct']:.1f} [{d.loc[p, 'savings_lo']:.1f}, {d.loc[p, 'savings_hi']:.1f}] & "  # noqa: E731
                          f"{d.loc[p, 'd_cr_pp']:+.2f} [{d.loc[p, 'd_cr_lo']:+.2f}, {d.loc[p, 'd_cr_hi']:+.2f}] & {d.loc[p, 'switches_per_100f']:.1f}") if d is not None else "-- & -- & --"
        L.append(f"{p.replace(' (value iteration)', '').replace('oracle (non-deployable)', 'oracle$^\\dagger$')} & {cell(zs)} & {cell(ad)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (G / fname).write_text("\n".join(L))


transfer_table(zs, ad, "ext_kitti_split_table.tex")
# cross-dataset results (only if they exist)
cross = sorted(d for d in R.glob("E11_kitti_to_*") if (d / "meta.json").exists())
num("XNCross", len(cross), "{:d}")
for d in cross:
    zs = pd.read_csv(d / "zero_shot_summary.csv").set_index("policy")
    ad = pd.read_csv(d / "adapted_summary.csv").set_index("policy") if (d / "adapted_summary.csv").exists() else None
    transfer_table(zs, ad, f"ext_{d.name}_table.tex")
# ------------------------------------------------------------------ nuScenes mini (E10/E11/E12/E13)
nd = R / "E11_kitti_to_nuscenes_mini"
if (nd / "meta.json").exists():
    nm = json.loads((nd / "meta.json").read_text()); man = json.loads((R / "E10_nuscenes_mini/manifest.json").read_text())
    num("XNuScenes", nm["n_target_seqs"], "{:d}"); num("XNuFrames", nm["n_target_frames"], "{:d}"); num("XNuCrit", f"{man['n_critical']:,}".replace(",", "{,}"))
    num("XNuVeh", f"{man['class_counts']['vehicle']:,}".replace(",", "{,}")); num("XNuPer", man["class_counts"]["person"], "{:d}")
    num("XNuAUC", nm["clf_zero_shot_auc"], "{:.2f}"); num("XNuPos", 100 * nm["clf_target_pos_rate"], "{:.0f}")
    for i, m in enumerate("nsml"):
        num(f"XNuJ{m}", nm["target_costs"][i + 1], "{:.3f}"); num(f"XKiJ{m}", nm["source_costs"][i + 1], "{:.3f}")
    num("XNuCostRatio", 100 * (nm["target_costs"][4] / nm["source_costs"][4] - 1), "{:.0f}")
    zs = pd.read_csv(nd / "zero_shot_summary.csv").set_index("policy"); ad = pd.read_csv(nd / "adapted_summary.csv").set_index("policy")
    for p, k in [("MDP (value iteration)", "MDP"), ("temporal heuristic", "Heur"), ("per-frame adaptive", "PerFrame"),
                 ("MDP without safety floor", "MDPNoFloor"), ("fixed-m", "FixM"), ("fixed-s", "FixS"), ("oracle (non-deployable)", "Oracle")]:
        for d, mk in [(zs, "ZS"), (ad, "AD")]:
            num(f"XNu{mk}{k}Sav", d.loc[p, "savings_pct"], "{:.1f}"); num(f"XNu{mk}{k}dCR", d.loc[p, "d_cr_pp"], "{:+.2f}")
            num(f"XNu{mk}{k}SavLo", d.loc[p, "savings_lo"], "{:.1f}"); num(f"XNu{mk}{k}SavHi", d.loc[p, "savings_hi"], "{:.1f}")
            num(f"XNu{mk}{k}dCRLo", d.loc[p, "d_cr_lo"], "{:+.2f}"); num(f"XNu{mk}{k}dCRHi", d.loc[p, "d_cr_hi"], "{:+.2f}")
    st = pd.read_csv(R / "E13_nuscenes_analysis/strata_zero_shot.csv")
    L = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
         r"Stratum & Scenes & Frames & $n_{crit}$ & Policy & Sav.\ \% [95\% CI] & $\Delta$CR pp [95\% CI] \\", r"\midrule"]
    fmt = lambda v, lo, hi, f: (f"{v:{f}}" + ("" if pd.isna(lo) else f" [{lo:{f}}, {hi:{f}}]"))  # noqa: E731
    for sname, lab in [("all", "all"), ("day", "day"), ("night", "night"), ("rain (1 scene, no CI)", "rain$^\\ddagger$")]:
        first = True
        for p in ["fixed-m", "temporal heuristic", "MDP (value iteration)"]:
            r = st[(st.stratum == sname) & (st.policy == p)].iloc[0]
            L.append((f"{lab} & {r.n_seqs} & {r.frames} & {r.n_critical}" if first else "& & &") +
                     f" & {p.replace(' (value iteration)', '').replace('temporal ', '')} & {fmt(r.savings_pct, r.savings_lo, r.savings_hi, '.1f')} & "
                     f"{fmt(r.d_cr_pp, r.d_cr_lo, r.d_cr_hi, '+.2f')} \\\\")
            first = False
        L.append(r"\addlinespace[2pt]")
    L += [r"\bottomrule", r"\end{tabular}"]; (G / "ext_nuscenes_strata_table.tex").write_text("\n".join(L))
    g = lambda s, p: st[(st.stratum == s) & (st.policy == p)].iloc[0]  # noqa: E731
    for s, sk in [("day", "Day"), ("night", "Night")]:
        num(f"XNu{sk}Scenes", int(g(s, "fixed-m").n_seqs), "{:d}"); num(f"XNu{sk}Crit", int(g(s, "fixed-m").n_critical), "{:d}")
        for p, k in [("MDP (value iteration)", "MDP"), ("temporal heuristic", "Heur"), ("fixed-m", "FixM")]:
            r = g(s, p); num(f"XNu{sk}{k}Sav", r.savings_pct, "{:.1f}"); num(f"XNu{sk}{k}dCR", r.d_cr_pp, "{:+.2f}")
            num(f"XNu{sk}{k}dCRLo", r.d_cr_lo, "{:+.2f}"); num(f"XNu{sk}{k}dCRHi", r.d_cr_hi, "{:+.2f}")
    sh = json.loads((R / "E13b_nuscenes_action_shares/action_shares.json").read_text())
    for k, kk in [("MDP|day", "MDPDay"), ("MDP|night", "MDPNight"), ("heur|day", "HeurDay"), ("heur|night", "HeurNight")]:
        num(f"XNuShM{kk}", 100 * sh[k]["m"], "{:.1f}"); num(f"XNuShSkip{kk}", 100 * sh[k]["skip"], "{:.1f}")
        num(f"XNuShLight{kk}", 100 * (sh[k]["skip"] + sh[k]["n"] + sh[k]["s"]), "{:.1f}")
    pa = json.loads((R / "E13_nuscenes_analysis/proxy_agreement.json").read_text())
    num("XNuFW", pa["fx_over_w_nuscenes"], "{:.2f}"); num("XKiFW", pa["fx_over_w_kitti"], "{:.2f}")
    num("XNuNVeh", f"{pa['n_vehicles']:,}".replace(",", "{,}")); num("XNuNNear", pa["n_near"], "{:d}")
    for k, kk in [("unscaled", "Unsc"), ("rescaled", "Resc"), ("nuscenes_optimal_descriptive", "Opt")]:
        num(f"XNuTau{kk}", pa[k]["tau"], "{:.3f}"); num(f"XNuKappa{kk}", pa[k]["kappa"], "{:.2f}")
        num(f"XNuPrec{kk}", pa[k]["precision"], "{:.2f}"); num(f"XNuRec{kk}", pa[k]["recall"], "{:.2f}")
    # transferability figure: savings vs dCR, KITTI held-out (E04) vs nuScenes zero-shot / adapted
    k4 = pd.read_csv(R / "E04_v11_fp16/bootstrap_vs_fixed_l.csv").set_index("policy")
    k4 = k4.rename(columns=dict(savings_ci_lo="savings_lo", savings_ci_hi="savings_hi", d_crit_recall_pp="d_cr_pp", d_crit_ci_lo="d_cr_lo", d_crit_ci_hi="d_cr_hi"))
    pols = [("fixed-m", "s"), ("per-frame adaptive", "^"), ("temporal heuristic", "D"), ("MDP (value iteration)", "o")]
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    for d, col, lab in [(k4, "#6b7280", "KITTI held-out (E04)"), (zs, "#2563eb", "nuScenes zero-shot"), (ad, "#d97706", "nuScenes adapted")]:
        for p, mk in pols:
            r = d.loc[p]
            ax.errorbar(r.savings_pct, r.d_cr_pp, xerr=[[r.savings_pct - r.savings_lo], [r.savings_hi - r.savings_pct]],
                        yerr=[[r.d_cr_pp - r.d_cr_lo], [r.d_cr_hi - r.d_cr_pp]], fmt=mk, color=col, ms=4, lw=0.7, capsize=0)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], color=c, marker="o", ls="", label=l) for c, l in [("#6b7280", "KITTI held-out (E04)"), ("#2563eb", "nuScenes zero-shot"), ("#d97706", "nuScenes adapted")]]
    h2 = [Line2D([], [], color="k", marker=m, ls="", label=p.replace(" (value iteration)", "")) for p, m in pols]
    ax.legend(handles=h1 + h2, fontsize=5.5, loc="lower left", ncol=2); ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("Energy savings vs fixed-l (%)"); ax.set_ylabel("$\\Delta$ critical recall (pp, depth20)")
    ax.set_title("Transfer KITTI $\\rightarrow$ nuScenes mini (E11), 95% CI", fontsize=7)
    fig.tight_layout(); fig.savefig(F / "transfer_nuscenes.pdf"); plt.close(fig)

# ------------------------------------------------------------------ BDD100K 100K images (E14; single frames, detector ladder)
ed = R / "E14_bdd100k_100k_val"
if (ed / "meta.json").exists():
    em = json.loads((ed / "meta.json").read_text()); tb = pd.read_csv(ed / "recall_by_stratum_boot.csv"); ct = pd.read_csv(ed / "contrasts_holm.csv")
    sm = pd.read_csv(ed / "summary_by_stratum.csv")
    num("XBImg", f"{em['n_images']:,}".replace(",", "{,}")); num("XBPer", f"{em['person_total']:,}".replace(",", "{,}")); num("XBVeh", f"{em['vehicle_total']:,}".replace(",", "{,}"))
    SK = {"all": "All", "timeofday=daytime": "Day", "timeofday=night": "Night", "timeofday=dawn/dusk": "Dusk", "weather=clear": "Clear", "weather=rainy": "Rain", "weather=snowy": "Snow"}
    for st_, k in SK.items():
        for obj, ok in [("person", "P"), ("vehicle", "V")]:
            r = tb[(tb.stratum == st_) & (tb.object == obj)].iloc[0]
            num(f"XB{k}{ok}N", f"{int(r.n_objects):,}".replace(",", "{,}")); num(f"XB{k}{ok}Img", f"{int(r.n_images):,}".replace(",", "{,}"))
            for m in "nsml":
                num(f"XB{k}{ok}R{m}", r[f"recall_{m}"], "{:.1f}")
            for m in "nsm":
                num(f"XB{k}{ok}Gap{m}", r[f"gap_l_{m}"], "{:+.2f}"); num(f"XB{k}{ok}Gap{m}Lo", r[f"gap_l_{m}_lo"], "{:+.2f}"); num(f"XB{k}{ok}Gap{m}Hi", r[f"gap_l_{m}_hi"], "{:+.2f}")
    for _, r in ct.iterrows():
        k = {"timeofday=night vs timeofday=daytime": "NightDay", "weather=rainy vs weather=clear": "RainClear", "weather=snowy vs weather=clear": "SnowClear"}[r.contrast]
        num(f"XBC{k}", r.diff_gap_l_m_pp, "{:+.2f}"); num(f"XBC{k}Lo", r.lo, "{:+.2f}"); num(f"XBC{k}Hi", r.hi, "{:+.2f}"); num(f"XBC{k}P", r.p_holm, "{:.2f}")
    L = [r"\begin{tabular}{@{}lrrrrrrrr@{}}", r"\toprule",
         r"& & \multicolumn{4}{c}{Person recall \% (n/s/m/l)} & & \multicolumn{2}{c}{Vehicle} \\ \cmidrule(lr){3-6}\cmidrule(l){8-9}",
         r"Stratum & Images & $n$ & s & m & l & Gap $l{-}m$ pp [95\% CI] & Recall $l$ & Gap $l{-}m$ pp [95\% CI] \\", r"\midrule"]
    for st_ in ["all", "timeofday=daytime", "timeofday=dawn/dusk", "timeofday=night", "weather=clear", "weather=overcast", "weather=partly cloudy", "weather=rainy", "weather=snowy"]:
        p_ = tb[(tb.stratum == st_) & (tb.object == "person")].iloc[0]; v_ = tb[(tb.stratum == st_) & (tb.object == "vehicle")].iloc[0]
        L.append(f"{st_.split('=')[-1]} ({int(p_.n_objects)} pers.) & {int(p_.n_images)} & {p_.recall_n:.1f} & {p_.recall_s:.1f} & {p_.recall_m:.1f} & {p_.recall_l:.1f} & "
                 f"{p_.gap_l_m:+.2f} [{p_.gap_l_m_lo:+.2f}, {p_.gap_l_m_hi:+.2f}] & {v_.recall_l:.1f} & {v_.gap_l_m:+.2f} [{v_.gap_l_m_lo:+.2f}, {v_.gap_l_m_hi:+.2f}] \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]; (G / "ext_bdd_images_table.tex").write_text("\n".join(L))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, obj in zip(axes, ["person", "vehicle"]):
        for st_, col in [("timeofday=daytime", "#2563eb"), ("timeofday=dawn/dusk", "#d97706"), ("timeofday=night", "#111827"), ("weather=rainy", "#059669"), ("weather=snowy", "#9333ea")]:
            r = tb[(tb.stratum == st_) & (tb.object == obj)].iloc[0]; x = np.arange(4)
            y = [r[f"recall_{m}"] for m in "nsml"]; e = [[r[f"recall_{m}"] - r[f"recall_{m}_lo"] for m in "nsml"], [r[f"recall_{m}_hi"] - r[f"recall_{m}"] for m in "nsml"]]
            ax.errorbar(x, y, yerr=e, marker="o", ms=3, lw=1, color=col, label=f"{st_.split('=')[-1]} (n={int(r.n_objects)})", capsize=2)
        ax.set_xticks(range(4)); ax.set_xticklabels(["n", "s", "m", "l"]); ax.set_xlabel("YOLO11 model (FP16)"); ax.set_ylabel(f"{obj} recall @0.25 (%)")
        ax.legend(fontsize=5.5); ax.set_title(f"BDD100K 100K val, {obj}s (E14)", fontsize=7)
    fig.tight_layout(); fig.savefig(F / "bdd_ladder.pdf"); plt.close(fig)

(G / "external_numbers.tex").write_text("% AUTO-GENERATED by scripts/make_external_assets.py -- do not edit\n" +
                                        "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(NUM.items())) + "\n")
(G / "external_numbers.json").write_text(json.dumps(NUM, indent=1))
print(len(NUM), "external numbers"); print(json.dumps(NUM)[:3000])
