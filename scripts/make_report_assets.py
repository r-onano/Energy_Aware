"""Generates report/generated/numbers.tex, report/generated/*.tex tables and report/figures/*.pdf
from raw experiment outputs in results/. Every quantitative claim in the report comes from here.
Usage: .venv/bin/python scripts/make_report_assets.py
"""
import json, re, subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path("results"); G = Path("report/generated"); F = Path("report/figures")
G.mkdir(parents=True, exist_ok=True); F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
                     "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5})
FAM_COL = {"v5u": "#7c3aed", "v8": "#059669", "v11": "#2563eb"}
POL_COL = {"fixed": "#9aa5b1", "per-frame adaptive": "#d97706", "temporal heuristic": "#059669",
           "MDP (value iteration)": "#2563eb", "MDP without safety floor": "#93c5fd", "MDP without switch penalty": "#1e3a8a", "oracle (non-deployable)": "#dc2626"}
FAMS = {"v5u": ["yolov5nu", "yolov5su", "yolov5mu", "yolov5lu"], "v8": ["yolov8n", "yolov8s", "yolov8m", "yolov8l"],
        "v11": ["yolo11n", "yolo11s", "yolo11m", "yolo11l"]}
FAM_OF = {m: f for f, ms in FAMS.items() for m in ms}
FAM_NAME = {"v5u": "YOLOv5u", "v8": "YOLOv8", "v11": "YOLO11"}
PREC_NAME = {"fp32": "FP32", "fp16": "FP16", "trtfp16": "TRT FP16", "trtint8": "TRT INT8"}
NUM = {}


def num(name, value, fmt="{:.2f}"):
    assert re.fullmatch(r"[A-Za-z]+", name), name
    NUM[name] = fmt.format(value) if not isinstance(value, str) else value


MKEY = {f"{pre}{sz}{suf}": f"{fam}{sz.upper()}" for pre, fam, suf in [("yolo11", "Eleven", ""), ("yolov8", "Eight", ""), ("yolov5", "Five", "u")]
        for sz in "nsml"}
PKEY = {"fp32": "FPThirtyTwo", "fp16": "FPSixteen", "trtfp16": "TRTFP", "trtint8": "TRTINT", "unpaced": "Unpaced", "paced": "Paced"}
FKEY = {"v11": "Eleven", "v8": "Eight", "v5u": "Five"}


def letters(s):
    return MKEY.get(s) or PKEY.get(s) or FKEY.get(s) or re.sub(r"[^A-Za-z]", "", s.title())


# ------------------------------------------------------------------ dataset (E03)
acc_dir = sorted(R.glob("E03_accuracy*"))[-1]
ds = json.loads((acc_dir / "dataset_stats.json").read_text())
num("NSeqs", ds["n_seqs"], "{:d}"); num("NFrames", f"{ds['n_frames']:,}".replace(",", "{,}"))
num("SeqMinLen", ds["min_len"], "{:d}"); num("SeqMaxLen", ds["max_len"], "{:d}")
num("NGTVehicle", f"{ds['n_gt_vehicle']:,}".replace(",", "{,}")); num("NGTPerson", f"{ds['n_gt_person']:,}".replace(",", "{,}"))
num("NCritical", f"{ds['n_critical']:,}".replace(",", "{,}"))
num("PctFramesCritical", 100 * ds["frames_with_critical"] / ds["n_frames"], "{:.1f}")
acc = pd.read_csv(acc_dir / "accuracy.csv")
for _, r in acc.iterrows():
    k = letters(r.model) + letters(r.precision)
    num("MAP" + k, r.mAP50, "{:.3f}"); num("ACR" + k, 100 * r.critical_recall, "{:.1f}")
    num("APV" + k, r.AP50_vehicle, "{:.3f}"); num("APP" + k, r.AP50_person, "{:.3f}")

# ------------------------------------------------------------------ E01 profile
prof = pd.read_json(R / "E01_profile" / "runs.jsonl", lines=True)
pm = prof.groupby(["model", "precision"]).agg(j=("j_per_frame", "median"), j_int=("j_per_frame_integrated", "median"),
        jmin=("j_per_frame", "min"), jmax=("j_per_frame", "max"), lat=("lat_mean_ms", "median"), p95=("lat_p95_ms", "median"),
        w=("mean_w", "median"), peak=("peak_w", "max"), fps=("fps", "median"), temp=("max_temp_c", "max"),
        clk=("sm_clock_mhz", "median")).reset_index()
pm["family"] = pm.model.map(FAM_OF)
pm.to_csv(G / "e01_profile_median.csv", index=False)
meta01 = json.loads((R / "E01_profile" / "meta.json").read_text())
num("IdleW", meta01["idle_w_before"], "{:.1f}")
num("CounterIntegAgreePct", 100 * np.median(np.abs(prof.j_per_frame_integrated / prof.j_per_frame - 1)), "{:.1f}")
num("RepSpreadPct", 100 * np.median((pm.jmax - pm.jmin) / pm.j), "{:.1f}")
num("MaxTempEOne", prof.max_temp_c.max(), "{:.0f}")
for _, r in pm.iterrows():
    k = letters(r.model) + letters(r.precision)
    num("E" + k, r.j, "{:.3f}"); num("Lat" + k, r.lat, "{:.1f}"); num("W" + k, r.w, "{:.1f}")
g = lambda m, p, c="j": float(pm[(pm.model == m) & (pm.precision == p)][c].iloc[0])
num("RatioLNElevenFP", g("yolo11l", "fp16") / g("yolo11n", "fp16"), "{:.1f}")
num("RatioLNElevenFPThirtyTwo", g("yolo11l", "fp32") / g("yolo11n", "fp32"), "{:.1f}")
num("FPSixteenSaveLElevenPct", 100 * (1 - g("yolo11l", "fp16") / g("yolo11l", "fp32")), "{:.0f}")
num("FPSixteenSaveNElevenPct", 100 * (1 - g("yolo11n", "fp16") / g("yolo11n", "fp32")), "{:.0f}")
if ((pm.model == "yolo11l") & (pm.precision == "trtint8")).any():
    num("TRTIntSaveLElevenPct", 100 * (1 - g("yolo11l", "trtint8") / g("yolo11l", "fp16")), "{:.0f}")
    num("TRTFPSaveLElevenPct", 100 * (1 - g("yolo11l", "trtfp16") / g("yolo11l", "fp16")), "{:.0f}")
    num("TRTIntSaveNElevenPct", 100 * (1 - g("yolo11n", "trtint8") / g("yolo11n", "fp16")), "{:.0f}")

# table: profile + accuracy
tab = pm.merge(acc, on=["model", "precision"], how="left")
lines = [r"\begin{tabular}{@{}llrrrrrrrr@{}}", r"\toprule",
         r"Model & Prec. & J/frame & ms (mean) & ms (p95) & FPS & W (mean) & mAP\textsubscript{50} & Crit.\ rec. & Recall \\", r"\midrule"]
order = {p: i for i, p in enumerate(["fp32", "fp16", "trtfp16", "trtint8"])}
tab["po"] = tab.precision.map(order); tab["fo"] = tab.family.map({"v5u": 0, "v8": 1, "v11": 2})
tab["so"] = tab.model.map(lambda m: FAMS[FAM_OF[m]].index(m))
prev_f = None
for _, r in tab.sort_values(["fo", "po", "so"]).iterrows():
    if prev_f is not None and (r.family, r.precision) != prev_f:
        lines.append(r"\addlinespace[2pt]")
    prev_f = (r.family, r.precision)
    a = lambda x, f="{:.3f}": ("--" if pd.isna(x) else f.format(x))
    lines.append(f"{r.model} & {PREC_NAME[r.precision]} & {r.j:.3f} & {r.lat:.1f} & {r.p95:.1f} & {r.fps:.0f} & {r.w:.1f} & "
                 f"{a(r.mAP50)} & {a(r.critical_recall)} & {a(r.recall)} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(G / "e01_table.tex").write_text("\n".join(lines))

# figure: energy vs accuracy for detectors
fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, metric, lab in [(axes[0], "mAP50", "mAP$_{50}$ (KITTI tracking, 2 classes)"), (axes[1], "critical_recall", "Critical-object recall @0.25")]:
    for fam in FAMS:
        for prec, mk in [("fp16", "o"), ("fp32", "s"), ("trtfp16", "^"), ("trtint8", "D")]:
            d = tab[(tab.family == fam) & (tab.precision == prec)].sort_values("so")
            if len(d) == 0 or d[metric].isna().all():
                continue
            ax.plot(d.j, d[metric], marker=mk, color=FAM_COL[fam], lw=1 if prec == "fp16" else 0.6,
                    ls="-" if prec == "fp16" else ":", ms=4, label=f"{FAM_NAME[fam]} {PREC_NAME[prec]}")
            if prec == "fp16":
                for _, r in d.iterrows():
                    ax.annotate(r.model[-1] if r.model[-1] != "u" else r.model[-2], (r.j, r[metric]), fontsize=7,
                                xytext=(3, -8), textcoords="offset points", color=FAM_COL[fam])
    ax.set_xlabel("Measured GPU energy (J/frame, NVML, RTX 4050 Laptop)"); ax.set_ylabel(lab)
axes[0].legend(fontsize=6.5, ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(F / "detector_pareto.pdf"); plt.close(fig)

# ------------------------------------------------------------------ E04 policy results
def e04(dirname):
    d = R / dirname
    if not d.exists():
        return None
    return dict(summary=pd.read_csv(d / "summary.csv"), boot=pd.read_csv(d / "bootstrap_vs_fixed_l.csv"),
                tests=pd.read_csv(d / "paired_tests.csv"), per_seq=pd.read_csv(d / "per_sequence.csv"),
                sweeps=pd.read_csv(d / "test_sweeps.csv"), meta=json.loads((d / "meta.json").read_text()),
                sel=json.loads((d / "selected_params.json").read_text()), dir=d)

MAIN = e04("E04_v11_fp16")
num("DeltaPP", 100 * MAIN["meta"]["delta"], "{:.1f}")
PSHORT = {"fixed-n": "FixN", "fixed-s": "FixS", "fixed-m": "FixM", "fixed-l": "FixL", "per-frame adaptive": "PerFrame",
          "temporal heuristic": "Heur", "MDP (value iteration)": "MDP", "MDP without safety floor": "MDPNoFloor",
          "MDP without switch penalty": "MDPNoSw",
          "oracle (non-deployable)": "Oracle"}
PORDER = list(PSHORT)


def policy_table(res, fname, caption_rows=None):
    s = res["summary"].set_index("policy"); b = res["boot"].set_index("policy")
    L = [r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
         r"Policy & J/frame & Savings vs $l$ [95\% CI] & Crit.\ rec. & $\Delta$CR pp [95\% CI] & mAP\textsubscript{50} & Sw/100f & Resid. & ms & Mix skip/n/s/m/l (\%) \\",
         r"\midrule"]
    for p in PORDER:
        if p not in s.index:
            continue
        r = s.loc[p]; q = b.loc[p]
        mix = "/".join(f"{100 * r[f'share_{a}']:.0f}" for a in ["skip", "n", "s", "m", "l"])
        ci = (f"{q.savings_pct:.1f} [{q.savings_ci_lo:.1f}, {q.savings_ci_hi:.1f}]" if p != "fixed-l" else "0 (ref.)")
        dci = (f"{q.d_crit_recall_pp:+.2f} [{q.d_crit_ci_lo:+.2f}, {q.d_crit_ci_hi:+.2f}]" if p != "fixed-l" else "ref.")
        nm = p.replace("oracle (non-deployable)", "oracle$^\\dagger$").replace("fixed-", "fixed-$").replace("$n", "$n$").replace("$s", "$s$").replace("$m", "$m$").replace("$l", "$l$") if p.startswith("fixed") or p.startswith("oracle") else p
        if p.startswith("fixed"):
            nm = f"fixed-${p[-1]}$"
        if p == "fixed-l":
            L.append(r"\midrule")
        L.append(f"{nm} & {r.energy_j_per_frame:.3f} & {ci} & {r.critical_recall:.4f} & {dci} & {r.mAP50:.3f} & "
                 f"{r.switches_per_100f:.1f} & {r.mean_residence_frames:.1f} & {r.lat_mean_ms:.1f} & {mix} \\\\")
        if p == "fixed-l":
            L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}"]
    (G / fname).write_text("\n".join(L))


policy_table(MAIN, "e04_main_table.tex")
s = MAIN["summary"].set_index("policy"); b = MAIN["boot"].set_index("policy")
for p, k in PSHORT.items():
    if p in s.index:
        num("Sav" + k, b.loc[p, "savings_pct"], "{:.1f}"); num("SavLo" + k, b.loc[p, "savings_ci_lo"], "{:.1f}")
        num("SavHi" + k, b.loc[p, "savings_ci_hi"], "{:.1f}")
        num("CR" + k, 100 * s.loc[p, "critical_recall"], "{:.2f}"); num("dCR" + k, b.loc[p, "d_crit_recall_pp"], "{:+.2f}")
        num("dCRLo" + k, b.loc[p, "d_crit_ci_lo"], "{:+.2f}"); num("dCRHi" + k, b.loc[p, "d_crit_ci_hi"], "{:+.2f}")
        num("EJ" + k, s.loc[p, "energy_j_per_frame"], "{:.3f}"); num("MAP" + k, s.loc[p, "mAP50"], "{:.3f}")
        num("Sw" + k, s.loc[p, "switches_per_100f"], "{:.1f}"); num("Res" + k, s.loc[p, "mean_residence_frames"], "{:.1f}")
        num("Skip" + k, 100 * s.loc[p, "share_skip"], "{:.0f}"); num("ShareL" + k, 100 * s.loc[p, "share_l"], "{:.0f}")
        num("ShareN" + k, 100 * s.loc[p, "share_n"], "{:.0f}"); num("ShareS" + k, 100 * s.loc[p, "share_s"], "{:.0f}")
        num("ShareM" + k, 100 * s.loc[p, "share_m"], "{:.0f}"); num("ShareML" + k, 100 * (s.loc[p, "share_m"] + s.loc[p, "share_l"]), "{:.0f}")
num("NCritMissFixL", int(s.loc["fixed-l", "critical_missed"]), "{:d}")
t = MAIN["tests"]
for _, r in t.iterrows():
    k = "P" + PSHORT.get(r.a, "X") + "vs" + PSHORT.get(r.b, "X") + {"energy_j_per_frame": "E", "critical_recall": "CR", "mAP50": "MAP", "switches_per_100f": "SW"}[r.metric]
    if r.p_wilcoxon >= 1e-3:
        num(k, r.p_wilcoxon, "{:.2g}")
    else:
        mant, ex = f"{r.p_wilcoxon:.1e}".split("e"); num(k, f"{mant}\\times10^{{{int(ex)}}}", "{}")
# selection grid sizes
tt = pd.read_csv(MAIN["dir"] / "train_selection_tables.csv")
num("NHeurGrid", int((tt[(tt.fold == 0)].policy == "temporal-heuristic").sum()), "{:d}")
num("NPFGrid", int((tt[(tt.fold == 0)].policy == "per-frame").sum()), "{:d}")
num("NMDPGrid", int((tt[(tt.fold == 0)].policy == "mdp").sum()), "{:d}")
# per-sequence worst-case critical recall drop for MDP vs fixed-l
ps = MAIN["per_seq"]
pv = ps.pivot(index="seq", columns="policy", values="critical_recall")
for p in ["MDP (value iteration)", "temporal heuristic", "per-frame adaptive", "MDP without safety floor", "fixed-m"]:
    d = 100 * (pv[p] - pv["fixed-l"]); num("WorstSeqdCR" + PSHORT[p], d.min(), "{:+.1f}")
    num("NSeqWorse" + PSHORT[p], int((d < -0.5).sum()), "{:d}")
pe = ps.pivot(index="seq", columns="policy", values="energy_j_per_frame")
sv = 100 * (1 - pe["MDP (value iteration)"] / pe["fixed-l"])
num("SeqSavMinMDP", sv.min(), "{:.1f}"); num("SeqSavMaxMDP", sv.max(), "{:.1f}")

# Pareto figure: test sweeps (visualisation only) + selected points
sw = MAIN["sweeps"].groupby(["policy", "params"]).agg(E=("energy_j", "sum"), N=("frames", "sum"), ct=("crit_tot", "sum"), ch=("crit_hit", "sum")).reset_index()
sw["e"] = sw.E / sw.N; sw["cr"] = sw.ch / sw.ct
fig, ax = plt.subplots(figsize=(6.4, 4))
for pol, col, lab in [("per-frame", POL_COL["per-frame adaptive"], "per-frame configs"), ("temporal-heuristic", POL_COL["temporal heuristic"], "heuristic configs"),
                      ("mdp", POL_COL["MDP (value iteration)"], "MDP configs ($w_E$ sweep)")]:
    d = sw[sw.policy == pol]; ax.scatter(d.e, 100 * d.cr, s=8, color=col, alpha=0.35, lw=0, label=lab)
for p in PORDER:
    if p in s.index:
        c = POL_COL.get(p, POL_COL["fixed"]); mk = "s" if p.startswith("fixed") else ("*" if "oracle" in p else "o")
        ax.scatter(s.loc[p, "energy_j_per_frame"], 100 * s.loc[p, "critical_recall"], color=c, marker=mk, s=60 if mk == "*" else 36,
                   edgecolor="black", lw=0.6, zorder=5)
        off = {"temporal heuristic": (-40, 34), "fixed-m": (28, 16), "per-frame adaptive": (14, 34), "MDP (value iteration)": (-78, 18),
               "MDP without switch penalty": (14, -24), "fixed-l": (-22, 10), "MDP without safety floor": (8, -4)}.get(p, (5, 3))
        ax.annotate(p.replace(" (value iteration)", "").replace(" (non-deployable)", ""), (s.loc[p, "energy_j_per_frame"], 100 * s.loc[p, "critical_recall"]),
                    fontsize=7, xytext=off, textcoords="offset points", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="#52606d", shrinkA=0, shrinkB=3))
ax.set_xlabel("Mean GPU energy per frame (J), measured costs, test sequences")
ax.set_ylabel("Critical-object recall (%), test sequences"); ax.legend(fontsize=7, frameon=False, loc="lower right")
lo = 100 * min(s.critical_recall.min(), 0.8); ax.set_ylim(max(lo - 1, 0), 100 * s.critical_recall.max() + 1)
fig.tight_layout(); fig.savefig(F / "policy_pareto.pdf"); plt.close(fig)

# trace figure: actions over time for one held-out sequence
tr = np.load(MAIN["dir"] / "traces_actions.npz")
seq_pick = "0004"  # held-out sequence with mixed scene content; also used in E05
num("TraceSeq", seq_pick, "{}")
fig, axs = plt.subplots(4, 1, figsize=(9, 3.8), sharex=True)
for ax, p in zip(axs, ["per-frame adaptive", "temporal heuristic", "MDP (value iteration)", "oracle (non-deployable)"]):
    a = tr[f"{p}|{seq_pick}"]; ax.step(np.arange(len(a)), a, where="post", color=POL_COL[p], lw=0.8)
    ax.set_yticks(range(5)); ax.set_yticklabels(["skip", "n", "s", "m", "l"], fontsize=6.5); ax.set_ylim(-0.4, 4.4)
    ax.set_ylabel(p.replace(" (value iteration)", "").replace(" (non-deployable)", "").replace(" adaptive", "").replace(" heuristic", "\nheuristic"), fontsize=7, rotation=0, ha="right", va="center")
    ax.grid(alpha=0.2)
axs[-1].set_xlabel(f"Frame (sequence {seq_pick}, 10 Hz)")
fig.tight_layout(); fig.savefig(F / "policy_traces.pdf"); plt.close(fig)

# MDP policy heatmap (fold 0)
pi = np.load(MAIN["dir"] / "mdp_policy_fold0.npy"); cnt = np.load(MAIN["dir"] / "mdp_counts_fold0.npy")
fig, ax = plt.subplots(figsize=(6.4, 2.6))
M = pi.reshape(8, 5).T  # rows a_prev, cols obs(bin,crit)
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=4, aspect="auto")
labs = [f"{b}{',cue' if c else ''}" for b in ["0", "1-2", "3-5", "6+"] for c in (0, 1)]
ax.set_xticks(range(8)); ax.set_xticklabels(labs, fontsize=7); ax.set_yticks(range(5)); ax.set_yticklabels(["skip", "n", "s", "m", "l"], fontsize=7)
ax.set_xlabel("Observation: #detections (conf$\\geq$0.25), critical cue"); ax.set_ylabel("Previous action"); ax.grid(False)
for i in range(5):
    for j in range(8):
        sidx = j * 5 + i
        ax.text(j, i, ["skip", "n", "s", "m", "l"][M[i, j]] if cnt[sidx].sum() > 0 else "--", ha="center", va="center", fontsize=7,
                color="white" if M[i, j] >= 3 else "black")
fig.tight_layout(); fig.savefig(F / "mdp_policy.pdf"); plt.close(fig)

# cross-family / precision table
rows = []
for name in ["E04_v11_fp16", "E04_v8_fp16", "E04_v5u_fp16", "E04_v11_fp32", "E04_v11_trtint8", "E04_v11_trtfp16"]:
    res = e04(name)
    if res is None:
        continue
    ss = res["summary"].set_index("policy"); bb = res["boot"].set_index("policy")
    fam, prec = name.split("_")[1:]
    for p in ["fixed-l", "fixed-m", "per-frame adaptive", "temporal heuristic", "MDP (value iteration)", "oracle (non-deployable)"]:
        rows.append(dict(cfg=f"{FAM_NAME[fam]} {PREC_NAME[prec]}", policy=p, e=ss.loc[p, "energy_j_per_frame"], sav=bb.loc[p, "savings_pct"],
                         lo=bb.loc[p, "savings_ci_lo"], hi=bb.loc[p, "savings_ci_hi"], cr=ss.loc[p, "critical_recall"], dcr=bb.loc[p, "d_crit_recall_pp"],
                         dlo=bb.loc[p, "d_crit_ci_lo"], dhi=bb.loc[p, "d_crit_ci_hi"], mAP=ss.loc[p, "mAP50"], sw=ss.loc[p, "switches_per_100f"]))
        k = FKEY[fam] + PKEY[prec] + PSHORT[p]
        num("XSav" + k, bb.loc[p, "savings_pct"], "{:.1f}"); num("XdCR" + k, bb.loc[p, "d_crit_recall_pp"], "{:+.2f}")
X = pd.DataFrame(rows); X.to_csv(G / "e04_cross.csv", index=False)
L = [r"\begin{tabular}{@{}llrrrrr@{}}", r"\toprule", r"Detectors & Policy & J/frame & Savings vs $l$ \% [95\% CI] & Crit.\ rec. & $\Delta$CR pp [95\% CI] & mAP\textsubscript{50} \\", r"\midrule"]
for cfg, d in X.groupby("cfg", sort=False):
    first = True
    for _, r in d.iterrows():
        pn = r.policy.replace(" (value iteration)", "").replace("oracle (non-deployable)", "oracle$^\\dagger$")
        sv_ = "0 (ref.)" if r.policy == "fixed-l" else f"{r.sav:.1f} [{r.lo:.1f}, {r.hi:.1f}]"
        dc = "ref." if r.policy == "fixed-l" else f"{r.dcr:+.2f} [{r.dlo:+.2f}, {r.dhi:+.2f}]"
        L.append(f"{cfg if first else ''} & {pn} & {r.e:.3f} & {sv_} & {r.cr:.4f} & {dc} & {r.mAP:.3f} \\\\"); first = False
    L.append(r"\addlinespace[2pt]")
L += [r"\bottomrule", r"\end{tabular}"]
(G / "e04_cross_table.tex").write_text("\n".join(L))

# ------------------------------------------------------------------ E05 online
e05 = R / "E05_online" / "runs.jsonl"
if e05.exists():
    o = pd.read_json(e05, lines=True)
    o.to_csv(G / "e05_runs.csv", index=False)
    agg = o.groupby(["mode", "policy"]).apply(lambda d: pd.Series(dict(frames=d.frames.sum(), E=d.gpu_energy_j.sum() / d.frames.sum(),
          lat=np.average(d.lat_mean_ms, weights=d.frames), p95=d.lat_p95_ms.max(), ovh=np.average(d.sched_overhead_mean_ms, weights=d.frames),
          sw=100 * d.switches.sum() / d.frames.sum(), crit=np.average(d.critical_recall, weights=d.n_critical), W=np.average(d.mean_w, weights=d.wall_s)))).reset_index()
    agg.to_csv(G / "e05_agg.csv", index=False)
    L = [r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule", r"Mode & Policy & Frames & J/frame & Savings vs $l$ (\%) & Mean W & ms mean & Sched.\ ovh.\ (ms) & Crit.\ rec. \\", r"\midrule"]
    for mode in ["unpaced", "paced"]:
        d = agg[agg["mode"] == mode]
        if not len(d):
            continue
        ref = float(d[d.policy == "fixed-l"].E.iloc[0])
        for _, r in d.iterrows():
            L.append(f"{mode} & {r.policy.replace(' (value iteration)', '')} & {int(r.frames)} & {r.E:.3f} & {100 * (1 - r.E / ref):.1f} & {r.W:.1f} & {r.lat:.1f} & {r.ovh:.3f} & {r.crit:.4f} \\\\")
            k = PKEY[mode] + PSHORT[r.policy]
            num("OnSav" + k, 100 * (1 - r.E / ref), "{:.1f}"); num("OnE" + k, r.E, "{:.3f}"); num("OnW" + k, r.W, "{:.1f}")
            num("OnOvh" + k, r.ovh, "{:.3f}"); num("OnLat" + k, r.lat, "{:.1f}"); num("OnCR" + k, 100 * r.crit, "{:.1f}")
        L.append(r"\addlinespace[2pt]")
    L += [r"\bottomrule", r"\end{tabular}"]
    (G / "e05_table.tex").write_text("\n".join(L))
    num("OnSeqs", ", ".join(sorted(o.seq.astype(str).str.zfill(4).unique())), "{}")
    num("OnFrames", int(o[(o.policy == "fixed-l") & (o["mode"] == o["mode"].iloc[0])].frames.sum()), "{:d}")
    # trace-vs-online agreement of actions
    agree = []
    trz = np.load(MAIN["dir"] / "traces_actions.npz")
    for f in sorted((R / "E05_online").glob("actions_*_unpaced_*.npy")):
        parts = f.stem.split("_"); sid = parts[1]; pname = "_".join(parts[3:]).replace("_", " ")
        key = f"{pname}|{sid}"
        if key in trz and not pname.startswith("fixed"):
            a_on = np.load(f); a_tr = trz[key]; agree.append((a_on == a_tr).mean())
    if agree:
        num("ActAgreePct", 100 * np.mean(agree), "{:.1f}")
    # predicted (trace) vs measured savings, unpaced
    pred = {}
    for p in ["MDP (value iteration)", "temporal heuristic", "fixed-n"]:
        d = o[(o["mode"] == "unpaced") & (o.policy == p)]
        if len(d):
            Ep = 0; N = 0
            for _, r in d.iterrows():
                a = np.load(R / "E05_online" / f"actions_{str(r.seq).zfill(4)}_unpaced_{p.replace(' ', '_')}.npy")
                Ep += np.asarray(MAIN["meta"]["energy_j"])[a].sum(); N += len(a)
            pred[p] = Ep / N
    dl = o[(o["mode"] == "unpaced") & (o.policy == "fixed-l")]
    if len(dl) and "MDP (value iteration)" in pred:
        num("PredEMDP", pred["MDP (value iteration)"], "{:.3f}")
        num("PredSavMDP", 100 * (1 - pred["MDP (value iteration)"] / MAIN["meta"]["energy_j"][4]), "{:.1f}")

# ------------------------------------------------------------------ E06 thermal
for th in sorted(R.glob("E06_thermal_*")):
    mt = json.loads((th / "meta.json").read_text()); bk = pd.DataFrame(json.loads((th / "buckets.json").read_text()))
    k = letters(mt["model"])
    num("ThIdleW" + k, mt["idle_w"], "{:.1f}"); num("ThMaxT" + k, mt["max_temp_c"], "{:.0f}"); num("ThMeanW" + k, mt["mean_w"], "{:.1f}")
    num("ThFPSFirst" + k, bk.fps.iloc[:3].mean(), "{:.0f}"); num("ThFPSLast" + k, bk.fps.iloc[-3:].mean(), "{:.0f}")
    num("ThJFirst" + k, bk.j_per_frame.iloc[:3].mean(), "{:.3f}"); num("ThJLast" + k, bk.j_per_frame.iloc[-3:].mean(), "{:.3f}")
    num("ThMin" + k, mt["minutes"], "{:.0f}")
    smp = np.load(th / "samples.npy")
    fig, ax = plt.subplots(1, 3, figsize=(9, 2.6))
    t0 = smp[0, 0]
    ax[0].plot((smp[:, 0] - t0) / 60, smp[:, 2], color="#dc2626", lw=0.8); ax[0].set_ylabel("GPU temp (°C)")
    ax[1].plot((smp[:, 0] - t0) / 60, smp[:, 1], color="#2563eb", lw=0.5); ax[1].set_ylabel("Power (W)")
    ax2 = ax[1].twinx(); ax2.plot((smp[:, 0] - t0) / 60, smp[:, 3], color="#9aa5b1", lw=0.5); ax2.set_ylabel("SM clock (MHz)", color="#52606d")
    ax[2].plot(bk.t_s / 60, bk.fps, color="#059669"); ax[2].set_ylabel("Throughput (FPS)")
    for a in ax:
        a.set_xlabel("Minutes")
    fig.suptitle(f"Sustained {mt['model']} {mt['precision'].upper()} (RTX 4050 Laptop GPU, NVML)", fontsize=9)
    fig.tight_layout(); fig.savefig(F / f"thermal_{mt['model']}.pdf"); plt.close(fig)

# ------------------------------------------------------------------ misc
ntests = subprocess.run([".venv/bin/python", "-m", "pytest", "tests", "-q"], capture_output=True, text=True).stdout
m = re.search(r"(\d+) passed", ntests); num("NTests", int(m.group(1)) if m else 0, "{:d}")
REG = Path("research_state/EXPERIMENT_REGISTRY.csv")  # local-only experiment registry; the table is skipped when absent
reg = pd.read_csv(REG) if REG.exists() else None
L = [r"{\scriptsize\begin{longtable}{@{}p{0.09\linewidth}p{0.47\linewidth}p{0.25\linewidth}p{0.13\linewidth}@{}}", r"\toprule",
     r"ID & Description (abridged; full text in research\_state/EXPERIMENT\_REGISTRY.csv) & Output & Status \\", r"\midrule\endhead"]


def short(x, n=160):
    x = str(x)
    return x if len(x) <= n else x[:n].rsplit(" ", 1)[0] + " ..."


for _, r in (reg.iterrows() if reg is not None else []):
    esc = lambda x: re.sub(r"([_&%#{}$])", r"\\\1", str(x))
    L.append(f"{esc(r.exp_id)} & {esc(short(r.description))} & \\texttt{{{esc(short(r.raw_output, 90)).replace("/", "/" + chr(92) + "allowbreak{}").replace(chr(92) + "_", chr(92) + "_" + chr(92) + "allowbreak{}")}}} & {esc(short(r.status, 70))} \\\\")
L += [r"\bottomrule", r"\end{longtable}}"]
(G / "registry_table.tex").write_text("\n".join(L))
(G / "numbers.tex").write_text("% AUTO-GENERATED by scripts/make_report_assets.py -- do not edit\n" +
                               "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(NUM.items())) + "\n")
(G / "numbers.json").write_text(json.dumps(NUM, indent=1))
print(len(NUM), "numbers written")
