"""V03: final pre-submission check of the report's principal numbers against raw outputs, through code paths independent of the
asset generators (raw per-sequence / per-run / per-image files -> pooled numbers), compared with the macros actually typeset
(report/generated/*.json). Writes results/V03_final_claim_check/claims.csv. CPU only, no inference.
Usage: .venv/bin/python scripts/v03_final_claim_check.py --out results/V03_final_claim_check
"""
import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); args = ap.parse_args()
R = Path("results"); G = Path("report/generated"); out = Path(args.out); out.mkdir(parents=True, exist_ok=False)
M = {}
for f in ["numbers.json", "validation_numbers.json", "external_numbers.json"]:
    M.update(json.loads((G / f).read_text()))
rows = []


def chk(claim, recomputed, macro, tol, src):
    typeset = M.get(macro) if macro else None
    try:
        tv = float(str(typeset).replace("{,}", "").replace(",", "")) if typeset is not None else None
    except ValueError:
        tv = None
    ok = (tv is not None and abs(tv - recomputed) <= tol)
    rows.append(dict(claim=claim, recomputed=round(float(recomputed), 4), macro=macro, typeset=typeset, tol=tol, ok=ok, source=src))


# KITTI E04 main: pooled from per-sequence rows
ps = pd.read_csv(R / "E04_v11_fp16/per_sequence.csv")
def pooled(p):
    d = ps[ps.policy == p]; e = (d.energy_j_per_frame * d.frames).sum() / d.frames.sum()
    cr = (d.critical_recall * d.n_critical).sum() / d.n_critical.sum(); return e, cr
eL, cL = pooled("fixed-l")
for p, k in [("MDP (value iteration)", "MDP"), ("temporal heuristic", "Heur"), ("per-frame adaptive", "PerFrame"), ("fixed-m", "FixM"), ("MDP without safety floor", "MDPNoFloor")]:
    e, c = pooled(p)
    chk(f"E04 {p} savings %", 100 * (1 - e / eL), f"Sav{k}", 0.051, "E04_v11_fp16/per_sequence.csv")
    chk(f"E04 {p} dCR pp", 100 * (c - cL), f"dCR{k}", 0.006, "E04_v11_fp16/per_sequence.csv")
# E05 paced/unpaced (whole-sequence counters)
e5 = pd.read_json(R / "E05_online/runs.jsonl", lines=True)
for mode, mk in [("paced", "Paced"), ("unpaced", "Unpaced")]:
    d = e5[e5["mode"] == mode]; J = d.groupby("policy").apply(lambda x: x.gpu_energy_j.sum() / x.frames.sum())
    for p, k in [("MDP (value iteration)", "MDP"), ("temporal heuristic", "Heur")]:
        chk(f"E05 {mode} {p} savings %", 100 * (1 - J[p] / J["fixed-l"]), f"OnSav{mk}{k}", 0.051, "E05_online/runs.jsonl")
# E05c (mains): totals over sequences using median J/frame x fixed-l frame counts
b = pd.read_json(R / "E05c_online_long_mains/runs.jsonl", lines=True)
md = b.groupby(["seq", "policy"]).j_per_frame.median().unstack()
T = e5[(e5["mode"] == "unpaced") & (e5.policy == "fixed-l")].assign(seq=lambda x: x.seq.astype(str).str.zfill(4)).set_index("seq").frames
md.index = md.index.astype(str).str.zfill(4)
tot = {p: (md[p] * T.reindex(md.index)).sum() for p in md.columns}
for p, k in [("MDP (value iteration)", "MDP"), ("temporal heuristic", "Heur"), ("fixed-m", "FixM")]:
    chk(f"E05c {p} savings %", 100 * (1 - tot[p] / tot["fixed-l"]), f"XCSav{k}", 0.051, "E05c_online_long_mains/runs.jsonl")
# E01 TensorRT (medians of counter J/frame)
e1 = pd.read_json(R / "E01_profile/runs.jsonl", lines=True); med = e1.groupby(["model", "precision"]).j_per_frame.median()
l16, ltrt, lint8 = med[("yolo11l", "fp16")], med[("yolo11l", "trtfp16")], med[("yolo11l", "trtint8")]
chk("TRT INT8 l vs PT FP16 l saving %", 100 * (1 - lint8 / l16), "TRTIntSaveLElevenPct", 0.51, "E01_profile/runs.jsonl")
chk("Backend (PT FP16 -> TRT FP16) l saving %", 100 * (1 - ltrt / l16), "VQBackendL", 0.51, "E01_profile/runs.jsonl")
chk("INT8 on TRT l saving %", 100 * (1 - lint8 / ltrt), "VQIntOnTRTL", 0.51, "E01_profile/runs.jsonl")
# Holm (recomputed from raw Wilcoxon p-values of the declared family)
pc = pd.read_csv(R / "V01_validation/D_paired_comparisons_effects_holm.csv")
pcol = [c for c in pc.columns if c.lower() in ("p", "p_wilcoxon", "wilcoxon_p")][0]
p = pc[pcol].values; o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
for i, j in enumerate(o):
    run = max(run, min(1, (m - i) * p[j])); adj[j] = run
rows.append(dict(claim="Holm family size", recomputed=m, macro="", typeset="20", tol=0, ok=m == 20, source="V01 D_paired..."))
rows.append(dict(claim="critical-recall tests significant after Holm", recomputed=int(((adj < 0.05) & pc.metric.str.contains("rec")).sum()),
                 macro="", typeset="1", tol=0, ok=int(((adj < 0.05) & pc.metric.str.contains("rec")).sum()) == 1, source="V01 D_paired..."))
# nuScenes zero-shot pooled from per-scene rows
zs = pd.read_csv(R / "E11_kitti_to_nuscenes_mini/zero_shot_per_seq.csv"); S = zs.groupby("policy")[["energy", "frames", "n_crit", "hit"]].sum()
eLn, cLn = S.loc["fixed-l", "energy"] / S.loc["fixed-l", "frames"], S.loc["fixed-l", "hit"] / S.loc["fixed-l", "n_crit"]
for p, k in [("MDP (value iteration)", "MDP"), ("temporal heuristic", "Heur"), ("fixed-m", "FixM"), ("per-frame adaptive", "PerFrame")]:
    chk(f"nuScenes zero-shot {p} savings %", 100 * (1 - S.loc[p, "energy"] / S.loc[p, "frames"] / eLn), f"XNuZS{k}Sav", 0.051, "E11_kitti_to_nuscenes_mini/zero_shot_per_seq.csv")
    chk(f"nuScenes zero-shot {p} dCR pp", 100 * (S.loc[p, "hit"] / S.loc[p, "n_crit"] - cLn), f"XNuZS{k}dCR", 0.006, "E11_kitti_to_nuscenes_mini/zero_shot_per_seq.csv")
chk("nuScenes per-frame classifier AUC", json.loads((R / "E11_kitti_to_nuscenes_mini/meta.json").read_text())["clf_zero_shot_auc"], "XNuAUC", 0.0051, "E11 meta.json")
ad = pd.read_csv(R / "E11_kitti_to_nuscenes_mini/adapted_summary.csv").set_index("policy")
chk("nuScenes adapted MDP savings %", ad.loc["MDP (value iteration)", "savings_pct"], "XNuADMDPSav", 0.051, "E11 adapted_summary.csv")
# BDD100K E14 from per-image hits
im = pd.read_csv(R / "E14_bdd100k_100k_val/images.csv"); h = pd.read_csv(R / "E14_bdd100k_100k_val/per_image_hits.csv.gz")
for st, k, mask in [("all", "All", np.ones(len(im), bool)), ("day", "Day", (im.timeofday == "daytime").values), ("night", "Night", (im.timeofday == "night").values)]:
    for obj, ok, col, ncol in [("person", "P", "per_hit", "n_person"), ("vehicle", "V", "veh_hit", "n_vehicle")]:
        rec = {}
        for mm in "nml":
            hh = h[h.model == f"yolo11{mm}"].set_index("i")[col].reindex(range(len(im))).values
            rec[mm] = 100 * hh[mask].sum() / im[ncol].values[mask].sum()
        chk(f"BDD {st} {obj} recall l %", rec["l"], f"XB{k}{ok}Rl", 0.051, "E14 per_image_hits.csv.gz")
        chk(f"BDD {st} {obj} gap l-m pp", rec["l"] - rec["m"], f"XB{k}{ok}Gapm", 0.006, "E14 per_image_hits.csv.gz")
        if st == "all":
            chk(f"BDD all {obj} gap l-n pp", rec["l"] - rec["n"], f"XB{k}{ok}Gapn", 0.006, "E14 per_image_hits.csv.gz")
ct = pd.read_csv(R / "E14_bdd100k_100k_val/contrasts_holm.csv")
rows.append(dict(claim="BDD pre-stated contrasts significant after Holm", recomputed=int((ct.p_holm < 0.05).sum()), macro="", typeset="0", tol=0,
                 ok=int((ct.p_holm < 0.05).sum()) == 0, source="E14 contrasts_holm.csv"))
pa = json.loads((R / "E13_nuscenes_analysis/proxy_agreement.json").read_text())
chk("nuScenes proxy kappa unscaled", pa["unscaled"]["kappa"], "XNuKappaUnsc", 0.0051, "E13 proxy_agreement.json")
chk("nuScenes proxy kappa rescaled", pa["rescaled"]["kappa"], "XNuKappaResc", 0.0051, "E13 proxy_agreement.json")
cal = json.loads((R / "E09a_size_proxy/calibration.json").read_text())
chk("KITTI proxy kappa", cal["agreement_at_threshold"]["kappa"], "XKappa", 0.0051, "E09a calibration.json")
df = pd.DataFrame(rows); df.to_csv(out / "claims.csv", index=False)
print(df.to_string()); print("ALL OK" if df.ok.all() else f"{(~df.ok).sum()} MISMATCH(ES)")
