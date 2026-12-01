#!/usr/bin/env bash
# Reproduces every experiment and analysis used in the report, in dependency order.
# Requirements: NVIDIA GPU with NVML, mains power (energy scripts refuse to run on battery), datasets under data/ (see report App. A).
# Each experiment writes to results/<ID>/ and refuses to overwrite an existing directory, except the incremental caches E02 and the
# --cache step of E10, which add per-configuration subdirectories to an existing directory.
set -euo pipefail
P=".venv/bin/python scripts"
mkdir -p results report/generated report/figures   # output folders (report/ itself is not part of the repository)
SEQS=0004,0005,0011,0013,0015
$P/fetch_weights.py                                                            # detector weights + SHA-256 check
$P/e00_nvml_validation.py --out results/E00r_nvml_validation_script          # NVML consistency check
$P/e07_export_trt.py                                                          # TensorRT engines (models/engines/)
$P/e01_profile.py --out results/E01_profile                                   # detector energy/latency
$P/e02_cache_predictions.py --out results/E02_cache --families v11,v8,v5u --precisions fp16
$P/e02_cache_predictions.py --out results/E02_cache --families v11 --precisions fp32,trtfp16,trtint8   # adds configs
$P/e03_accuracy.py --out results/E03_accuracy
for c in "v11 fp16" "v11 fp32" "v11 trtfp16" "v11 trtint8" "v8 fp16" "v5u fp16"; do
  set -- $c; $P/e04_policies.py --family "$1" --precision "$2" --out "results/E04_$1_$2"
done
for s in 1 2 3; do $P/e04_policies.py --family v11 --precision fp16 --seed $s --shuffle-folds --out results/E08b_v11_fp16_shuffled_seed$s; done
$P/e05_online.py --e04 results/E04_v11_fp16 --out results/E05_online --seqs $SEQS
$P/e05b_online_long.py --e04 results/E04_v11_fp16 --out results/E05c_online_long_mains --seqs $SEQS
$P/e15_paced_repeated.py --out results/E15_paced_repeated
$P/e06_thermal.py --out results/E06_thermal_yolo11l
$P/v01_independent_validation.py --out results/V01_validation
$P/v02_selection_sensitivity.py --out results/V02_sensitivity_final
$P/v04_posthoc_safety_stats.py --out results/V04_posthoc_safety_stats
$P/v04b_skip_counterfactual.py --out results/V04b_skip_counterfactual
$P/v05_original_grid_and_checks.py --out results/V05_original_grid_and_checks
$P/e09a_size_proxy.py --out results/E09a_size_proxy
$P/e09b_kitti_strata.py --out results/E09b_kitti_strata
N=results/E10_nuscenes_mini
$P/e10_external_cache.py --dataset nuscenes --root data/nuscenes/v1.0-mini --critical depth20 --out $N --manifest
$P/e10_external_cache.py --out $N --cache                                       # adds $N/cache/
$P/e12_profile_domain.py --e10 $N --out results/E12_profile_nuscenes_mini
$P/e11_transfer.py --target $N --critical depth20 --target-profile results/E12_profile_nuscenes_mini/runs.jsonl \
    --out results/E11_kitti_to_nuscenes_mini
$P/e13_nuscenes_analysis.py --e10 $N --e11 results/E11_kitti_to_nuscenes_mini --out results/E13_nuscenes_analysis
$P/e13b_nuscenes_action_shares.py
$P/e14_bdd100k_images.py --out results/E14_bdd100k_100k_val
$P/fig_architecture.py
for g in report validation external revision; do $P/make_${g}_assets.py; done
$P/v03_final_claim_check.py --out results/V03_check_$(date +%Y%m%d_%H%M%S)        # report numbers vs. raw outputs
