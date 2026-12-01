# Reproducibility

## Environment used for all experiments
| Component | Version |
|---|---|
| OS | Ubuntu 24.04.5 LTS (Linux kernel 7.0) |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU (6 GB, 55 W power limit), laptop with Intel Core i9-13905H |
| NVIDIA driver / NVML | 580.178.04 |
| Python | 3.12.3 |
| PyTorch / CUDA runtime / cuDNN | 2.14.1+cu130 / 13.0 / 9.24 |
| TensorRT | 11.5.0.63 |
| Ultralytics | 8.4.222 |
| NumPy / pandas / SciPy / scikit-learn / OpenCV | 2.5.4 / 3.1.1 / 1.18.1 / 1.9.1 / 5.1.0 |
| nvidia-ml-py | 13.615.71 |

`requirements-lock.txt` pins the complete environment. `requirements.txt` belongs to the preliminary prototype and is not used.

## Setup
```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu130
.venv/bin/python scripts/fetch_weights.py     # downloads the 12 Ultralytics weights and verifies models/weights/SHA256SUMS.txt
.venv/bin/python -m pytest tests -q
```
The tests that need datasets or results are skipped until those are present:
- fresh clone: 25 passed, 3 skipped;
- with data and results: 33 passed, 1 skipped (the Waymo schema test, which needs `pyarrow`).

## Energy measurement
- **What is measured.** GPU-board energy is read from the NVML cumulative energy counter (`src/ea710/energy.py`). It is not whole-system or vehicle-level energy, and not an embedded-platform measurement.
- **Counter behavior.** The counter updates every 100 ms, and polled power lags the load, so measurements use windows of at least 15 s. Counter and integrated power agree to within a few percent on such windows; this is an internal consistency check, not an external calibration.
- **Detector profiles (E01).** 15 s back-to-back windows on 300 random frames after warm-up, three repetitions in randomized order; the median is reported.
- **Closed loop.**
  - Back-to-back runs and 10 Hz camera-rate (paced) runs, with all detectors resident on the GPU.
  - Energy scripts refuse to run on battery power.
  - Paced energy depends on the GPU's idle state between frames, so repeated runs vary by a few percent.

## Experiments
`scripts/reproduce_all.sh` runs everything in dependency order. It needs the datasets, an NVIDIA GPU and many GPU hours. Every
experiment writes to `results/<ID>/` and records its arguments and seeds in `meta.json`. Two exceptions: the E02 cache and the
E10 `--cache` step add per-configuration subdirectories to an existing directory.

| ID | Script | Purpose |
|---|---|---|
| E00r | `e00_nvml_validation.py` | NVML counter vs. integrated power; window length |
| E07 | `e07_export_trt.py` | TensorRT FP16/INT8 engines for YOLO11 (INT8 calibrated on COCO128) |
| E01 | `e01_profile.py` | Energy, latency and power of 12 detectors (FP32/FP16) and TensorRT engines |
| E02, E03 | `e02_cache_predictions.py`, `e03_accuracy.py` | Detector outputs on all KITTI frames; accuracy (class-aware AP50, critical recall) |
| E04, E08b | `e04_policies.py` | Scheduling policies with sequence-grouped CV and cluster bootstrap; random fold assignments |
| E05, E05c, E15 | `e05_online.py`, `e05b_online_long.py`, `e15_paced_repeated.py` | Closed-loop runs with real switching: unpaced and 10 Hz paced |
| E06 | `e06_thermal.py` | Ten-minute sustained-load thermal run |
| E09a, E09b | `e09a_size_proxy.py`, `e09b_kitti_strata.py` | Size-proxy calibration; stratified KITTI robustness |
| E10–E13 | `e10_external_cache.py`, `e12_profile_domain.py`, `e11_transfer.py`, `e13_nuscenes_analysis.py` | nuScenes mini: cache, target-domain energy, transfer, strata |
| E14 | `e14_bdd100k_images.py` | BDD100K validation images: detector recall by condition |
| V01–V05 | `v01_…`, `v02_…`, `v03_…`, `v04_…`, `v04b_…`, `v05_…` | Validation, selection sensitivity, numbers check, post-hoc temporal and criticality analyses, prospective-grid MDP |

### Analysis summaries and verification
- `make_report_assets.py`, `make_validation_assets.py`, `make_external_assets.py` and `make_revision_assets.py` write summary tables and numbers to `report/generated/` and figures to `report/figures/`.
- `v03_final_claim_check.py` then recomputes 50 principal numbers from the raw outputs, through separate code paths, and compares them with those summaries.

## Seeds and determinism
- **Seeds.** 0 unless stated; random fold assignments use 1–3.
- **Folds.** The default folds are a deterministic length-sorted split.
- **Determinism.** Trace-driven results are deterministic given the cached detector outputs. Energy measurements are not, because they depend on GPU state and temperature.

## Not included
These are not part of the repository:
- datasets;
- model weights (downloaded by `fetch_weights.py`);
- TensorRT engines (rebuilt by E07);
- raw results;
- the academic report.
