# Energy-Aware Perception Scheduling for Autonomous Vehicles

Research implementation for selecting, frame by frame, how much object-detection computation an automated vehicle spends. The
scheduler can run a small, medium or large detector, or reuse the previous output, with the goal of reducing GPU energy while
preserving the detection of safety-relevant objects.

## Motivation and objectives
Object detection runs on every camera frame, although some frames may not require the largest available detector. This project
asks four questions:
- How much GPU energy can causal scheduling of detector size save?
- At what cost in the recall of safety-relevant ("critical") objects?
- How do temporal decision policies compare with per-frame and fixed baselines?
- How much of the saving survives at the real camera rate, and on other datasets?

## What is implemented
- **Measured detector costs.** An NVML energy meter (`src/ea710/energy.py`) and profiling of 12 detectors: YOLOv5u, YOLOv8 and YOLO11 at sizes n/s/m/l, in PyTorch FP32/FP16, plus TensorRT FP16/INT8 engines for YOLO11.
- **Causal, sequence-level evaluation.** Class-aware pooled AP50 and a depth-based critical-object recall on ordered KITTI tracking sequences, with sequence-grouped cross-validation, cluster-bootstrap intervals and Holm-adjusted paired tests.
- **Scheduling policies** (`src/ea710/scheduling.py`):
  - fixed detectors;
  - a per-frame scheduler driven by image statistics;
  - a rule-based temporal heuristic with hysteresis;
  - a Markov decision process (MDP) over the system's own previous detections, solved by value iteration, with an optional cue-triggered minimum-detector constraint;
  - a non-causal ground-truth reference for comparison.
- **Trace-driven simulator and closed-loop runner.** All detectors stay resident on the GPU and switch in real time. Energy is measured back-to-back and at the 10 Hz camera rate.
- **External datasets** (`src/ea710/datasets.py`):
  - policy transfer to nuScenes v1.0-mini;
  - a detector-level robustness study on the BDD100K validation images.

## Principal findings
| Result | Value |
|---|---|
| MDP, active GPU energy vs. always running YOLO11l (trace-driven, KITTI tracking, held-out sequences) | 27.5% (prospectively specified grid); 38.3% (exploratory grid); critical recall −0.4 to −0.5 pp |
| Temporal heuristic, same setting | 33.0% at −0.40 pp |
| Exploratory MDP at the 10 Hz camera rate (measured closed loop, 3 repetitions) | 6.6% GPU-board energy (range 5.3–8.1%) |
| TensorRT INT8 vs. PyTorch FP16, large detector, camera rate | 18.0% less GPU-board energy; MDP scheduling on top adds 0.9% |
| Per-frame complexity predictor (AUC) | 0.55 (held-out KITTI), 0.46 (nuScenes mini) |

**Limitations of these findings:**
- Non-inferiority at a 0.5 pp recall margin was not demonstrated.
- MDP superiority over the simpler heuristic, or over always running the medium model, was not established.
- Most of the estimated active-energy saving does not appear at the camera rate on this GPU, because idle power dominates.

**External datasets:**
- **nuScenes v1.0-mini** (10 scenes, 2 Hz): frozen KITTI policies retained savings at larger recall losses.
- **BDD100K** (10,000 still images; detector level only, no scheduling): recall was substantially lower at night for every detector.

## Repository layout
| Path | Content |
|---|---|
| `src/ea710/` | Dataset adapters, detector wrapper (PyTorch/TensorRT), NVML energy meter, metrics, policies, MDP, trace simulator, policy evaluation |
| `scripts/` | One script per experiment and analysis; `fetch_weights.py`; `reproduce_all.sh` |
| `tests/` | Unit, simulator and leakage tests (`pytest`) |
| `docs/` | [Reproducibility](docs/REPRODUCIBILITY.md) and [dataset preparation](docs/DATASETS.md) |
| `models/weights/SHA256SUMS.txt` | Checksums of the Ultralytics weights (weights are downloaded, not redistributed) |
| `requirements-lock.txt` | Locked environment used for all experiments |
| `src/` (other modules), `configs/`, `requirements.txt` | Code of an earlier course prototype, kept for provenance only. Its assumed energy constants and annotation-derived features are not used by `src/ea710`, except for its image-feature functions, which the per-frame baseline imports. |

## Installation and testing
Hardware and software requirements:
- Linux;
- Python 3.12;
- an NVIDIA GPU with NVML (CUDA 13 build of PyTorch);
- mains power for energy experiments.

```bash
git clone https://github.com/r-onano/Energy_Aware.git && cd Energy_Aware
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu130
.venv/bin/python scripts/fetch_weights.py      # detector weights + SHA-256 verification
.venv/bin/python -m pytest tests -q            # data-dependent tests are skipped until data/ and results/ exist
```

## Reproducing the experiments
1. Obtain the datasets under their licenses and place them as described in [docs/DATASETS.md](docs/DATASETS.md).
2. Run `bash scripts/reproduce_all.sh`. It runs every experiment and analysis in order and needs many GPU hours; energy scripts refuse to run on battery.

The final step recomputes the principal numbers from the raw outputs and checks them. See
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the environment, measurement method and experiment index. Raw results are
not stored in the repository. GPU energy measurements vary from run to run by a few percent.

## Scope and limitations
- **Energy.** All energy values are NVML GPU-board energy on one RTX 4050 Laptop GPU. They are not embedded-platform, whole-system or vehicle-level measurements, and they are not calibrated against an external power meter.
- **Detectors.** All detectors are COCO-pretrained and not fine-tuned.
- **Data coverage.**
  - Temporal scheduling is evaluated on KITTI tracking (21 daytime sequences) and, for transfer only, on nuScenes v1.0-mini.
  - BDD100K is evaluated as independent still images.
  - The Waymo adapter is untested.
- **Safety.** The critical-object metric is a recall proxy, not a measure of collision risk. No automotive safety validation or certification is claimed.

## Relation to the technical report
The CSCI 710 technical report and the accompanying IEEE-format paper are not part of this repository. This repository is a
single-commit public release of the implementation; the development history is archived privately. Concretely:
- **Cited commit.** The report's reproduction appendix cites development commit `aca85faa92f1` on branch `submission-2026-12`,
  which is not in this repository. The code here is the same except for comment wording and two robustness changes:
  `scripts/make_report_assets.py` skips the experiment-registry table when that local file is absent, and
  `scripts/reproduce_all.sh` creates its output folders. To follow the appendix, clone this repository and omit the
  `git checkout submission-2026-12` step.
- **Environment record.** The versions recorded in `logs/environment_2026-12-01.json` are listed in
  [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).
- **Provenance notes.** The historical-provenance notes on the preliminary prototype (`research_state/HISTORICAL_PROVENANCE.md`)
  are not published.

## Attribution
- **Detectors.** Ultralytics YOLO (YOLOv5u, YOLOv8, YOLO11). Weights are downloaded from Ultralytics and subject to its license.
- **Datasets.** KITTI (Geiger et al.), nuScenes (Caesar et al.), BDD100K (Yu et al.) and COCO128 (INT8 calibration), each used under its own terms and not redistributed.
- **NVIDIA software.** NVML and TensorRT.

## Citation
C. Onano, *Energy-Aware Perception Scheduling for Autonomous Vehicles: Hardware Deployment, Multi-Dataset Evaluation, and
Production Optimization*, CSCI 710 Research Project, Department of Computer Science, William & Mary, November 2026.
