"""Causal image features for the per-frame adaptive scheduler.

These reuse the image-only feature functions of the Fall 2025 prototype
(src/data_processing/feature_extraction.py: lighting, motion, structural). The five
annotation-derived features (object_count, object_density, pedestrian/vehicle/cyclist counts)
are deliberately excluded because they read ground truth (AUDIT F3). On KITTI tracking the
motion feature is meaningful, since consecutive frames are consecutive in time (AUDIT F6 fixed).
"""
from __future__ import annotations

import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data_processing"))
from feature_extraction import FeatureExtractor  # noqa: E402  (historical module, unmodified)

FEATURE_NAMES = ["brightness_mean", "brightness_std", "contrast", "motion_score",
                 "edge_density", "spatial_entropy", "color_variance"]
_FE = FeatureExtractor()


def image_features(img_bgr: np.ndarray, prev_bgr: np.ndarray | None) -> list:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    f = {}
    f.update(_FE._extract_lighting_features(rgb))
    if prev_bgr is not None:
        f.update(_FE._extract_motion_features(rgb, cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2RGB)))
    else:
        f["motion_score"] = 0.0
    f.update(_FE._extract_structural_features(rgb))
    return [float(f[k]) for k in FEATURE_NAMES]
