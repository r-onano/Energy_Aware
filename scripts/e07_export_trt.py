"""E07a: export TensorRT engines (FP16, INT8) for the YOLO11 family at the KITTI letterbox shape 224x640.
INT8 calibration uses COCO128 (Ultralytics coco128.yaml, 128 images), which is disjoint from all KITTI evaluation data.
Usage: .venv/bin/python scripts/e07_export_trt.py
"""
import json, shutil, sys, time
from pathlib import Path
from ultralytics import YOLO
out = Path("models/engines"); out.mkdir(parents=True, exist_ok=True)
log = open("results/E07_trt_export.jsonl", "a")
for name in ["yolo11n", "yolo11s", "yolo11m", "yolo11l"]:
    for prec in ["fp16", "int8"]:
        dst = out / f"{name}_{prec}_224x640.engine"
        if dst.exists():
            continue
        work = out / f"work_{name}_{prec}"; work.mkdir(exist_ok=True)
        shutil.copy(f"models/weights/{name}.pt", work / f"{name}.pt")
        t0 = time.time()
        kw = dict(format="engine", imgsz=[224, 640], device=0, verbose=False, workspace=4)
        kw.update(half=True) if prec == "fp16" else kw.update(int8=True, data="coco128.yaml", fraction=1.0)
        try:
            p = YOLO(str(work / f"{name}.pt")).export(**kw)
            shutil.move(p, dst); rec = dict(model=name, precision=prec, engine=str(dst), sec=time.time() - t0, ok=True)
        except Exception as e:
            rec = dict(model=name, precision=prec, ok=False, error=repr(e)[:500], sec=time.time() - t0)
        rec["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
