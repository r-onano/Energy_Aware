"""GPU energy measurement via NVML (replaces the constant energy table of the Fall 2025
prototype, AUDIT F2).

Two independent mechanisms:
1. The NVML total-energy counter (nvmlDeviceGetTotalEnergyConsumption, millijoules since driver
   load; Volta+). It is the primary measurement and needs no numerical integration.
2. A background thread that polls instantaneous power (nvmlDeviceGetPowerUsage, mW) and
   integrates it with the trapezoidal rule over timestamps. It is a cross-check and gives the
   time series used for peak power, temperature and clocks.

All values are GPU-board energy reported by the NVIDIA driver for the discrete GPU. They are
not whole-system and not Jetson energy.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

try:
    import pynvml
except ImportError:  # pragma: no cover
    pynvml = None

# Samples above this are rejected as sensor glitches (observed: a single 590 W reading on
# wake-up from P8 on a 55 W-capped laptop GPU).
MAX_PLAUSIBLE_W = 150.0


@dataclass
class EnergyReading:
    wall_s: float
    counter_j: Optional[float]
    integrated_j: Optional[float]
    mean_w: Optional[float]
    peak_w: Optional[float]
    mean_temp_c: Optional[float]
    max_temp_c: Optional[float]
    mean_sm_clock_mhz: Optional[float]
    mean_util: Optional[float]
    n_samples: int
    n_rejected: int
    samples: List[tuple] = field(default_factory=list, repr=False)


class GPUEnergyMeter:
    def __init__(self, index: int = 0, poll_interval_s: float = 0.01, keep_samples: bool = False):
        if pynvml is None:
            raise RuntimeError("pynvml not installed")
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.name = pynvml.nvmlDeviceGetName(self.h)
        self.poll = poll_interval_s
        self.keep = keep_samples
        try:
            pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
            self.has_counter = True
        except pynvml.NVMLError:
            self.has_counter = False
        self._thr = None

    def counter_mj(self) -> Optional[int]:
        return pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h) if self.has_counter else None

    def power_w(self) -> float:
        return pynvml.nvmlDeviceGetPowerUsage(self.h) / 1000.0

    def _loop(self):
        h = self.h
        while not self._stop.is_set():
            t = time.perf_counter()
            try:
                p = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0
                tc = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
                clk = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
                ut = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
                self._s.append((t, p, tc, clk, ut))
            except pynvml.NVMLError:
                pass
            self._stop.wait(self.poll)

    def start(self):
        self._s: List[tuple] = []
        self._stop = threading.Event()
        self._t0 = time.perf_counter()
        self._c0 = self.counter_mj()
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()

    def stop(self) -> EnergyReading:
        c1 = self.counter_mj()
        t1 = time.perf_counter()
        self._stop.set(); self._thr.join()
        s = np.asarray(self._s, dtype=np.float64) if self._s else np.zeros((0, 5))
        ok = s[:, 1] <= MAX_PLAUSIBLE_W if len(s) else np.zeros(0, bool)
        rej = int((~ok).sum()); s = s[ok]
        integ = float(np.trapezoid(s[:, 1], s[:, 0])) if len(s) > 1 else None
        if integ is not None and len(s) > 1:  # extend to the full window at the edge powers
            integ += s[0, 1] * (s[0, 0] - self._t0) + s[-1, 1] * (t1 - s[-1, 0])
        return EnergyReading(
            wall_s=t1 - self._t0,
            counter_j=(c1 - self._c0) / 1000.0 if self.has_counter else None,
            integrated_j=integ,
            mean_w=float(s[:, 1].mean()) if len(s) else None,
            peak_w=float(s[:, 1].max()) if len(s) else None,
            mean_temp_c=float(s[:, 2].mean()) if len(s) else None,
            max_temp_c=float(s[:, 2].max()) if len(s) else None,
            mean_sm_clock_mhz=float(s[:, 3].mean()) if len(s) else None,
            mean_util=float(s[:, 4].mean()) if len(s) else None,
            n_samples=len(s), n_rejected=rej,
            samples=[tuple(r) for r in s] if self.keep else [])

    def idle_power(self, seconds: float = 5.0) -> EnergyReading:
        self.start(); time.sleep(seconds); return self.stop()
