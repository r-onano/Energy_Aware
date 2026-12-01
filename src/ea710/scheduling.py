"""Scheduling policies, MDP formulation and trace-driven simulator.

Actions: 0=skip (reuse the previous frame's detections), 1..4 = detector sizes n, s, m, l of
one YOLO family. At most one consecutive skip, so stale detections are at most one frame
(100 ms at KITTI's 10 Hz) old.

Causality: a decision for frame t uses only (i) the detections the system itself produced for
frame t-1 and (ii) for the per-frame adaptive policy, image statistics of frame t (computed
before detection). Ground truth is used only to compute costs or labels on training sequences
and to score outputs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence as Seq, Tuple

import numpy as np

from .detectors import Detections
from .kitti_tracking import FrameGT
from .metrics import FrameMatch, frame_critical_missed, match_frame

ACTIONS = ["skip", "n", "s", "m", "l"]
SKIP, N, S, M, L = range(5)
OBS_CONF = 0.25          # confidence used to form observations (same as operating threshold)
NEAR_BOX_HEIGHT = 60.0   # px; a vehicle box this tall is ~<=18 m away for KITTI (f~721 px, h~1.5 m)
NDET_BINS = (0, 1, 3, 6)  # bins: 0 | 1-2 | 3-5 | 6+


# --------------------------------------------------------------------------- observations
def observe(det: Detections) -> Tuple[int, int, int]:
    """(n_confident, person_present, near_vehicle) from the system's own detections."""
    k = det.conf >= OBS_CONF
    cls = det.cls[k]; b = det.boxes[k]
    person = int((cls == 1).any())
    near = int(((cls == 0) & ((b[:, 3] - b[:, 1]) >= NEAR_BOX_HEIGHT)).any()) if len(b) else 0
    return int(k.sum()), person, near


def ndet_bin(n: int) -> int:
    return int(np.searchsorted(NDET_BINS, n, side="right") - 1)


N_OBS_STATES = len(NDET_BINS) * 2
N_STATES = N_OBS_STATES * len(ACTIONS)


def obs_index(o: Tuple[int, int, int]) -> int:
    crit = int(o[1] or o[2])
    return ndet_bin(o[0]) * 2 + crit


def state_index(o: Tuple[int, int, int], a_prev: int) -> int:
    return obs_index(o) * len(ACTIONS) + a_prev


def state_crit(s: int) -> int:
    return (s // len(ACTIONS)) % 2


def allowed_actions(a_prev: int) -> List[int]:
    return [N, S, M, L] if a_prev == SKIP else [SKIP, N, S, M, L]


# --------------------------------------------------------------------------- trace data
@dataclass
class SeqTrace:
    """Cached detector outputs for one sequence and one family. dets[a-1][t] for a in 1..4."""
    seq_id: str
    dets: List[List[Detections]]
    gts: List[FrameGT]
    img_feats: Optional[np.ndarray] = None  # (T,F) causal image features of frame t
    _fresh: Optional[List[List[FrameMatch]]] = field(default=None, repr=False)
    _stale: Optional[List[List[Optional[FrameMatch]]]] = field(default=None, repr=False)

    @property
    def T(self) -> int:
        return len(self.gts)

    def prepare(self):
        """Precompute matches of fresh (det_m(t) vs gt_t) and stale (det_m(t-1) vs gt_t) outputs."""
        if self._fresh is not None:
            return
        self._fresh = [[match_frame(d.boxes, d.conf, d.cls, g) for d, g in zip(self.dets[m], self.gts)]
                       for m in range(4)]
        self._stale = [[None] + [match_frame(self.dets[m][t - 1].boxes, self.dets[m][t - 1].conf,
                                             self.dets[m][t - 1].cls, self.gts[t]) for t in range(1, self.T)]
                       for m in range(4)]
        self.obs = [[observe(d) for d in self.dets[m]] for m in range(4)]
        self.miss_fresh = np.array([[frame_critical_missed(x) for x in self._fresh[m]] for m in range(4)])
        self.miss_stale = np.array([[0] + [frame_critical_missed(x) for x in self._stale[m][1:]] for m in range(4)])

    def match(self, model: int, t: int, stale: bool) -> FrameMatch:
        return self._stale[model][t] if stale else self._fresh[model][t]


@dataclass
class Costs:
    energy_j: np.ndarray       # (5,) GPU energy per frame per action (skip = scheduler only)
    latency_ms: np.ndarray     # (5,) mean latency per action
    latency_p95_ms: np.ndarray  # (5,)


# --------------------------------------------------------------------------- policies
class Policy:
    name = "policy"

    def reset(self):
        pass

    def act(self, t: int, a_prev: int, last_obs: Optional[Tuple[int, int, int]], trace: SeqTrace) -> int:
        raise NotImplementedError


class FixedPolicy(Policy):
    def __init__(self, a: int):
        self.a = a; self.name = f"fixed-{ACTIONS[a]}"

    def act(self, t, a_prev, last_obs, trace):
        return self.a


class TemporalHeuristic(Policy):
    """Rule on previous-frame detections with hysteresis: upgrade immediately, downgrade only after
    `dwell` consecutive frames recommend a lower level. Optional skip when the previous frame was empty."""

    def __init__(self, crit_level=L, busy_level=M, some_level=S, empty_level=N, dwell=3, busy_n=3,
                 allow_skip=False):
        self.p = dict(crit=crit_level, busy=busy_level, some=some_level, empty=empty_level)
        self.dwell, self.busy_n, self.allow_skip = dwell, busy_n, allow_skip
        self.name = (f"temporal-heur(c={ACTIONS[crit_level]},b={ACTIONS[busy_level]},s={ACTIONS[some_level]},"
                     f"e={ACTIONS[empty_level]},dwell={dwell},skip={int(allow_skip)})")

    def reset(self):
        self.cur = L; self.lower_count = 0

    def recommend(self, o):
        if o is None:
            return L
        n, person, near = o
        if person or near:
            return self.p["crit"]
        if n >= self.busy_n:
            return self.p["busy"]
        if n >= 1:
            return self.p["some"]
        return self.p["empty"]

    def act(self, t, a_prev, last_obs, trace):
        r = self.recommend(last_obs)
        if r >= self.cur:
            self.cur = r; self.lower_count = 0
        else:
            self.lower_count += 1
            if self.lower_count > self.dwell:
                self.cur = r; self.lower_count = 0
        if self.allow_skip and a_prev != SKIP and last_obs is not None and last_obs[0] == 0 and self.cur <= self.p["empty"]:
            return SKIP
        return self.cur


class PerFrameAdaptive(Policy):
    """Causal re-implementation of the Fall 2025 per-frame scheduler: a classifier on image
    statistics of the current frame predicts the probability that the light model misses a critical
    object. The probability is mapped to n/s/m/l by thresholds. No temporal memory."""

    def __init__(self, clf, thresholds: Tuple[float, float, float], tag="", prob_cache: Optional[Dict[str, np.ndarray]] = None):
        self.clf = clf; self.th = thresholds
        self.name = f"per-frame-adaptive{tag}(th={tuple(round(x, 3) for x in thresholds)})"
        self._cache: Dict[str, np.ndarray] = prob_cache if prob_cache is not None else {}

    def probs(self, trace: SeqTrace) -> np.ndarray:
        if trace.seq_id not in self._cache:
            self._cache[trace.seq_id] = self.clf.predict_proba(trace.img_feats)[:, 1]
        return self._cache[trace.seq_id]

    def act(self, t, a_prev, last_obs, trace):
        p = self.probs(trace)[t]
        if p < self.th[0]:
            return N
        if p < self.th[1]:
            return S
        if p < self.th[2]:
            return M
        return L


class MDPPolicy(Policy):
    def __init__(self, pi: np.ndarray, tag: str = ""):
        self.pi = pi; self.name = f"mdp{tag}"

    def act(self, t, a_prev, last_obs, trace):
        if last_obs is None:
            return L
        return int(self.pi[state_index(last_obs, a_prev)])


class OraclePolicy(Policy):
    """Non-deployable reference: uses ground truth of frame t to pick the cheapest action whose
    output misses no more critical objects than fixed-l at that frame."""
    name = "oracle"

    def __init__(self, costs: Costs):
        self.c = costs

    def act(self, t, a_prev, last_obs, trace):
        target = trace.miss_fresh[3][t]
        cands = []
        if a_prev != SKIP and t > 0 and self.last_model is not None and trace.miss_stale[self.last_model][t] <= target:
            cands.append(SKIP)
        cands += [a for a in (N, S, M, L) if trace.miss_fresh[a - 1][t] <= target]
        a = min(cands, key=lambda x: self.c.energy_j[x])
        return a

    def reset(self):
        self.last_model = None


# --------------------------------------------------------------------------- simulator
@dataclass
class RunResult:
    seq_id: str
    actions: np.ndarray
    matches: List[FrameMatch]
    energy_j: float
    latency_ms: np.ndarray
    n_switches: int


def simulate(policy: Policy, trace: SeqTrace, costs: Costs) -> RunResult:
    trace.prepare()
    policy.reset()
    a_prev = L; last_model = None; last_obs = None
    acts = np.zeros(trace.T, np.int64); matches = []; lat = np.zeros(trace.T); E = 0.0; sw = 0
    for t in range(trace.T):
        if isinstance(policy, OraclePolicy):
            policy.last_model = last_model
        a = policy.act(t, a_prev, last_obs, trace)
        if a == SKIP and (a_prev == SKIP or last_model is None):
            a = L  # constraint: no consecutive skips, no skip on the first frame
        if a == SKIP:
            m = trace.match(last_model, t, stale=True)
            obs = trace.obs[last_model][t - 1]
        else:
            mi = a - 1
            m = trace.match(mi, t, stale=False)
            obs = trace.obs[mi][t]
            if last_model is not None and mi != last_model:
                sw += 1
            last_model = mi
        acts[t] = a; matches.append(m); lat[t] = costs.latency_ms[a]; E += costs.energy_j[a]
        a_prev = a; last_obs = obs
    return RunResult(trace.seq_id, acts, matches, E, lat, sw)


# --------------------------------------------------------------------------- MDP
@dataclass
class MDPModel:
    P: np.ndarray       # (S, A, S) transition probabilities
    miss: np.ndarray    # (S, A) expected critical misses
    count: np.ndarray   # (S, A) visit counts


def estimate_mdp(traces: Seq[SeqTrace]) -> MDPModel:
    """Empirical model from cached training traces. Every (a_prev, a) combination is enumerated
    at every frame, which is possible because every detector's output is cached for every frame.
    For a_prev=skip, the model behind the stale detections is enumerated uniformly."""
    S_, A_ = N_STATES, len(ACTIONS)
    C = np.zeros((S_, A_, S_)); miss = np.zeros((S_, A_)); cnt = np.zeros((S_, A_))
    for tr in traces:
        tr.prepare()
        for t in range(2, tr.T):
            for mp in range(4):  # a_prev = model mp ran at t-1
                s = state_index(tr.obs[mp][t - 1], mp + 1)
                for a in allowed_actions(mp + 1):
                    if a == SKIP:
                        s2 = state_index(tr.obs[mp][t - 1], SKIP); ms = tr.miss_stale[mp][t]
                    else:
                        s2 = state_index(tr.obs[a - 1][t], a); ms = tr.miss_fresh[a - 1][t]
                    C[s, a, s2] += 1; miss[s, a] += ms; cnt[s, a] += 1
                # a_prev = skip at t-1, output then was det_mp(t-2)
                s = state_index(tr.obs[mp][t - 2], SKIP)
                for a in allowed_actions(SKIP):
                    s2 = state_index(tr.obs[a - 1][t], a)
                    C[s, a, s2] += 1; miss[s, a] += tr.miss_fresh[a - 1][t]; cnt[s, a] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        P = np.where(cnt[..., None] > 0, C / np.maximum(cnt[..., None], 1), 0.0)
        mm = np.where(cnt > 0, miss / np.maximum(cnt, 1), 0.0)
    return MDPModel(P, mm, cnt)


def solve_mdp(model: MDPModel, costs: Costs, w_energy: float, w_switch: float = 0.0, gamma: float = 0.95,
              safety_floor: bool = False, min_count: int = 5, tol: float = 1e-8, max_iter: int = 5000):
    """Value iteration on cost c(s,a) = w_energy*E[a] + E[missed critical | s,a] + w_switch*1[switch].
    Unvisited (s,a) pairs (count < min_count) are disallowed; fixed-l is always allowed."""
    S_, A_ = N_STATES, len(ACTIONS)
    c = np.full((S_, A_), np.inf)
    for s in range(S_):
        a_prev = s % A_
        for a in allowed_actions(a_prev):
            if model.count[s, a] < min_count and a != L:
                continue
            if safety_floor and state_crit(s) and a in (SKIP, N):
                continue
            switch = float(a != SKIP and a_prev not in (SKIP, a))
            c[s, a] = w_energy * costs.energy_j[a] + model.miss[s, a] + w_switch * switch
    V = np.zeros(S_)
    for it in range(max_iter):
        Q = c + gamma * np.einsum("sat,t->sa", model.P, V)
        # unvisited L: self-consistent fallback (treat as staying in place)
        Vn = Q.min(1)
        if np.max(np.abs(Vn - V)) < tol:
            V = Vn; break
        V = Vn
    pi = Q.argmin(1)
    return pi, V, Q, it
