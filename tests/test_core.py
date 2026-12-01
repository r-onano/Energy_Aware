import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from ea710.kitti_tracking import FrameGT, parse_label_file
from ea710.metrics import average_precision, iou_matrix, match_frame, summarize
from ea710.detectors import Detections
from ea710 import scheduling as sch


def gt(boxes, classes, crit=None, ign=(), ignc=()):
    b = np.asarray(boxes, np.float32).reshape(-1, 4); c = np.asarray(classes, np.int64)
    k = np.asarray(crit if crit is not None else [True] * len(c), bool)
    return FrameGT(b, c, k, np.arange(len(c)), np.ones(len(c), np.float32) * 10,
                   np.asarray(ign, np.float32).reshape(-1, 4), np.asarray(ignc, np.int64))


def test_iou():
    a = np.array([[0, 0, 10, 10]], np.float32); b = np.array([[5, 0, 15, 10], [0, 0, 10, 10]], np.float32)
    np.testing.assert_allclose(iou_matrix(a, b), [[50 / 150, 1.0]], rtol=1e-6)


def test_ap_perfect_and_half():
    assert average_precision(np.array([0.9, 0.8]), np.array([1, 1]), 2) == 1.0
    # one TP then one FP, 2 GT -> recall 0.5 at precision 1
    assert abs(average_precision(np.array([0.9, 0.8]), np.array([1, 0]), 2) - 0.5) < 1e-9


def test_match_class_aware_and_ignore():
    g = gt([[0, 0, 10, 30]], [1], ign=[[100, 100, 200, 200]], ignc=[-1])
    boxes = np.array([[0, 0, 10, 30], [0, 0, 10, 30], [110, 110, 150, 150], [300, 0, 340, 40]], np.float32)
    conf = np.array([0.9, 0.8, 0.7, 0.6], np.float32)
    cls = np.array([0, 1, 1, 1])  # first is the wrong class
    m = match_frame(boxes, conf, cls, g)
    assert list(m.det_state) == [0, 1, -1, 0]
    s = summarize([m])
    assert s["critical_recall"] == 1.0 and s["n_critical"] == 1


def test_one_to_one():
    g = gt([[0, 0, 10, 30]], [0])
    m = match_frame(np.array([[0, 0, 10, 30], [0, 0, 10, 29]], np.float32), np.array([.9, .8], np.float32), np.array([0, 0]), g)
    assert list(m.det_state) == [1, 0]


def test_parse_label(tmp_path):
    p = tmp_path / "0000.txt"
    p.write_text("0 -1 DontCare -1 -1 -10 1 1 50 50 -1000 -1000 -1000 -10 -1 -1 -1\n"
                 "0 0 Car 0 0 0 0 0 100 100 1.5 1.6 4 0 1.5 10 0\n"
                 "0 1 Car 0 0 0 0 0 100 100 1.5 1.6 4 0 1.5 40 0\n"
                 "1 2 Pedestrian 0 0 0 0 0 10 10 1.7 .5 .5 0 1.5 30 0\n")
    d = parse_label_file(p)
    assert len(d[0].boxes) == 2 and list(d[0].critical) == [True, False]   # 10 m critical, 40 m not
    assert len(d[0].ignore_boxes) == 1
    assert len(d[1].boxes) == 0 and len(d[1].ignore_boxes) == 1             # 10 px tall -> ignore


def _toy_trace(T=30):
    # one person GT per frame; models n misses it, s/m/l detect it
    gts = [gt([[0, 0, 20, 60]], [1]) for _ in range(T)]
    hit = Detections(np.array([[0, 0, 20, 60]], np.float32), np.array([0.9], np.float32), np.array([1]))
    dets = [[Detections.empty() for _ in range(T)]] + [[hit for _ in range(T)] for _ in range(3)]
    return sch.SeqTrace("toy", dets, gts)


COSTS = sch.Costs(np.array([0.01, 0.1, 0.2, 0.4, 0.8]), np.array([1, 5, 6, 9, 14.]), np.array([1, 6, 7, 10, 15.]))


def test_simulator_fixed_and_switching():
    tr = _toy_trace()
    r = sch.simulate(sch.FixedPolicy(sch.L), tr, COSTS)
    assert abs(r.energy_j - 0.8 * 30) < 1e-9 and r.n_switches == 0
    assert summarize(r.matches)["critical_recall"] == 1.0
    r = sch.simulate(sch.FixedPolicy(sch.N), tr, COSTS)
    assert summarize(r.matches)["critical_recall"] == 0.0


def test_no_consecutive_skip():
    tr = _toy_trace()
    r = sch.simulate(sch.FixedPolicy(sch.SKIP), tr, COSTS)
    assert not np.any((r.actions[1:] == sch.SKIP) & (r.actions[:-1] == sch.SKIP))
    assert r.actions[0] == sch.L


def test_mdp_prefers_cheapest_safe_model():
    tr = _toy_trace(60)
    model = sch.estimate_mdp([tr])
    # small energy weight: avoid misses -> never choose n; skip (stale, still correct here) and s are cheap
    pi, V, Q, it = sch.solve_mdp(model, COSTS, w_energy=1.0)
    r = sch.simulate(sch.MDPPolicy(pi), tr, COSTS)
    assert summarize(r.matches)["critical_recall"] == 1.0
    assert r.energy_j < 0.8 * 60
    # huge energy weight -> drops to cheap actions and misses
    pi2, *_ = sch.solve_mdp(model, COSTS, w_energy=1e4)
    r2 = sch.simulate(sch.MDPPolicy(pi2), tr, COSTS)
    assert r2.energy_j <= r.energy_j


def test_oracle_matches_heavy_recall():
    tr = _toy_trace()
    r = sch.simulate(sch.OraclePolicy(COSTS), tr, COSTS)
    assert summarize(r.matches)["critical_recall"] == 1.0
    assert r.energy_j < 0.8 * 30
