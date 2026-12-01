"""Leakage / causality tests (added in the independent validation, V01).

1. Behavioural causality: deployable policies must produce identical actions when (a) all ground truth is replaced
   and (b) detector outputs / image features of frames > k are replaced (actions for frames <= k unchanged).
   The non-deployable oracle must FAIL check (a), which shows the test has power.
2. MDP estimation: transition counts depend only on the traces passed in (the training sequences).
3. E04 artefacts (skipped when results are absent): folds partition the sequences; each fold's MDP count total equals
   36 * sum over TRAINING sequences of (T-2), i.e. no held-out frame contributed to the transition model.
"""
import json, sys, pathlib
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ea710 import scheduling as sch  # noqa: E402
from ea710.detectors import Detections  # noqa: E402
from ea710.kitti_tracking import FrameGT  # noqa: E402


def _gt(rng, n):
    b = rng.uniform(0, 300, (n, 2)); wh = rng.uniform(20, 80, (n, 2))
    boxes = np.concatenate([b, b + wh], 1).astype(np.float32)
    cls = rng.integers(0, 2, n)
    return FrameGT(boxes, cls, rng.random(n) < 0.5, np.arange(n), rng.uniform(5, 40, n).astype(np.float32),
                   np.zeros((0, 4), np.float32), np.zeros(0, np.int64))


def _det(rng, g, p_keep):
    k = rng.random(len(g.boxes)) < p_keep
    b = g.boxes[k] + rng.normal(0, 2, (k.sum(), 4)).astype(np.float32)
    return Detections(b.astype(np.float32), rng.uniform(0.1, 0.95, k.sum()).astype(np.float32), g.classes[k])


def _trace(seed, T=60):
    rng = np.random.default_rng(seed)
    gts = [_gt(rng, int(rng.integers(0, 7))) for _ in range(T)]
    dets = [[_det(rng, g, p) for g in gts] for p in (0.5, 0.65, 0.8, 0.9)]
    return sch.SeqTrace("x", dets, gts, rng.normal(size=(T, 7)).astype(np.float32))


COSTS = sch.Costs(np.array([0.0, 0.1, 0.18, 0.29, 0.38]), np.array([0, 5, 5.2, 6, 8.2]), np.array([0, 5.6, 6, 7, 9]))


class _Clf:  # deterministic stand-in for the per-frame classifier: a fixed function of image features
    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-X[:, 0])); return np.stack([1 - p, p], 1)


def _deployable():
    model = sch.estimate_mdp([_trace(101), _trace(102)])
    pi, *_ = sch.solve_mdp(model, COSTS, w_energy=0.3, w_switch=0.05, safety_floor=True, min_count=1)
    return [sch.FixedPolicy(sch.M), sch.TemporalHeuristic(allow_skip=True, dwell=2),
            sch.PerFrameAdaptive(_Clf(), (0.3, 0.5, 0.7)), sch.MDPPolicy(pi)]


def _replace_gt(tr, seed):
    rng = np.random.default_rng(seed)
    return sch.SeqTrace(tr.seq_id, tr.dets, [_gt(rng, int(rng.integers(0, 7))) for _ in range(tr.T)], tr.img_feats)


@pytest.mark.parametrize("pidx", range(4))
def test_deployable_policies_ignore_ground_truth(pidx):
    tr = _trace(1)
    pol = _deployable()[pidx]
    a1 = sch.simulate(pol, tr, COSTS).actions
    pol2 = _deployable()[pidx]
    if isinstance(pol2, sch.PerFrameAdaptive):
        pol2._cache = {}
    a2 = sch.simulate(pol2, _replace_gt(tr, 99), COSTS).actions
    assert np.array_equal(a1, a2)


def test_oracle_uses_ground_truth_so_the_check_has_power():
    tr = _trace(1)
    a1 = sch.simulate(sch.OraclePolicy(COSTS), tr, COSTS).actions
    a2 = sch.simulate(sch.OraclePolicy(COSTS), _replace_gt(tr, 99), COSTS).actions
    assert not np.array_equal(a1, a2)


@pytest.mark.parametrize("pidx", range(4))
def test_deployable_policies_do_not_see_the_future(pidx):
    tr = _trace(2); k = 30
    rng = np.random.default_rng(7)
    fut_dets = [[d if t <= k - 1 else _det(rng, tr.gts[t], 0.3) for t, d in enumerate(m)] for m in tr.dets]
    feats = tr.img_feats.copy(); feats[k + 1:] = rng.normal(size=feats[k + 1:].shape)
    tr2 = sch.SeqTrace("y", fut_dets, tr.gts, feats)
    a1 = sch.simulate(_deployable()[pidx], tr, COSTS).actions
    a2 = sch.simulate(_deployable()[pidx], tr2, COSTS).actions
    # action at frame t uses detections of t-1 (and image features of t): frames 0..k must agree
    assert np.array_equal(a1[:k + 1], a2[:k + 1])


def test_mdp_model_depends_only_on_given_traces():
    a, b, c = _trace(11), _trace(12), _trace(13)
    m1 = sch.estimate_mdp([a, b]); m2 = sch.estimate_mdp([a, b])
    m3 = sch.estimate_mdp([a, b, c])
    assert np.array_equal(m1.count, m2.count) and not np.array_equal(m1.count, m3.count)
    assert m1.count.sum() == 36 * ((a.T - 2) + (b.T - 2))


E04 = sorted((ROOT / "results").glob("E04_*"))


@pytest.mark.skipif(not E04, reason="E04 results not present")
@pytest.mark.parametrize("d", E04, ids=lambda p: p.name)
def test_e04_folds_and_mdp_counts_are_train_only(d):
    meta = json.loads((d / "meta.json").read_text()); fo = meta["fold_of"]
    sel = json.loads((d / "selected_params.json").read_text())
    tested = [s for x in sel for s in x["test_seqs"]]
    assert sorted(tested) == sorted(fo) and len(set(tested)) == len(tested)  # each sequence tested exactly once
    labels = ROOT / "data/kitti_tracking/training/label_02"
    if not labels.exists():
        pytest.skip("dataset not present")
    from ea710.kitti_tracking import load_sequences
    T = {s.seq_id: s.n_frames for s in load_sequences(ROOT / "data/kitti_tracking")}
    for f in range(meta["folds"]):
        p = d / f"mdp_counts_fold{f}.npy"
        if not p.exists():
            continue
        assert np.load(p).sum() == 36 * sum(T[s] - 2 for s, ff in fo.items() if ff != f)
