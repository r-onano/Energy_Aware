"""Adapter and ontology tests for ea710.datasets (synthetic fixtures in the official file formats; no real external data).
These test code paths only. They are NOT evaluation data."""
import json, sys, pathlib
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ea710 import datasets as D  # noqa: E402
from ea710.metrics import match_frame  # noqa: E402


def test_min_box_height_is_scale_normalised():
    assert abs(D.min_box_height_px(1242) - 25.0) < 1e-9          # KITTI moderate threshold reproduced
    assert abs(D.min_box_height_px(1280) - 25.0 * 1280 / 1242) < 1e-9


def test_size_proxy_threshold_is_calibrated_value_when_available():
    t = D.size_proxy_threshold()
    assert 0.02 < t < 0.08


@pytest.mark.skipif(not (ROOT / "data/kitti_tracking/training/label_02").exists(), reason="KITTI not present")
def test_kitti_adapter_depth20_reproduces_original_gt_exactly():
    from ea710.kitti_tracking import load_sequences
    a = load_sequences(ROOT / "data/kitti_tracking"); b = D.load_kitti(ROOT / "data/kitti_tracking", critical="depth20")
    assert [s.seq_id for s in a] == [s.seq_id for s in b]
    for sa, sb in zip(a[:3], b[:3]):
        for t in range(sa.n_frames):
            ga, gb = sa.gt[t], sb.gt[t]
            assert np.array_equal(ga.boxes, gb.boxes) and np.array_equal(ga.critical, gb.critical)
            assert np.array_equal(ga.ignore_boxes, gb.ignore_boxes)


def _bdd_fixture(tmp):
    root = tmp / "bdd"; lab = root / "labels/box_track_20/val"; lab.mkdir(parents=True)
    frames = []
    for i in range(3):
        frames.append(dict(name=f"vidA-{i + 1:07d}.jpg", videoName="vidA", frameIndex=i,
                           attributes=dict(weather="rainy", timeofday="night", scene="city street"),
                           labels=[dict(id="1", category="car", attributes=dict(crowd=False, occluded=False), box2d=dict(x1=100, y1=100, x2=300, y2=200)),
                                   dict(id="2", category="car", attributes=dict(crowd=False), box2d=dict(x1=500, y1=300, x2=520, y2=310)),   # too small
                                   dict(id="3", category="rider", attributes=dict(crowd=False), box2d=dict(x1=600, y1=300, x2=630, y2=380)),
                                   dict(id="4", category="bicycle", attributes=dict(crowd=False), box2d=dict(x1=600, y1=340, x2=640, y2=400)),
                                   dict(id="5", category="pedestrian", attributes=dict(crowd=True), box2d=dict(x1=800, y1=300, x2=900, y2=450)),
                                   dict(id="6", category="other vehicle", attributes=dict(crowd=False), box2d=dict(x1=0, y1=0, x2=50, y2=50)),
                                   dict(id="7", category="truck", attributes=dict(crowd=False), box2d=dict(x1=1000, y1=300, x2=1040, y2=340))]))
    # frames written out of order on purpose: the adapter must sort by frameIndex
    (lab / "vidA.json").write_text(json.dumps(frames[::-1]))
    return root


def test_bdd100k_mot_adapter(tmp_path):
    root = _bdd_fixture(tmp_path)
    seqs = D.load_bdd100k_mot(root, split="val")
    assert len(seqs) == 1; s = seqs[0]
    assert s.n_frames == 3 and s.fps == 5.0 and s.dataset == "bdd100k_mot20"
    assert [p.name for p in s.frame_paths] == ["vidA-0000001.jpg", "vidA-0000002.jpg", "vidA-0000003.jpg"]   # temporal order
    assert s.meta["weather"] == "rainy" and s.meta["timeofday"] == "night"
    g = s.gt[0]
    assert list(g.types) == ["car", "rider", "truck"]          # bicycle excluded; small car, crowd ped, other vehicle -> ignore
    assert list(g.classes) == [0, 1, 0]
    # critical: car height 100/1280 = 0.078 >= tau -> critical; rider (person) critical; truck 40/1280 = 0.031 < tau -> not
    assert list(g.critical) == [True, True, False]
    assert g.crit_rule == "size-proxy"
    assert len(g.ignore_boxes) == 3 and sorted(g.ignore_classes.tolist()) == [0, 0, 1]
    # a detection on the crowd pedestrian is ignored, not a false positive
    m = match_frame(np.array([[800, 300, 900, 450]], np.float32), np.array([0.9], np.float32), np.array([1]), g)
    assert m.det_state[0] == -1


def _nus_fixture(tmp):
    root = tmp / "nus"; T = root / "v1.0-mini"; T.mkdir(parents=True)
    I = [1.0, 0.0, 0.0, 0.0]
    # camera looking along +x of ego: camera z = ego x, camera x = -ego y, camera y = -ego z  (rotation quaternion below)
    q_cam = [0.5, -0.5, 0.5, -0.5]
    K = [[1000.0, 0.0, 800.0], [0.0, 1000.0, 450.0], [0.0, 0.0, 1.0]]
    tabs = dict(
        log=[dict(token="L", location="singapore-onenorth")],
        scene=[dict(token="S", name="scene-0001", description="Night, rain, pedestrians", log_token="L", first_sample_token="s1")],
        sample=[dict(token="s1", next="s2", prev=""), dict(token="s2", next="", prev="s1")],
        sensor=[dict(token="cam", channel="CAM_FRONT")],
        calibrated_sensor=[dict(token="cs", sensor_token="cam", translation=[0, 0, 0], rotation=q_cam, camera_intrinsic=K)],
        ego_pose=[dict(token="e1", translation=[0, 0, 0], rotation=I), dict(token="e2", translation=[0, 0, 0], rotation=I)],
        sample_data=[dict(token="d1", sample_token="s1", calibrated_sensor_token="cs", ego_pose_token="e1", filename="samples/CAM_FRONT/a.jpg", is_key_frame=True, width=1600, height=900),
                     dict(token="d2", sample_token="s2", calibrated_sensor_token="cs", ego_pose_token="e2", filename="samples/CAM_FRONT/b.jpg", is_key_frame=True, width=1600, height=900)],
        category=[dict(token="c1", name="vehicle.car"), dict(token="c2", name="human.pedestrian.adult"), dict(token="c3", name="vehicle.bicycle")],
        instance=[dict(token="i1", category_token="c1"), dict(token="i2", category_token="c2"), dict(token="i3", category_token="c3")],
        visibility=[dict(token=str(k), level=str(k)) for k in range(1, 5)],
        sample_annotation=[
            dict(token="a1", sample_token="s1", instance_token="i1", translation=[10, 0, 0], size=[2, 4, 1.5], rotation=I, visibility_token="4", num_lidar_pts=10, num_radar_pts=0),
            dict(token="a2", sample_token="s1", instance_token="i1", translation=[30, 5, 0], size=[2, 4, 1.5], rotation=I, visibility_token="4", num_lidar_pts=10, num_radar_pts=0),
            dict(token="a3", sample_token="s1", instance_token="i2", translation=[-10, 0, 0], size=[0.6, 0.6, 1.8], rotation=I, visibility_token="4", num_lidar_pts=5, num_radar_pts=0),
            dict(token="a4", sample_token="s2", instance_token="i3", translation=[8, -1, 0], size=[0.6, 1.8, 1.5], rotation=I, visibility_token="4", num_lidar_pts=5, num_radar_pts=0),
            dict(token="a5", sample_token="s2", instance_token="i2", translation=[12, 2, 0], size=[0.6, 0.6, 1.8], rotation=I, visibility_token="1", num_lidar_pts=5, num_radar_pts=0)])
    for k, v in tabs.items():
        (T / f"{k}.json").write_text(json.dumps(v))
    return root


def test_projection_matches_pinhole_model():
    q_cam = [0.5, -0.5, 0.5, -0.5]; K = [[1000, 0, 800], [0, 1000, 450], [0, 0, 1]]
    box, depth = D.project_box_global_to_image([10, 0, 0], [2, 4, 1.5], [1, 0, 0, 0], [0, 0, 0], [1, 0, 0, 0], [0, 0, 0], q_cam, K, 1600, 900)
    assert abs(depth - 10.0) < 1e-9
    # nearest face at x = 8 m: half-width 1 m -> 1000*1/8 = 125 px; half-height 0.75 m -> 93.75 px
    assert np.allclose(box, [800 - 125, 450 - 93.75, 800 + 125, 450 + 93.75], atol=1e-6)


def test_nuscenes_adapter(tmp_path):
    seqs = D.load_nuscenes(_nus_fixture(tmp_path), "v1.0-mini")
    assert len(seqs) == 1; s = seqs[0]
    assert s.n_frames == 2 and s.fps == 2.0 and s.meta["timeofday"] == "night" and s.meta["weather"] == "rain"
    g0 = s.gt[0]
    # car at 10 m (critical, depth20) and car at 30 m (not critical); pedestrian behind the camera dropped
    assert list(g0.classes) == [0, 0] and list(g0.critical) == [True, False] and g0.crit_rule == "depth20"
    assert np.allclose(sorted(g0.depth), [10.0, 30.0])
    g1 = s.gt[1]
    # bicycle -> class-agnostic ignore; low-visibility pedestrian -> same-class ignore
    assert len(g1.boxes) == 0 and sorted(g1.ignore_classes.tolist()) == [-1, 1]


def test_ontologies_share_class_indices():
    assert D.BDD_VEHICLE.isdisjoint(D.BDD_PERSON)
    assert all(v in (0, 1) for v in D.BDD_IGNORE_CLS.values())
    assert "bicycle" in D.BDD_EXCLUDED and "motorcycle" in D.BDD_EXCLUDED


def test_waymo_v2_column_mapping(tmp_path):
    pd = pytest.importorskip("pandas"); pytest.importorskip("pyarrow")
    d = tmp_path / "waymo/validation/camera_box"; d.mkdir(parents=True)
    pd.DataFrame({"key.segment_context_name": ["seg"] * 3, "key.frame_timestamp_micros": [1, 1, 2], "key.camera_name": [1, 1, 1],
                  "[CameraBoxComponent].box.center.x": [500.0, 900.0, 500.0], "[CameraBoxComponent].box.center.y": [600.0, 600.0, 600.0],
                  "[CameraBoxComponent].box.size.x": [200.0, 50.0, 200.0], "[CameraBoxComponent].box.size.y": [150.0, 120.0, 150.0],
                  "[CameraBoxComponent].type": [1, 4, 2]}).to_parquet(d / "seg.parquet")
    s = D.load_waymo_v2(tmp_path / "waymo", "validation")[0]
    assert s.n_frames == 2 and list(s.gt[0].classes) == [0] and list(s.gt[0].ignore_classes) == [-1] and list(s.gt[1].classes) == [1]
