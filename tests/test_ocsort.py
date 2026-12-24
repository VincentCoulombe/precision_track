"""Synthetic, CPU-only tests of the OC-SORT motion model and association."""

import os
from collections import deque

import numpy as np
import torch
from addict import Dict

from precision_track.apis.association_step import AssociationStep
from precision_track.tracking import OCSORT, OCSortKalmanFilter
from precision_track.tracking.motion.ocsort_kalman_filter import cxcywh_to_xyxy
from precision_track.tracking.ocsort import angle_cost, associate

METAFILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "metadata", "mice.py")


def make_track(kf, bbox, frame_id=0):
    track = Dict()
    track["bboxes"] = deque([np.array(bbox, dtype=np.float32)], maxlen=5)
    track["keypoints"] = deque([np.zeros((8, 2), dtype=np.float32)], maxlen=5)
    track["frame_ids"] = deque([frame_id], maxlen=5)
    track["scores"] = deque([0.9], maxlen=5)
    track["labels"] = 0
    kf.initiate(track)
    return track


def observe(kf, track, bbox, frame_id):
    kf.frame_id = frame_id
    kf.predict(track)
    track["bboxes"].append(np.array(bbox, dtype=np.float32))
    track["frame_ids"].append(frame_id)
    track["scores"].append(0.9)
    kf.update(track)


def box(x, y=100.0, w=40.0, h=20.0):
    return [x, y, w, h]


def test_constant_velocity_prediction_converges():
    kf = OCSortKalmanFilter()
    track = make_track(kf, box(100))
    for t in range(1, 30):
        observe(kf, track, box(100 + 5 * t), t)
    kf.frame_id = 30
    kf.predict(track)
    np.testing.assert_allclose(track["pred_bboxe"], box(250), atol=0.5)


def test_oru_differs_from_a_plain_update():
    # Exact equality with the reference's ORU is checked in test_ocsort_parity.py.
    kf = OCSortKalmanFilter()
    track = make_track(kf, box(100))
    for t in range(1, 6):
        observe(kf, track, box(100 + 5 * t), t)
    # Frames 6-9 are missed; the object re-appears at frame 10 far from the extrapolation.
    for t in range(6, 10):
        kf.frame_id = t
        kf.predict(track)
    kf.frame_id = 10
    kf.predict(track)
    plain_mean, _ = kf._update_state(track["mean"], track["covariance"], np.array([100.0, 100.0, 800.0, 2.0]))
    track["bboxes"].append(np.array(box(100), dtype=np.float32))
    track["frame_ids"].append(10)
    track["scores"].append(0.9)
    kf.update(track)
    assert not np.allclose(track["mean"], plain_mean)
    # The virtual trajectory goes from x=125 back to x=100 at -5 px/frame, so the re-updated
    # velocity is pulled further towards negative values than a single update can.
    assert track["mean"][4] < plain_mean[4] < 0


def test_momentum_direction_uses_delta_t():
    kf = OCSortKalmanFilter(delta_t=3)
    track = make_track(kf, box(100))
    for t in range(1, 8):
        observe(kf, track, box(100 + 5 * t), t)
    np.testing.assert_allclose(track["oc_dir"], [0.0, 1.0], atol=1e-5)
    # Observations are stored as the reference stores them: [x1, y1, x2, y2, score].
    np.testing.assert_allclose(kf.previous_observation(track, 8), [105, 90, 145, 110, 0.9], rtol=1e-6)
    # No observation within delta_t of frame 20: fall back to the last one.
    np.testing.assert_allclose(kf.previous_observation(track, 20), [115, 90, 155, 110, 0.9], rtol=1e-6)


def run(assigner, frame_id, boxes, scores=None):
    n = len(boxes)
    scores = [0.9] * n if scores is None else scores
    data_sample = dict(
        img_id=frame_id,
        ori_shape=(1000, 1000),
        pred_instances=dict(
            bboxes=torch.tensor(boxes, dtype=torch.float32).reshape(n, 4),
            scores=torch.tensor(scores, dtype=torch.float32),
            labels=torch.zeros(n, dtype=torch.long),
            keypoints=torch.zeros((n, 8, 2)),
            keypoint_scores=torch.ones((n, 8)),
            features=torch.zeros((n, 4)),
            kept_idxs=torch.arange(n),
        ),
    )
    out = assigner.associate(data_sample)["pred_track_instances"]
    return {tuple(np.round(b[:2]).astype(int)): i for b, i in zip(out["bboxes"], out["instances_id"])}


def make_assigner(**tracking_kwargs):
    return AssociationStep(
        tracking_algorithm=dict(type="OCSORT", **tracking_kwargs),
        motion_algorithm=dict(type="OCSortKalmanFilter"),
        metafile=METAFILE,
        nb_frames_retain=31,
        num_tentatives=0,
        verbose=False,
    )


def test_ids_survive_gaps_and_empty_frames_until_max_age():
    assigner = make_assigner()
    first = run(assigner, 0, [box(100, 100), box(100, 500)])
    for t in range(1, 5):
        run(assigner, t, [box(100, 100), box(100, 500)])
    for t in range(5, 34):
        run(assigner, t, [])
    # Gap of 30 frames: both tracks are still alive (max_age=30).
    back = run(assigner, 34, [box(100, 100), box(100, 500)])
    assert sorted(back.values()) == sorted(first.values())
    for t in range(35, 66):
        run(assigner, t, [])
    # Gap of 31 frames: the tracks were removed.
    new = run(assigner, 66, [box(100, 100), box(100, 500)])
    assert not set(new.values()) & set(first.values())


def test_track_created_then_missed_is_kept():
    assigner = make_assigner()
    first = run(assigner, 0, [box(100)])
    run(assigner, 1, [box(100)])
    new = run(assigner, 2, [box(100), box(600)])
    run(assigner, 3, [box(100)])
    back = run(assigner, 4, [box(100), box(600)])
    assert back[(600, 100)] == new[(600, 100)]
    assert back[(100, 100)] == first[(100, 100)]


def test_ocr_recovers_a_track_whose_prediction_drifted():
    assigner = make_assigner()
    for t in range(8):
        ids = run(assigner, t, [box(100 + 10 * t)])
    track_id = ids[(170, 100)]
    for t in range(8, 14):
        run(assigner, t, [])
    # The object stopped: the prediction has drifted past it, the last observation has not.
    assert run(assigner, 14, [box(170)])[(170, 100)] == track_id


def test_momentum_breaks_an_iou_tie():
    kf = OCSortKalmanFilter()
    # Two tracks on perpendicular paths: one moving right, the other down.
    right, down = make_track(kf, box(100, 100)), make_track(kf, box(136, 64))
    for t in range(1, 6):
        observe(kf, right, box(100 + 6 * t, 100), t)
        observe(kf, down, box(136, 64 + 6 * t), t)
    dets = np.c_[cxcywh_to_xyxy(np.array([box(138, 100), box(136, 102)])), [0.9, 0.9]]
    velocities = np.array([right["oc_dir"], down["oc_dir"]])
    previous = np.array([kf.previous_observation(right, 6), kf.previous_observation(down, 6)])
    cost = angle_cost(dets, velocities, previous, 0.2)  # (dets, tracks)
    assert cost[0, 0] > cost[1, 0] and cost[1, 1] > cost[0, 1]
    # Equal IoUs everywhere: only the momentum term can decide.
    trks = cxcywh_to_xyxy(np.array([box(137, 101), box(137, 101)]))
    matched, _, _ = associate(dets, trks, 0.3, velocities, previous, 0.2, np.ones((2, 2), dtype=bool))
    assert sorted(map(tuple, matched)) == [(0, 0), (1, 1)]


def test_calibrated_thresholds_are_ignored():
    tracker = OCSORT()
    tracker.update_thresholds(dict(low_thr=0.05, conf_thr=0.35, init_thr=0.65))
    assert (tracker.det_thresh, tracker.low_thresh) == (0.6, 0.1)
