"""Differential test: precision_track's OCSORT against the official OC-SORT implementation.

The reference is the unmodified code of https://github.com/noahcao/OC_SORT at commit 8462e7e,
vendored in tests/third_party/oc_sort (see its README for checksums). Both trackers receive
identical detections, and on every frame the test requires:

1. the same detections matched to the same tracks, and the same detections starting tracks,
   under one track-identity bijection that holds for the whole sequence;
2. the same set of live tracks (which covers the max_age and degenerate-box deletions);
3. the same Kalman state (mean and covariance) for every live track, which checks ORU;
4. and, at the end, the same output once the reference's min_hits gating is applied to
   OCSORT's ungated output with ``min_hits_mask``.

Coverage counters show that the scenarios exercise every component, and mutation tests show
that the comparison fails when any component is broken.
"""

import os
import sys
from collections import Counter
from contextlib import contextmanager

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from third_party import filterpy_fallback  # noqa: E402

filterpy_fallback.install()

from third_party.oc_sort import ocsort as reference  # noqa: E402

import precision_track.tracking.ocsort as ours  # noqa: E402
from precision_track.apis.association_step import AssociationStep  # noqa: E402
from precision_track.tracking.motion.ocsort_kalman_filter import OCSortKalmanFilter  # noqa: E402

METAFILE = os.path.join(HERE, "..", "configs", "metadata", "mice.py")
FIXTURE = os.path.join(HERE, "work_dir", "ocsort_20mice_detections.npz")
MAX_AGE, MIN_HITS = 30, 3
DEFAULTS = dict(det_thresh=0.6, iou_threshold=0.3, delta_t=3, inertia=0.2, use_byte=False)
PARAMETER_SETS = {
    "published": {},
    "byte": dict(use_byte=True),
    "no_inertia": dict(inertia=0.0),
    "delta_t_1": dict(delta_t=1),
    "delta_t_5": dict(delta_t=5),
    "iou_0.1": dict(iou_threshold=0.1),
}
RTOL, ATOL = 1e-9, 1e-9


@pytest.fixture(autouse=True)
def reference_uses_scipy(monkeypatch):
    """The reference prefers the ``lap`` solver when installed; OCSORT uses scipy."""
    monkeypatch.setitem(sys.modules, "lap", None)


# Scenarios ----------------------------------------------------------------------------------


def synthetic_scene(seed: int, num_frames: int = 150, size: float = 1000.0):
    """Detections (cxcywh float32, score float32) per frame: turning and accelerating objects,
    crossings, sudden stops, occlusions of 1-35 frames, births and deaths, false positives,
    empty frames, and scores around the 0.1 and 0.6 thresholds (including exactly 0.6)."""
    rng = np.random.default_rng(seed)
    objects = []
    for _ in range(rng.integers(3, 13)):
        start = 0 if rng.random() < 0.6 else int(rng.integers(1, num_frames // 2))
        end = num_frames if rng.random() < 0.7 else int(rng.integers(start + 10, num_frames + 1))
        pos, vel, wh = rng.uniform(100, size - 100, 2), rng.normal(0, 4, 2), rng.uniform(25, 90, 2)
        objects.append(dict(start=start, end=end, pos=pos, vel=vel, wh=wh, hidden_until=-1, frozen=False))
    frames = []
    for f in range(num_frames):
        empty = rng.random() < 0.03
        rows = []
        for o in objects:
            if not o["start"] <= f < o["end"]:
                continue
            if not (o["frozen"] and f <= o["hidden_until"]):
                turn = rng.normal(0, 0.35)
                c, s = np.cos(turn), np.sin(turn)
                o["vel"] = np.array([c * o["vel"][0] - s * o["vel"][1], s * o["vel"][0] + c * o["vel"][1]]) * rng.uniform(0.85, 1.15)
                if rng.random() < 0.02:
                    o["vel"] = np.zeros(2)
                elif not o["vel"].any():
                    o["vel"] = rng.normal(0, 4, 2)
                speed = np.linalg.norm(o["vel"])
                if speed > 25:
                    o["vel"] *= 25 / speed
                o["pos"] = o["pos"] + o["vel"]
                for k in range(2):
                    if not 50 < o["pos"][k] < size - 50:
                        o["vel"][k] *= -1
                        o["pos"][k] = np.clip(o["pos"][k], 50, size - 50)
                o["wh"] = np.clip(o["wh"] * rng.uniform(0.97, 1.03, 2), 8, 150)
            if f > o["hidden_until"] and rng.random() < 0.04:
                gap = int(rng.choice([1, 2, 3, 5, 10, 20, 29, 30, 31, 35]))
                # Objects hidden for long stand still, so that they can re-appear near their
                # last observation and test the max_age boundary.
                o["hidden_until"], o["frozen"] = f + gap, gap >= 20
            if empty or f <= o["hidden_until"]:
                continue
            u = rng.random()
            if u < 0.75:
                score = rng.uniform(0.6, 1.0)
            elif u < 0.85:
                score = 0.6
            elif u < 0.95:
                score = rng.uniform(0.1, 0.6)
            else:
                score = 0.1 if rng.random() < 0.5 else rng.uniform(0.0, 0.1)
            rows.append([*(o["pos"] + rng.normal(0, 1.0, 2)), *(o["wh"] + rng.normal(0, 0.5, 2)), score])
        if not empty:
            for _ in range(rng.poisson(0.5)):
                rows.append([*rng.uniform(50, size - 50, 2), *rng.uniform(10, 100, 2), rng.uniform(0.05, 0.9)])
        rows = np.array(rows, dtype=np.float32).reshape(-1, 5)
        frames.append((rows[:, :4], rows[:, 4]))
    return frames, (int(size), int(size))


def shortcut_scene():
    """Built so that the one-to-one shortcut and the Hungarian solver disagree in the OCR round.

    Two tracks move fast along y, stop at y=500 with last observations L1 (x=500) and L2
    (x=600), then miss three frames, so their predictions drift away. Two detections re-appear:
    A at x=545 and B at x=445 (100x100 boxes). IoU(A, L1)=0.38 is the only one above 0.3, but
    IoU(A, L2)=IoU(B, L1)=0.29, so the Hungarian solver pairs A-L2 and B-L1 (sum 0.58) and the
    IoU filter rejects both: the reference starts two tracks. The shortcut would match A-L1.
    """
    frames = []
    for k in range(6):
        frames.append((np.array([[500, 300 + 40 * k, 100, 100], [600, 700 - 40 * k, 100, 100]], dtype=np.float32), np.full(2, 0.9, dtype=np.float32)))
    frames += [(np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.float32))] * 3
    frames.append((np.array([[545, 500, 100, 100], [445, 500, 100, 100]], dtype=np.float32), np.full(2, 0.9, dtype=np.float32)))
    frames += [(frames[-1][0] + np.float32([0, 1, 0, 0]) * k, frames[-1][1]) for k in range(1, 4)]
    return frames, (1000, 1000)


def real_scene():
    z = np.load(FIXTURE)
    splits = np.cumsum(z["counts"])[:-1]
    frames = list(zip(np.split(z["bboxes_cxcywh"], splits), np.split(z["scores"], splits)))
    return frames, tuple(int(v) for v in z["ori_shape"])


# Runners ------------------------------------------------------------------------------------


@contextmanager
def instrumented_reference(stats: Counter, det_thresh: float):
    """Records the reference's track creations and real updates, and counts how often each
    OC-SORT component acts. The reference code itself is not modified."""
    K, KF = reference.KalmanBoxTracker, reference.KalmanFilterNew
    originals = (K.__init__, K.update, K.predict, KF.unfreeze, reference.associate)
    log, stage1 = [], set()

    def init(self, bbox, delta_t=3, orig=False):
        originals[0](self, bbox, delta_t, orig)
        log.append(("new", self.id, tuple(bbox)))

    def update(self, bbox):
        if bbox is not None:
            log.append(("update", self.id, tuple(bbox)))
            if self.time_since_update == MAX_AGE + 1:
                stats["re-associated after max_age missed frames"] += 1
            if bbox[4] < det_thresh:
                stats["BYTE matches"] += 1
            elif tuple(bbox) not in stage1:
                stats["OCR matches"] += 1
        originals[1](self, bbox)

    def predict(self):
        out = originals[2](self)
        if np.isnan(out).any():
            stats["degenerate tracks deleted"] += 1
        return out

    def unfreeze(self):
        if self.attr_saved is not None:
            stats["ORU re-updates"] += 1
        originals[3](self)

    def associate(detections, trackers, iou_threshold, velocities, previous_obs, vdc_weight):
        out = originals[4](detections, trackers, iou_threshold, velocities, previous_obs, vdc_weight)
        stage1.clear()
        stage1.update(tuple(detections[d]) for d, _ in out[0])
        if len(trackers) and len(detections) and vdc_weight > 0:
            without = originals[4](detections, trackers, iou_threshold, velocities, previous_obs, 0.0)
            if sorted(map(tuple, out[0].tolist())) != sorted(map(tuple, without[0].tolist())):
                stats["frames decided by momentum"] += 1
        return out

    K.__init__, K.update, K.predict, KF.unfreeze, reference.associate = init, update, predict, unfreeze, associate
    try:
        yield log
    finally:
        K.__init__, K.update, K.predict, KF.unfreeze, reference.associate = originals


def make_ours(params):
    return AssociationStep(
        tracking_algorithm=dict(
            type="OCSORT",
            det_thresh=params["det_thresh"],
            low_thresh=0.1,
            iou_threshold=params["iou_threshold"],
            inertia=params["inertia"],
            use_byte=params["use_byte"],
        ),
        motion_algorithm=dict(type="OCSortKalmanFilter", delta_t=params["delta_t"]),
        metafile=METAFILE,
        nb_frames_retain=MAX_AGE + 1,
        num_tentatives=0,
        verbose=False,
    )


def ours_step(step, frame_id, cxcywh, scores, shape):
    n = len(scores)
    data_sample = dict(
        img_id=frame_id,
        ori_shape=shape,
        pred_instances=dict(
            bboxes=torch.from_numpy(np.ascontiguousarray(cxcywh)).reshape(n, 4),
            scores=torch.from_numpy(np.ascontiguousarray(scores)),
            labels=torch.zeros(n, dtype=torch.long),
            keypoints=torch.zeros((n, 8, 2)),
            keypoint_scores=torch.ones((n, 8)),
            features=torch.zeros((n, 4)),
            kept_idxs=torch.arange(n),
        ),
    )
    out = step.associate(data_sample)["pred_track_instances"]
    return {int(d): int(i) for d, i in zip(out["kept_idxs"], out["instances_id"])}


def run_parity(frames, shape, overrides=None, tamper=None, stats=None):
    """Runs both trackers and asserts parity on every frame. Returns the coverage counters.
    ``tamper(frame_id, reference_trackers, our_tracks, identities)`` may edit both states."""
    params = dict(DEFAULTS, **(overrides or {}))
    stats = Counter() if stats is None else stats
    ref = reference.OCSort(
        det_thresh=params["det_thresh"],
        max_age=MAX_AGE,
        min_hits=MIN_HITS,
        iou_threshold=params["iou_threshold"],
        delta_t=params["delta_t"],
        asso_func="iou",
        inertia=params["inertia"],
        use_byte=params["use_byte"],
    )
    step = make_ours(params)
    identity, reverse = {}, {}  # reference tracker id <-> our instance id
    ref_outputs, our_rows = set(), []
    with instrumented_reference(stats, params["det_thresh"]) as log:
        for frame_id, (cxcywh, scores) in enumerate(frames):
            if tamper is not None:
                tamper(frame_id, ref.trackers, step.tracks, identity)
            boxes = cxcywh.astype(np.float64)
            dets = np.c_[boxes[:, :2] - boxes[:, 2:] / 2.0, boxes[:, :2] + boxes[:, 2:] / 2.0, scores.astype(np.float64)]
            row_index = {tuple(row): i for i, row in enumerate(dets)}
            assert len(row_index) == len(dets), "detections must be unique to be identified"
            stats["empty frames"] += len(dets) == 0
            before = {trk.id: trk for trk in ref.trackers}

            log.clear()
            out = ref.update(dets.copy(), shape, shape)
            ref_assoc = {row_index[box]: tid for _, tid, box in log}
            ref_new = {tid for kind, tid, _ in log if kind == "new"}
            our_assoc = ours_step(step, frame_id, cxcywh, scores, shape)
            ref_live = {trk.id: trk for trk in ref.trackers}
            for tid, trk in before.items():
                if tid not in ref_live and trk.time_since_update == MAX_AGE + 1:
                    stats["deleted at max_age"] += 1

            where = f"frame {frame_id}"
            assert set(our_assoc) == set(ref_assoc), f"{where}: different detections associated"
            for det, tid in ref_assoc.items():
                inst = our_assoc[det]
                if tid in identity:
                    assert identity[tid] == inst, f"{where}: detection {det} went to a different track"
                else:
                    assert tid in ref_new and inst not in reverse, f"{where}: detection {det} starts a track in one tracker only"
                    identity[tid], reverse[inst] = inst, tid
            our_live = {track["instances_id"]: track for track in step.tracks.values()}
            assert {identity[tid] for tid in ref_live} == set(our_live), f"{where}: different live tracks"
            for tid, trk in ref_live.items():
                track = our_live[identity[tid]]
                np.testing.assert_allclose(track["mean"], trk.kf.x.ravel(), rtol=RTOL, atol=ATOL, err_msg=f"{where}: mean of {tid}")
                np.testing.assert_allclose(track["covariance"], trk.kf.P, rtol=RTOL, atol=ATOL, err_msg=f"{where}: covariance of {tid}")

            ref_outputs |= {(frame_id, identity[int(tid) - 1]) for tid in out[:, 4]}
            our_rows += [(frame_id, inst) for inst in our_assoc.values()]

    rows = np.array(our_rows, dtype=np.int64).reshape(-1, 2)
    gated = rows[ours.min_hits_mask(rows[:, 0], rows[:, 1], MIN_HITS)]
    assert set(map(tuple, gated.tolist())) == ref_outputs, "min_hits_mask does not reproduce the reference's output"
    return stats


# Tests --------------------------------------------------------------------------------------

SEEDS = range(30)


@pytest.mark.parametrize("name", list(PARAMETER_SETS))
def test_parity_on_synthetic_scenes(name):
    stats = Counter()
    seeds = SEEDS if name in ("published", "byte") else range(10)
    for seed in seeds:
        frames, shape = synthetic_scene(seed)
        run_parity(frames, shape, PARAMETER_SETS[name], stats=stats)
    if name == "published":
        for counter, minimum in {
            "ORU re-updates": 100,
            "OCR matches": 50,
            "frames decided by momentum": 3,
            "re-associated after max_age missed frames": 1,
            "deleted at max_age": 5,
            "empty frames": 50,
        }.items():
            assert stats[counter] >= minimum, f"{counter}: {stats[counter]} < {minimum}. Coverage: {dict(stats)}"
    if name == "byte":
        assert stats["BYTE matches"] >= 50, dict(stats)


@pytest.mark.parametrize("name", ["published", "byte"])
def test_parity_on_the_20_mice_detections(name):
    frames, shape = real_scene()
    stats = run_parity(frames, shape, PARAMETER_SETS[name])
    assert stats["ORU re-updates"] > 0, dict(stats)


def test_parity_when_the_ocr_shortcut_would_differ():
    frames, shape = shortcut_scene()
    stats = run_parity(frames, shape)
    assert stats["OCR matches"] == 0, dict(stats)  # the reference rejected both pairs


@pytest.mark.filterwarnings("ignore:invalid value encountered in sqrt:RuntimeWarning")
def test_parity_when_a_prediction_degenerates():
    """The reference deletes a tracker whose predicted box is NaN (area * ratio < 0)."""
    victims = []

    def tamper(frame_id, ref_trackers, our_tracks, identity):
        if frame_id in (20, 60) and ref_trackers:
            trk = ref_trackers[len(ref_trackers) // 2]
            track = next(t for t in our_tracks.values() if t["instances_id"] == identity[trk.id])
            trk.kf.x[2] = -50.0
            track["mean"][2] = -50.0
            victims.append(trk.id)

    frames, shape = synthetic_scene(0)
    stats = run_parity(frames, shape, tamper=tamper)
    assert len(victims) == 2 and stats["degenerate tracks deleted"] == 2, dict(stats)


# Mutations: each must break parity, which shows that the checks above can detect it.


def _without_oru(monkeypatch):
    update = OCSortKalmanFilter.update

    def no_oru(self, track):
        track["oc_saved"] = None
        update(self, track)

    monkeypatch.setattr(OCSortKalmanFilter, "update", no_oru)


def _shortcut_in_every_round(monkeypatch):
    solve = ours.linear_assignment

    def shortcut(cost_matrix):
        a = (-cost_matrix > DEFAULTS["iou_threshold"]).astype(np.int32)
        if a.size and a.sum(1).max() == 1 and a.sum(0).max() == 1:
            return np.stack(np.where(a), axis=1)
        return solve(cost_matrix)

    monkeypatch.setattr(ours, "linear_assignment", shortcut)


def _momentum_reversed(monkeypatch):
    cost = ours.angle_cost
    monkeypatch.setattr(ours, "angle_cost", lambda *args: -cost(*args))


@pytest.mark.parametrize("mutation", [_without_oru, _shortcut_in_every_round, _momentum_reversed])
def test_parity_detects_mutations(mutation, monkeypatch):
    mutation(monkeypatch)
    with pytest.raises(AssertionError):
        run_parity(*shortcut_scene())
        for seed in SEEDS:
            frames, shape = synthetic_scene(seed)
            run_parity(frames, shape, PARAMETER_SETS["byte"])
