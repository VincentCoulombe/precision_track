from typing import List, Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from precision_track.registry import TRACKING

from .base import BaseAssignationAlgorithm
from .motion.ocsort_kalman_filter import cxcywh_to_xyxy


def iou_batch(bboxes1: np.ndarray, bboxes2: np.ndarray) -> np.ndarray:
    """``association.iou_batch``: IoU between xyxy boxes, (len(bboxes1), len(bboxes2))."""
    bboxes2 = np.expand_dims(bboxes2, 0)
    bboxes1 = np.expand_dims(bboxes1, 1)
    xx1 = np.maximum(bboxes1[..., 0], bboxes2[..., 0])
    yy1 = np.maximum(bboxes1[..., 1], bboxes2[..., 1])
    xx2 = np.minimum(bboxes1[..., 2], bboxes2[..., 2])
    yy2 = np.minimum(bboxes1[..., 3], bboxes2[..., 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    wh = w * h
    with np.errstate(invalid="ignore", divide="ignore"):
        return wh / (
            (bboxes1[..., 2] - bboxes1[..., 0]) * (bboxes1[..., 3] - bboxes1[..., 1])
            + (bboxes2[..., 2] - bboxes2[..., 0]) * (bboxes2[..., 3] - bboxes2[..., 1])
            - wh
        )


def speed_direction_batch(dets: np.ndarray, tracks: np.ndarray):
    """``association.speed_direction_batch``: unit (dy, dx) from each track box to each detection."""
    tracks = tracks[..., np.newaxis]
    cx1, cy1 = (dets[:, 0] + dets[:, 2]) / 2.0, (dets[:, 1] + dets[:, 3]) / 2.0
    cx2, cy2 = (tracks[:, 0] + tracks[:, 2]) / 2.0, (tracks[:, 1] + tracks[:, 3]) / 2.0
    dx = cx1 - cx2
    dy = cy1 - cy2
    norm = np.sqrt(dx**2 + dy**2) + 1e-6
    return dy / norm, dx / norm


def linear_assignment(cost_matrix: np.ndarray) -> np.ndarray:
    """``association.linear_assignment`` without the optional ``lap`` solver."""
    x, y = linear_sum_assignment(cost_matrix)
    return np.array(list(zip(x, y)))


def filter_matches(matched_indices, iou_matrix, iou_threshold, num_dets, num_trks):
    """``association._filter_matches``."""
    if matched_indices.shape[0] > 0:
        unmatched_dets = np.setdiff1d(np.arange(num_dets), matched_indices[:, 0])
        unmatched_trks = np.setdiff1d(np.arange(num_trks), matched_indices[:, 1])
        iou_vals = iou_matrix[matched_indices[:, 0], matched_indices[:, 1]]
        low_iou_mask = iou_vals < iou_threshold
        unmatched_dets = np.concatenate([unmatched_dets, matched_indices[low_iou_mask, 0]])
        unmatched_trks = np.concatenate([unmatched_trks, matched_indices[low_iou_mask, 1]])
        matches = matched_indices[~low_iou_mask]
    else:
        unmatched_dets = np.arange(num_dets)
        unmatched_trks = np.arange(num_trks)
        matches = np.empty((0, 2), dtype=int)
    return matches, unmatched_dets.astype(int), unmatched_trks.astype(int)


def angle_cost(detections: np.ndarray, velocities: np.ndarray, previous_obs: np.ndarray, vdc_weight: float) -> np.ndarray:
    """The observation-centric momentum term of ``association.associate``, (num_dets, num_trks)."""
    Y, X = speed_direction_batch(detections, previous_obs)
    inertia_Y, inertia_X = velocities[:, 0][:, np.newaxis], velocities[:, 1][:, np.newaxis]
    diff_angle_cos = np.clip(inertia_X * X + inertia_Y * Y, a_min=-1, a_max=1)
    diff_angle = (np.pi / 2.0 - np.abs(np.arccos(diff_angle_cos))) / np.pi
    valid_mask = np.ones(previous_obs.shape[0])
    valid_mask[previous_obs[:, 4] < 0] = 0
    angle_diff_cost = (valid_mask[:, np.newaxis] * diff_angle) * vdc_weight
    return angle_diff_cost.T * detections[:, -1][:, np.newaxis]


def associate(detections, trackers, iou_threshold, velocities, previous_obs, vdc_weight, same_class):
    """``association.associate``, with class gating: IoU + momentum, Hungarian, IoU filter.
    The one-to-one shortcut is only used here, as in the reference."""
    if len(trackers) == 0:
        return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)
    iou_matrix = iou_batch(detections, trackers) * same_class
    angle_diff_cost = angle_cost(detections, velocities, previous_obs, vdc_weight) * same_class
    if min(iou_matrix.shape) > 0:
        a = (iou_matrix > iou_threshold).astype(np.int32)
        if a.sum(1).max() == 1 and a.sum(0).max() == 1:
            matched_indices = np.stack(np.where(a), axis=1)
        else:
            matched_indices = linear_assignment(-(iou_matrix + angle_diff_cost))
    else:
        matched_indices = np.empty(shape=(0, 2))
    return filter_matches(matched_indices, iou_matrix, iou_threshold, len(detections), len(trackers))


def min_hits_mask(frame_ids: np.ndarray, instance_ids: np.ndarray, min_hits: int = 3) -> np.ndarray:
    """The reference's output gating, applied offline to OCSORT's output rows.

    A row is kept if its track has at least ``min_hits`` consecutive matches ending on that
    frame, not counting the detection that created the track, or if it lies within the first
    ``min_hits`` frames. The first row of each track is its creation, as OCSORT reports every
    associated detection. Frames must be 0-based, as in the reference's frame count.
    """
    frame_ids, instance_ids = np.asarray(frame_ids), np.asarray(instance_ids)
    keep = np.zeros(len(frame_ids), dtype=bool)
    for track_id in np.unique(instance_ids):
        rows = np.where(instance_ids == track_id)[0]
        rows = rows[np.argsort(frame_ids[rows], kind="stable")]
        hits, previous = -1, None  # the creation brings hits to 0
        for row in rows:
            frame = frame_ids[row]
            hits = hits + 1 if previous is not None and frame == previous + 1 else (0 if previous is None else 1)
            previous = frame
            keep[row] = hits >= min_hits or frame < min_hits
    return keep


@TRACKING.register_module()
class OCSORT(BaseAssignationAlgorithm):

    def __init__(
        self,
        det_thresh: Optional[float] = 0.6,
        low_thresh: Optional[float] = 0.1,
        iou_threshold: Optional[float] = 0.3,
        inertia: Optional[float] = 0.2,
        use_byte: Optional[bool] = False,
        **kwargs,
    ):
        """OC-SORT. Must be paired with the ``OCSortKalmanFilter`` motion algorithm, and with
        ``num_tentatives=0`` and ``nb_frames_retain = max_age + 1`` in the association step.

        Args:
            det_thresh (float, optional): Score above which detections enter the first
                association and may start a track. Defaults to 0.6.
            low_thresh (float, optional): Score above which detections enter the BYTE
                round. Fixed to 0.1 in the reference. Defaults to 0.1.
            iou_threshold (float, optional): Minimum IoU of a match. Defaults to 0.3.
            inertia (float, optional): Weight of the momentum term. Defaults to 0.2.
            use_byte (bool, optional): Add a low-score association round. Defaults to False.
        """
        super().__init__(**kwargs)
        assert 0.0 <= low_thresh <= det_thresh <= 1.0
        assert 0.0 <= iou_threshold <= 1.0
        assert 0.0 <= inertia
        self.det_thresh = det_thresh
        self.low_thresh = low_thresh
        self.iou_threshold = iou_threshold
        self.inertia = inertia
        self.use_byte = use_byte

    def update_thresholds(self, tracking_thresholds: dict) -> None:
        """Calibrated thresholds are ignored: OC-SORT keeps its published values."""

    def __call__(
        self,
        data_sample: dict,
        tracks: dict,
        confirmed_ids: List[int],
        unconfirmed_ids: List[int],
        *args,
        **kwargs,
    ) -> None:
        (
            pred_instances,
            frame_id,
            scores,
            _,
            _,
            matched_trk_ids,
            matched_trk_bboxes,
            matched_features,
            matched_pred_idx,
            idx_counter,
        ) = self.init_call(data_sample, tracks)
        det_features = pred_instances["features"]
        # Float64 throughout, as in the reference: a float32 score of exactly 0.6 must pass "> 0.6".
        scores = np.asarray(scores, dtype=np.float64)
        det_labels = np.asarray(pred_instances["labels"], dtype=int)
        det_boxes = np.c_[cxcywh_to_xyxy(np.asarray(pred_instances["bboxes"], dtype=np.float64)).reshape(-1, 4), scores]

        second = np.where(np.logical_and(scores > self.low_thresh, scores < self.det_thresh))[0]
        high = np.where(scores > self.det_thresh)[0]
        dets, dets_second = det_boxes[high], det_boxes[second]

        # Predict every track; drop those whose prediction is NaN.
        ids = [i for i in tracks if i in set(confirmed_ids) | set(unconfirmed_ids)]
        self.kf.multi_predict(tracks, ids)
        trks = np.array([self.kf.predicted_xyxy(tracks[i]) for i in ids]).reshape(-1, 4)
        nan_rows = np.isnan(trks).any(axis=1)
        for i in np.array(ids)[nan_rows]:
            del tracks[i]
        ids, trks = [i for i, nan in zip(ids, nan_rows) if not nan], trks[~nan_rows]

        velocities = np.array([tracks[i]["oc_dir"] for i in ids]).reshape(-1, 2)
        last_boxes = np.array([self.kf.last_observation(tracks[i]) for i in ids]).reshape(-1, 5)
        k_observations = np.array([self.kf.previous_observation(tracks[i], frame_id) for i in ids]).reshape(-1, 5)
        trk_labels = np.array([tracks[i]["labels"] for i in ids], dtype=int)

        def same_class(det_idx, trk_idx):
            return det_labels[det_idx][:, None] == trk_labels[trk_idx][None, :]

        def register(trk_idx: int, det_idx: int):
            nonlocal idx_counter
            matched_trk_ids[idx_counter] = ids[trk_idx]
            matched_pred_idx[idx_counter] = det_idx
            matched_trk_bboxes[idx_counter] = tracks[ids[trk_idx]]["pred_bboxe"]
            matched_features[idx_counter] = det_features[det_idx]
            idx_counter += 1

        all_trks = np.arange(len(ids))
        # 1. High-score detections vs. predictions, IoU + momentum.
        matched, unmatched_dets, unmatched_trks = associate(
            dets, trks, self.iou_threshold, velocities, k_observations, self.inertia, same_class(high, all_trks)
        )
        for d, t in matched:
            register(t, high[d])

        # 2. BYTE: low-score detections vs. remaining predictions, IoU only.
        if self.use_byte and len(dets_second) > 0 and unmatched_trks.shape[0] > 0:
            iou_left = iou_batch(dets_second, trks[unmatched_trks]) * same_class(second, unmatched_trks)
            if iou_left.max() > self.iou_threshold:
                to_remove_trk_indices = []
                for d, t in linear_assignment(-iou_left):
                    if iou_left[d, t] < self.iou_threshold:
                        continue
                    register(unmatched_trks[t], second[d])
                    to_remove_trk_indices.append(unmatched_trks[t])
                unmatched_trks = np.setdiff1d(unmatched_trks, np.array(to_remove_trk_indices))

        # 3. OCR: remaining high-score detections vs. last observations, IoU only.
        if unmatched_dets.shape[0] > 0 and unmatched_trks.shape[0] > 0:
            left_dets, left_trks = dets[unmatched_dets], last_boxes[unmatched_trks]
            iou_left = iou_batch(left_dets, left_trks) * same_class(high[unmatched_dets], unmatched_trks)
            if iou_left.max() > self.iou_threshold:
                to_remove_det_indices, to_remove_trk_indices = [], []
                for d, t in linear_assignment(-iou_left):
                    if iou_left[d, t] < self.iou_threshold:
                        continue
                    register(unmatched_trks[t], high[unmatched_dets[d]])
                    to_remove_det_indices.append(unmatched_dets[d])
                    to_remove_trk_indices.append(unmatched_trks[t])
                unmatched_dets = np.setdiff1d(unmatched_dets, np.array(to_remove_det_indices))
                unmatched_trks = np.setdiff1d(unmatched_trks, np.array(to_remove_trk_indices))

        # 4. Remaining high-score detections start tracks, in the reference's order.
        next_id = max(tracks, default=-1) + 1
        for offset, d in enumerate(unmatched_dets):
            det_idx = high[d]
            matched_trk_ids[idx_counter] = next_id + offset
            matched_pred_idx[idx_counter] = det_idx
            matched_trk_bboxes[idx_counter] = pred_instances["bboxes"][det_idx]
            matched_features[idx_counter] = det_features[det_idx]
            idx_counter += 1

        self.save_to_ds(
            data_samples=data_sample,
            detections=pred_instances,
            track_ids=matched_trk_ids[:idx_counter],
            pred_idx=matched_pred_idx[:idx_counter],
            predicted_bboxes=matched_trk_bboxes[:idx_counter],
            features=matched_features[:idx_counter],
        )
