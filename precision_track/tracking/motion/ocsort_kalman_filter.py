from typing import Optional

import numpy as np

from precision_track.registry import TRACKING

from .base_kalman_filter import BaseKalmanFilter

_PLACEHOLDER = np.array([-1.0, -1.0, -1.0, -1.0, -1.0])  # the reference's "no observation" value


def cxcywh_to_xyxy(bbox: np.ndarray) -> np.ndarray:
    bbox = np.asarray(bbox, dtype=np.float64)
    half = bbox[..., 2:4] / 2.0
    return np.concatenate([bbox[..., :2] - half, bbox[..., :2] + half], axis=-1)


def xyxy_to_z(bbox: np.ndarray) -> np.ndarray:
    """``convert_bbox_to_z``: [x1, y1, x2, y2] -> [cx, cy, area, w/h]."""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    x = bbox[0] + w / 2.0
    y = bbox[1] + h / 2.0
    return np.array([x, y, w * h, w / float(h + 1e-6)])


def z_to_xyxy(x: np.ndarray) -> np.ndarray:
    """``convert_x_to_bbox``: NaN when area * ratio < 0, exactly as in the reference."""
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.sqrt(x[2] * x[3])
        h = x[2] / w
    return np.array([x[0] - w / 2.0, x[1] - h / 2.0, x[0] + w / 2.0, x[1] + h / 2.0])


def speed_direction(bbox1: np.ndarray, bbox2: np.ndarray) -> np.ndarray:
    """Unit (dy, dx) vector between the centres of two xyxy boxes."""
    cx1, cy1 = (bbox1[0] + bbox1[2]) / 2.0, (bbox1[1] + bbox1[3]) / 2.0
    cx2, cy2 = (bbox2[0] + bbox2[2]) / 2.0, (bbox2[1] + bbox2[3]) / 2.0
    speed = np.array([cy2 - cy1, cx2 - cx1])
    norm = np.sqrt((cy2 - cy1) ** 2 + (cx2 - cx1) ** 2) + 1e-6
    return speed / norm


@TRACKING.register_module()
class OCSortKalmanFilter(BaseKalmanFilter):
    """SORT's constant-velocity Kalman filter with OC-SORT's Observation-centric Re-Update
    (ORU), plus the observation history used by its momentum (OCM) and recovery (OCR) terms.

    The state is [cx, cy, s, r, vcx, vcy, vs], where s is the box area and r its aspect ratio.
    Track lifetime is handled by the association step (``nb_frames_retain = max_age + 1``).

    Args:
        delta_t (int, optional): Temporal baseline, in frames, of the observation-centric
            motion direction. Defaults to 3.
    """

    def __init__(self, delta_t: Optional[int] = 3, **kwargs) -> None:
        super().__init__(**kwargs)
        assert isinstance(delta_t, int) and delta_t > 0
        self.delta_t = delta_t

        self._F = np.eye(7)
        self._F[0, 4] = self._F[1, 5] = self._F[2, 6] = 1.0
        self._H = np.eye(4, 7)
        self._I = np.eye(7)

        self._R = np.eye(4)
        self._R[2:, 2:] *= 10.0
        self._P0 = np.eye(7)
        self._P0[4:, 4:] *= 1000.0
        self._P0 *= 10.0
        self._Q = np.eye(7)
        self._Q[-1, -1] *= 0.01
        self._Q[4:, 4:] *= 0.01

    # Kalman equations, written as in KalmanFilterNew.predict / update.
    def _predict_state(self, mean: np.ndarray, cov: np.ndarray, zero_area_velocity: bool = True):
        if zero_area_velocity and (mean[6] + mean[2]) <= 0:  # KalmanBoxTracker.predict only
            mean = mean.copy()
            mean[6] *= 0.0
        return np.dot(self._F, mean), np.dot(np.dot(self._F, cov), self._F.T) + self._Q

    def _update_state(self, mean: np.ndarray, cov: np.ndarray, z: np.ndarray):
        y = z - np.dot(self._H, mean)
        pht = np.dot(cov, self._H.T)
        s = np.dot(self._H, pht) + self._R
        gain = np.dot(pht, np.linalg.inv(s))
        mean = mean + np.dot(gain, y)
        i_kh = self._I - np.dot(gain, self._H)
        cov = np.dot(np.dot(i_kh, cov), i_kh.T) + np.dot(np.dot(gain, self._R), gain.T)
        return mean, cov

    def observation(self, track: dict, idx: Optional[int] = -1) -> np.ndarray:
        """The track's detection as the reference stores it: [x1, y1, x2, y2, score]."""
        return np.r_[cxcywh_to_xyxy(self.get_measurement(track, idx)), float(track["scores"][idx])]

    def predicted_xyxy(self, track: dict) -> np.ndarray:
        return z_to_xyxy(track["mean"])

    def initiate(self, track: dict) -> None:
        track["mean"] = np.r_[xyxy_to_z(self.observation(track)[:4]), np.zeros(3)]
        track["covariance"] = self._P0.copy()
        track["kf_frame"] = track["frame_ids"][-1]
        track["pred_bboxe"] = track["bboxes"][-1]
        track["pred_keypoints"] = track["keypoints"][-1]
        track["velocity"] = np.zeros(2)
        track["oc_obs"] = {}  # frame_id -> observation (the reference keys them by track age)
        track["oc_last_obs"] = None  # None plays the reference's placeholder
        track["oc_last_frame"] = None
        track["oc_last_z"] = None  # last measurement fed to the filter, the ORU anchor
        track["oc_saved"] = None  # filter state right after the last observation
        track["oc_dir"] = np.zeros(2)  # (dy, dx) unit vector

    def _advance(self, track: dict, frame_id: int) -> None:
        while track["kf_frame"] < frame_id:
            track["mean"], track["covariance"] = self._predict_state(track["mean"], track["covariance"])
            track["kf_frame"] += 1

    def predict(self, track: dict) -> None:
        self._advance(track, self.frame_id)
        x1, y1, x2, y2 = self.predicted_xyxy(track)
        track["pred_bboxe"] = np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0, x2 - x1, y2 - y1])
        track["velocity"] = track["mean"][4:6].copy()
        track["pred_keypoints"] = track["keypoints"][-1] + track["velocity"]

    def last_observation(self, track: dict) -> np.ndarray:
        return _PLACEHOLDER if track["oc_last_obs"] is None else track["oc_last_obs"]

    def previous_observation(self, track: dict, frame_id: int) -> np.ndarray:
        """``k_previous_obs``: the observation delta_t frames before frame_id, falling back to
        nearer ones, then to the last observation, then to the placeholder."""
        if not track["oc_obs"]:
            return _PLACEHOLDER
        for dt in range(self.delta_t, 0, -1):
            if frame_id - dt in track["oc_obs"]:
                return track["oc_obs"][frame_id - dt]
        return track["oc_last_obs"]

    def update(self, track: dict) -> None:
        frame_id = track["frame_ids"][-1]
        obs = self.observation(track)
        z = xyxy_to_z(obs[:4])
        self._advance(track, frame_id)

        # KalmanBoxTracker.update: motion direction, if there is a previous observation.
        if self.last_observation(track).sum() >= 0:
            track["oc_dir"] = speed_direction(self.previous_observation(track, frame_id), obs)

        # KalmanFilterNew.unfreeze (ORU): after a gap, rewind to the state the reference froze
        # at the first missed frame, then feed a virtual trajectory linearly interpolated
        # between the last measurement and the new one.
        gap = frame_id - track["oc_last_frame"] if track["oc_saved"] is not None else 0
        if gap > 1:
            mean, cov = self._predict_state(*track["oc_saved"])  # the frozen state
            x1, y1, s1, r1 = track["oc_last_z"]
            x2, y2, s2, r2 = z
            w1, h1 = np.sqrt(s1 * r1), np.sqrt(s1 / r1)
            w2, h2 = np.sqrt(s2 * r2), np.sqrt(s2 / r2)
            dx, dy, dw, dh = (x2 - x1) / gap, (y2 - y1) / gap, (w2 - w1) / gap, (h2 - h1) / gap
            for i in range(gap):
                w, h = w1 + (i + 1) * dw, h1 + (i + 1) * dh
                virtual = np.array([x1 + (i + 1) * dx, y1 + (i + 1) * dy, w * h, w / float(h)])
                mean, cov = self._update_state(mean, cov, virtual)
                if i != gap - 1:
                    mean, cov = self._predict_state(mean, cov, zero_area_velocity=False)
            track["oc_last_z"] = virtual  # the reference's history now ends with this one
        else:
            mean, cov = track["mean"], track["covariance"]
            track["oc_last_z"] = z

        # Then the real measurement, as KalmanFilterNew.update does after unfreeze.
        track["mean"], track["covariance"] = self._update_state(mean, cov, z)
        track["oc_saved"] = (track["mean"].copy(), track["covariance"].copy())
        track["oc_last_obs"] = obs
        track["oc_last_frame"] = frame_id
        track["oc_obs"] = {f: o for f, o in track["oc_obs"].items() if f >= frame_id - self.delta_t}
        track["oc_obs"][frame_id] = obs
