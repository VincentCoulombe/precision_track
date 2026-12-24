import json
import logging
import os.path as osp
from collections import deque
from time import perf_counter
from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from addict import Dict
from mmengine.config import Config
from mmengine.logging import print_log

from precision_track.registry import TRACKING
from precision_track.utils import PoseDataSample, biou_batch, parse_pose_metainfo


class AssociationStep(nn.Module):

    def __init__(
        self,
        tracking_algorithm: Config,
        motion_algorithm: Config,
        metafile: str,
        thresholds_file: Optional[str] = "",
        stitching_algorithm: Optional[Config] = None,
        nb_frames_retain: Optional[int] = 30,
        num_tentatives: Optional[int] = 3,
        memory_length: Optional[int] = 1,
        return_isolations: Optional[bool] = True,
        auto_reset: Optional[bool] = True,
        verbose: Optional[bool] = True,
        continuity_window: Optional[int] = 5,
        continuity_min_ratio: Optional[float] = 0.8,
        **kwargs,
    ) -> None:
        """Leverages a tracking algorithm (like ByteTrack), a motion (Like a
        kalman filter) and a stitching algorithm (like SearchBased stitching)
        to link detections over-time.

        Args:
            tracking_algorithm (Config): The provided tracking algorithm's config
            motion_algorithm (Config): The provided motion algorithm's config
            metafile (str): The metainfo of the tracks.
            stitching_algorithm (Config, optional): The provided stitching algorithm's config. Defaults to None.
            nb_frames_retain (int, optional): The number of frames a track is kept in the data structures after its last detection. Defaults to 10.
            num_tentatives (int, optional): The number of consecutive detections before an unconfirmed track become confirmed. Defaults to 3.
            memory_length (int, optional): The number of past frames data kept in RAM. Defaults to 30.
            auto_reset (bool, optional): Whether to wipe the track buffer/ID registry whenever a
                frame with img_id 0 is seen. Set to False to keep IDs consistent across several
                consecutive videos fed to the same instance. Defaults to True.
            continuity_window (int, optional): When several consecutive videos are fed to the same
                instance, the number of frames of a new video after which the continuity check
                runs (see ``rebase_for_new_video``). Capped by ``nb_frames_retain``. Defaults to 5.
            continuity_min_ratio (float, optional): Minimal share of the tracks carried over from the
                previous video that must be re-associated within ``continuity_window`` frames for the
                videos to be considered continuous. Independently, losing any carried track while new
                IDs appear is reported too. Defaults to 0.8.
        """
        super().__init__()
        self.verbose = verbose
        self.auto_reset = bool(auto_reset)
        self.num_frames_retain = nb_frames_retain
        assert 0 < nb_frames_retain
        metadata = parse_pose_metainfo({"from_file": metafile})
        assert "classes" in metadata, "The metadata must contain a list of the tracked classes."
        self.classes = metadata["classes"]
        tracking_algorithm["metafile"] = metafile
        tracking_algorithm["nb_frames_retain"] = nb_frames_retain
        self.tracking_algorithm = TRACKING.build(tracking_algorithm)

        tracking_thr = None
        stitching_hyperparams = dict()

        if isinstance(thresholds_file, str) and osp.exists(thresholds_file):
            with open(thresholds_file, "r") as f:
                try:
                    hyperparams = json.load(f)
                except json.JSONDecodeError:
                    hyperparams = {}
            tracking_thr = hyperparams.get("tracking_thresholds")
            stitching_hyperparams = hyperparams.get("stitching_hyperparams", dict())
        if tracking_thr is not None:
            self.tracking_algorithm.update_thresholds(tracking_thr)
            if self.verbose:
                print_log(f"Dynamically updating tracking thresholds to: {tracking_thr}.", logger="current")

        self.motion = TRACKING.build(motion_algorithm)
        self.tracking_algorithm.kf = self.motion
        if stitching_algorithm is not None:
            if stitching_hyperparams is not None:
                stitching_algorithm.update(stitching_hyperparams)
                if self.verbose and len(stitching_hyperparams) > 0:
                    print_log(f"Dynamically updating stitching hyperparameters to: {stitching_hyperparams}.", logger="current")
            stitching_algorithm["classes"] = self.classes
            stitching_algorithm["metafile"] = metafile
            stitching_algorithm["verbose"] = self.verbose
            self.stitching_algorithm = TRACKING.build(stitching_algorithm)
        else:
            self.stitching_algorithm = None

        num_tentatives = int(num_tentatives)
        assert 0 <= num_tentatives
        self.num_tentatives = num_tentatives

        memory_length = int(memory_length)
        assert 0 < memory_length
        self.memory_length = max(memory_length, 5)

        self.return_isolations = False
        assert isinstance(return_isolations, bool)
        if return_isolations:
            self.return_isolations = True

        assert int(continuity_window) > 0
        self.continuity_window = min(int(continuity_window), self.num_frames_retain)
        assert 0 < float(continuity_min_ratio) <= 1
        self.continuity_min_ratio = float(continuity_min_ratio)
        self._continuity = None
        self.last_continuity_report = None

        self.reset()

    @property
    def confirmed_ids(self) -> List:
        """Confirmed ids in the tracker."""
        return [id for id, track in self.tracks.items() if not track.tentative]

    @property
    def unconfirmed_ids(self) -> List:
        """Unconfirmed ids in the tracker."""
        return [id for id, track in self.tracks.items() if track.tentative]

    def reset(self) -> None:
        """Reset the buffer of the tracker."""
        self.num_tracks = 0
        self.tracks = dict()
        self.registry = dict()

    def rebase_for_new_video(self, label: Optional[str] = None) -> None:
        """Prepare the carried-over tracks for a new video whose img_id restarts at 0, WITHOUT
        losing track identities or Kalman state (used in shared-instance mode across videos).

        The motion model computes its time delta as ``img_id - track.frame_ids[-1]`` (see
        DynamicKalmanFilter.predict). Without rebasing, a track last seen at e.g. frame 5000 in
        the previous video would produce a negative/huge delta on the next video's frame 0,
        corrupting the prediction and breaking re-association (hence new IDs). Rebasing the
        frame clock to -1 makes the next frame's delta a sane 1 while keeping the mean/covariance
        and instance ids intact. Tracks not re-detected then age out normally via
        ``pop_invalid_tracks`` over ``num_frames_retain`` frames into the new video.

        It also arms the continuity check: the confirmed tracks seen in the previous video's last
        frame should be re-associated within the new video's first ``continuity_window`` frames.
        If the new video does not start where the previous one ended (missing frames, wrong order,
        unrelated recording), some of them are lost and new IDs appear in their place: a warning
        is logged. The outcome is kept in ``last_continuity_report`` either way.

        Args:
            label (str, optional): Names the transition in the continuity messages (e.g.
                ``"part2.mp4 -> part3.mp4"``)."""
        last_frame = max((track["frame_ids"][-1] for track in self.tracks.values()), default=None)
        carried = [i for i, track in self.tracks.items() if not track.tentative and track["frame_ids"][-1] == last_frame]
        self._continuity = dict(
            label=label,
            carried=carried,
            ids_before=set(self.tracks.keys()),
            frames_seen=0,
        )
        self.last_continuity_report = None
        for track in self.tracks.values():
            track["frame_ids"] = deque([-1], maxlen=self.memory_length)
            track.init_frame = -1

    def _check_continuity(self) -> None:
        """Evaluate the continuity check armed by ``rebase_for_new_video`` (once)."""
        state = self._continuity
        state["frames_seen"] += 1
        if state["frames_seen"] < self.continuity_window:
            return
        self._continuity = None
        carried = state["carried"]
        recovered = [i for i in carried if i in self.tracks and self.tracks[i]["frame_ids"][-1] >= 0]
        new_ids = [i for i in self.tracks.keys() if i not in state["ids_before"]]
        report = dict(
            label=state["label"],
            window=self.continuity_window,
            carried=len(carried),
            recovered=len(recovered),
            new_ids=len(new_ids),
            ratio=round(len(recovered) / len(carried), 3) if carried else None,
        )
        where = f" {state['label']}" if state["label"] else ""
        if not carried:
            report["status"] = "skipped"
            print_log(
                f"Continuity check{where}: no confirmed track at the end of the previous video, nothing to compare.",
                logger="current",
            )
        elif report["ratio"] < self.continuity_min_ratio or (new_ids and len(recovered) < len(carried)):
            # Either most tracks were lost, or some were lost while new IDs appeared in their
            # place: the signature of associations broken by the video boundary.
            report["status"] = "warning"
            print_log(
                f"Continuity check{where}: {len(carried) - len(recovered)} of the {len(carried)} tracks carried over from the "
                f"previous video were not found again within its first {self.continuity_window} frames, and {len(new_ids)} new ID(s) "
                "appeared. The videos may not be consecutive (missing frames, wrong order, or another recording): "
                "the identities may not be continuous across them.",
                logger="current",
                level=logging.WARNING,
            )
        else:
            report["status"] = "ok"
            if self.verbose:
                print_log(
                    f"Continuity check{where}: {len(recovered)}/{len(carried)} tracks carried over were found again.",
                    logger="current",
                )
        self.last_continuity_report = report

    def init_frame(self, data_sample: dict, corrections: Optional[Dict[str, List[Tuple]]] = None) -> None:
        frame_id = data_sample.get("img_id", None)
        assert frame_id is not None, "frame_id must be provided"
        if isinstance(frame_id, (torch.Tensor, np.ndarray)):
            assert frame_id.ndim == 0, "frame_id must be a scalar"
            frame_id = frame_id.item()
        assert isinstance(frame_id, int), "frame_id must be an integer"
        if frame_id == 0 and self.auto_reset:
            self.reset()
        frame_size = data_sample.get("ori_shape", None)
        assert frame_size is not None, "ori_shape must be provided"
        self.motion.frame_size = (frame_size[1], frame_size[0])
        self.frame_size = frame_size
        if self.stitching_algorithm is not None:
            self.stitching_algorithm.frame_size = frame_size
        if corrections is not None:
            for cls in corrections:
                for correction in corrections[cls]:
                    inst_id_a, inst_id_b = correction
                    id_a, id_b = -1, -1
                    for id_, trk in self.tracks.items():
                        if trk["instances_id"] == inst_id_a and trk["classes"] == cls:
                            id_a = id_
                        elif trk["instances_id"] == inst_id_b and trk["classes"] == cls:
                            id_b = id_
                    assert (
                        id_a >= 0
                    ), f"The {cls} {inst_id_a} was alive during the validation of the frame {frame_id-1}, but is not at the beginning of frame {frame_id}."
                    self.tracks[id_a]["instances_id"] = inst_id_b
                    if id_b >= 0:
                        self.tracks[id_b]["instances_id"] = inst_id_a
                    elif self.stitching_algorithm is not None and inst_id_b in self.stitching_algorithm.search_zones[cls]:
                        # The track to switch is currently hidden
                        self.stitching_algorithm.search_zones[cls][inst_id_a] = self.stitching_algorithm.search_zones[cls][inst_id_b]
                        self.stitching_algorithm.search_zones[cls][inst_id_a]["instances_id"] = inst_id_a
                        del self.stitching_algorithm.search_zones[cls][inst_id_b]

        return frame_id

    def update(self, **kwargs) -> None:
        """Update the tracker.

        Args:
            kwargs (dict[str: Tensor | int]): The `str` indicates the
                name of the input variable. `ids` and `frame_ids` are
                obligatory in the keys.
        """
        memo_items = [k for k, v in kwargs.items() if v is not None]
        rm_items = [k for k in kwargs if k not in memo_items]
        self.memo_ids = []
        self.memo_confirmed = []
        for item in rm_items:
            kwargs.pop(item)
        if not hasattr(self, "memo_items"):
            self.memo_items = memo_items
        else:
            assert memo_items == self.memo_items
        assert "ids" in memo_items
        num_objs = len(kwargs["ids"])
        id_indice = memo_items.index("ids")
        assert "frame_ids" in memo_items
        frame_id = int(kwargs["frame_ids"])
        if isinstance(kwargs["frame_ids"], int):
            kwargs["frame_ids"] = torch.tensor([kwargs["frame_ids"]] * num_objs)
        for v in kwargs.values():
            if len(v) != num_objs:
                raise ValueError("kwargs value must both equal")

        for obj in zip(*kwargs.values()):
            id = int(obj[id_indice])
            if id in self.tracks:
                self.update_track(id, obj)
            else:
                self.init_track(id, obj)
            self.confirm_track(id)
            self.memo_ids.append(self.tracks[id]["instances_id"])
            self.memo_confirmed.append(0 if self.tracks[id].tentative else 1)
        self.pop_invalid_tracks(frame_id)

    def init_track(
        self,
        id: int,
        obj: Tuple[Union[torch.Tensor, np.ndarray]],
    ) -> None:
        """Initialize a track."""
        self.tracks[id] = Dict()
        for k, v in zip(self.memo_items, obj):
            if k == "labels":
                v = v.item()
                if v not in self.registry:
                    self.registry[v] = 0
                self.registry[v] += 1
                self.tracks[id]["instances_id"] = self.registry[v]
                self.tracks[id][k] = v
                self.tracks[id]["classes"] = self.classes[v]
            elif k == "frame_ids":
                self.tracks[id][k] = deque([v.item()], maxlen=self.memory_length)
                self.tracks[id].init_frame = v.item()
            elif k != "ids":
                self.tracks[id][k] = deque([v], maxlen=self.memory_length)
        self.tracks[id].tentative = self.tracks[id].frame_ids[-1] != 0
        self.motion.initiate(self.tracks[id])

    def update_track(self, id: int, obj: Tuple[Union[torch.Tensor, np.ndarray]]) -> None:
        """Update a track."""
        for k, v in zip(self.memo_items, obj):
            if k == "labels":
                actual_label = self.tracks[id][k]
                actual_cls = self.classes[actual_label]
                v = v.item()
                if actual_label != v:
                    new_cls = self.classes[v]
                    self.tracks[id]["classes"] = new_cls
                    self.tracks[id]["labels"] = v
                    if v not in self.registry:
                        self.registry[v] = 0
                    self.registry[v] += 1
                    self.tracks[id]["instances_id"] = self.registry[v]
                    print_log(
                        msg=f"The track {id} went from a {actual_cls} to a {new_cls} at frame {self.tracks[id].frame_ids[-1]}",
                        logger="current",
                        level=logging.WARNING,
                    )
            elif k == "frame_ids":
                self.tracks[id][k].append(v.item())
            elif k != "ids":
                self.tracks[id][k].append(v)
        self.motion.update(self.tracks[id])

    def confirm_track(self, id: int) -> None:
        if self.tracks[id].tentative and len(self.tracks[id]["bboxes"]) >= self.num_tentatives:
            self.tracks[id].tentative = False

    def pop_invalid_tracks(self, frame_id: int) -> None:
        """Pop out invalid tracks."""
        invalid_ids = []
        for k, v in self.tracks.items():
            last_seen_frame = v["frame_ids"][-1]

            # First: A track is lost if it is not seen.
            case1 = last_seen_frame == frame_id
            v.lost = not case1

            # Second: Check if the track has not been seen in a while...
            case2 = frame_id - last_seen_frame >= self.num_frames_retain

            # Third: Check if the track is lost and was not confirmed.
            case3 = not case1 and v.tentative

            if case3 or case2:
                invalid_ids.append(k)

        for invalid_id in invalid_ids:
            self.tracks.pop(invalid_id)

    def forward(
        self,
        data_sample: dict,
        corrections: Optional[List[Tuple]] = None,
        profile: Optional[dict] = None,
        *args,
        **kwargs,
    ) -> dict:
        assert isinstance(data_sample, dict)
        return self.associate(
            data_sample,
            corrections,
            profile,
            *args,
            **kwargs,
        )

    def associate(
        self,
        data_sample: dict,
        corrections: Optional[List[Tuple]] = None,
        profile: Optional[dict] = None,
        *args,
        **kwargs,
    ) -> dict:
        """A full detection/track association step consisting of a tracking
        algorithm, a motion algorithm and maybe a stitching algorithm. Perform
        switches if necessary.

        Args:
            data_sample (dict): The data_sample coming from a detector.
            corrections (Optional[List[Tuple]], optional): The potential switches to perform. Defaults to None.

        Returns:
            dict: The data_sample modified in place.
        """
        if profile is not None:
            t0 = perf_counter()
            init_start = t0
        frame_id = self.init_frame(data_sample, corrections)

        if profile is not None:
            profile.setdefault("init_frame", []).append(perf_counter() - init_start)
            tracking_start = perf_counter()

        self.tracking_algorithm(
            data_sample,
            self.tracks,
            self.confirmed_ids,
            self.unconfirmed_ids,
            self.motion,
            *args,
            **kwargs,
        )
        if profile is not None:
            profile.setdefault("tracking", []).append(perf_counter() - tracking_start)

        nb_subjects = self._register_association(frame_id, data_sample)

        if self.stitching_algorithm is not None:
            if profile is not None:
                stitching_start = perf_counter()
            self.stitching_algorithm(
                self.tracks,
                data_sample,
                self.confirmed_ids,
                self.unconfirmed_ids,
                *args,
                **kwargs,
            )
            if profile is not None:
                profile.setdefault("stitching", []).append(perf_counter() - stitching_start)

        if self._continuity is not None:
            self._check_continuity()

        if self.return_isolations:
            if nb_subjects > 0:
                bboxes = data_sample["pred_track_instances"]["bboxes"]
                bious = biou_batch(bboxes.copy(), bboxes, 0.5)
                isolated = (bious.sum(axis=1) - bious.max(axis=1)) == 0
                data_sample["pred_track_instances"]["isolated"] = isolated
            else:
                bboxes = data_sample["pred_track_instances"]["bboxes"]
                if isinstance(bboxes, np.ndarray):
                    data_sample["pred_track_instances"]["isolated"] = np.zeros(bboxes.shape[0], dtype=bool)
                else:
                    data_sample["pred_track_instances"]["isolated"] = torch.zeros(bboxes.shape[0], dtype=torch.bool)

        if profile is not None:
            total_time = perf_counter() - t0
            measured = sum(profile.get("init_frame", [])[-1:]) + sum(profile.get("tracking", [])[-1:]) + sum(profile.get("stitching", [])[-1:])
            profile.setdefault("association_housekeeping", []).append(total_time - measured)

        return data_sample

    def _register_association(self, frame_id, data_sample):
        if isinstance(data_sample, dict):
            nb_subjects = data_sample["pred_track_instances"]["ids"].shape[0]
            self.num_tracks += nb_subjects - len(self.tracks)
            self.update(
                frame_ids=frame_id,
                ids=data_sample["pred_track_instances"]["ids"],
                bboxes=data_sample["pred_track_instances"]["bboxes"],
                scores=data_sample["pred_track_instances"]["scores"],
                keypoints=data_sample["pred_track_instances"]["keypoints"],
                keypoint_scores=data_sample["pred_track_instances"]["keypoint_scores"],
                labels=data_sample["pred_track_instances"]["labels"],
                features=data_sample["pred_track_instances"]["features"],
                kept_idxs=data_sample["pred_track_instances"]["kept_idxs"],
                next_frame_bboxes=data_sample["next_frame_pred_track_instances"]["bboxes"],
            )
            is_numpy = isinstance(data_sample["pred_track_instances"]["bboxes"], np.ndarray)
            cls_list, vels_list, err_list = self._extract_ids_data(data_sample["pred_track_instances"])
            cls, inst_ids, confs, vels, err = self._format_tracking_info(vels_list, err_list, cls_list, is_numpy)
            data_sample["pred_track_instances"]["classes"] = cls
            data_sample["pred_track_instances"]["instances_id"] = inst_ids
            data_sample["next_frame_pred_track_instances"]["instances_id"] = inst_ids
            data_sample["pred_track_instances"]["confirmed"] = confs
            data_sample["pred_track_instances"]["velocities"] = vels
            data_sample["pred_track_instances"]["erraticity"] = err
        elif isinstance(data_sample, PoseDataSample):
            nb_subjects = data_sample.pred_track_instances["ids"].shape[0]
            self.num_tracks += nb_subjects - len(self.tracks)
            self.update(
                frame_ids=frame_id,
                ids=data_sample.pred_track_instances["ids"],
                bboxes=data_sample.pred_track_instances["bboxes"],
                scores=data_sample.pred_track_instances["scores"],
                keypoints=data_sample.pred_track_instances["keypoints"],
                keypoint_scores=data_sample.pred_track_instances["keypoint_scores"],
                labels=data_sample.pred_track_instances["labels"],
                features=data_sample.pred_track_instances["features"],
                kept_idxs=data_sample.pred_track_instances["kept_idxs"],
                next_frame_bboxes=data_sample.next_frame_pred_track_instances["bboxes"],
            )
            is_numpy = isinstance(data_sample.pred_track_instances["bboxes"], np.ndarray)

            cls_list, vels_list, err_list = self._extract_ids_data(data_sample.pred_track_instances)
            cls, inst_ids, confs, vels, err = self._format_tracking_info(vels_list, err_list, cls_list, is_numpy)
            data_sample.pred_track_instances["classes"] = cls
            data_sample.pred_track_instances["instances_id"] = inst_ids
            data_sample.next_frame_pred_track_instances["instances_id"] = inst_ids
            data_sample.pred_track_instances["confirmed"] = confs
            data_sample.pred_track_instances["velocities"] = vels
            data_sample.pred_track_instances["erraticity"] = err

        else:
            raise ValueError

        return nb_subjects

    def _format_tracking_info(self, velocities_list, erraticities_list, classes_list, is_numpy=True):
        if is_numpy:
            return (
                np.array(classes_list),
                np.array(self.memo_ids),
                np.array(self.memo_confirmed),
                np.array(velocities_list),
                np.array(erraticities_list),
            )
        else:
            return (
                np.array(classes_list),
                torch.tensor(self.memo_ids),
                torch.tensor(self.memo_confirmed),
                torch.stack(velocities_list) if velocities_list else torch.tensor(velocities_list),
                torch.tensor(erraticities_list),
            )

    def _extract_ids_data(self, instances_data):
        cls_list = []
        vels_list = []
        errs_list = []
        for lbl, id_ in zip(instances_data["labels"], instances_data["ids"]):
            cls_list.append(self.classes[lbl])
            vels_list.append(self.tracks[id_].mean[2:4])
            errs_list.append(self.tracks[id_].get("erraticity", 0.0))
        return cls_list, vels_list, errs_list
