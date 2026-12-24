import multiprocessing as mp
import traceback
from logging import WARNING
from multiprocessing import shared_memory
from time import perf_counter
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from mmengine.config import Config
from mmengine.logging import print_log
from mmengine.model import BaseModel
from tqdm import tqdm

from precision_track.models.backends import UltralyticsDetectionBackend, build_detection_backend
from precision_track.outputs.display import display_latency
from precision_track.registry import MODELS, OUTPUTS, TRACKING
from precision_track.utils import PoseDataSample, VideoReader, batch_tracking, filter_outputs, wait_until_clear

from .association_step import AssociationStep
from .result import Result
from .state import StateSnapshot, dumps, load_state_file, save_state_file, state_file

# Messages sent through the tracking->analyzing pipe, in multi-video (batch) mode, to mark the
# end of a video and the start of the next one (distinct from the terminal ``None`` sentinel).
VIDEO_END = "__VIDEO_END__"
VIDEO_BEGIN = "__VIDEO_BEGIN__"

# Message codes sent from the main process to the tracking process (as ``batch_idx``).
_CLOSE, _END_VIDEO, _BEGIN_VIDEO = -1, -2, -3

# State groups: the association step and the validator live together (they may share the
# re-identification model), the analyzer separately (in its own process when pipelined).
TRACKING_STATE = "tracking"
ANALYZER_STATE = "analyzer"


@MODELS.register_module()
class Tracker(BaseModel):

    def __init__(
        self,
        detector: Config,
        assigner: Config,
        validator: Optional[Config] = None,
        analyzer: Optional[Config] = None,
        outputs: Optional[List[dict]] = None,
        verbose: Optional[bool] = True,
        batch_size: Optional[int] = 1,
        profile: Optional[str] = "",
        *args,
        **kwargs,
    ):
        super().__init__()

        self.verbose = verbose

        detector["verbose"] = self.verbose
        self.detector = build_detection_backend(detector)
        is_frozen = detector.runtime.get("freeze", False) or detector.runtime.get("type") != "PytorchRuntime"
        self._detection_mode = "predict" if is_frozen else "loss"

        if isinstance(self.detector, UltralyticsDetectionBackend) and analyzer is not None:
            print_log(
                "The Ultralytics detection backend produces no appearance features; action recognition "
                "(MART/GMART) is unavailable and has been disabled for this run.",
                logger="current",
                level=WARNING,
            )
            analyzer = None

        if validator is not None:
            validator = TRACKING.build(validator)
        self.validator = validator

        assigner["verbose"] = self.verbose
        if validator.__class__.__name__ == "AppearanceValidation" and assigner["stitching_algorithm"]["type"] == "ReIDBasedStitching":
            assigner["stitching_algorithm"]["reid_model"] = validator.re_identificator
        self._assigner = assigner
        self._init_association_step()

        if isinstance(batch_size, int) and batch_size > 0:
            self.batch_size = batch_size
        else:
            self.batch_size = 1

        if outputs is not None:
            outputs = filter_outputs(validator, assigner.stitching_algorithm, analyzer, outputs=outputs)
        self.result = Result(outputs=outputs)

        self.analyzer = analyzer
        self._analyzing = False
        if self.analyzer is not None:
            self.analyzer = MODELS.build(analyzer)
            self._analyzing = True

        assert isinstance(profile, str)
        self.profile = profile

    def _init_association_step(self):
        self.association_step = AssociationStep(**self._assigner)

    def set_outputs(self, outputs: Optional[List[dict]]) -> None:
        """Rebuild the output pipeline (e.g. to point at a new video's per-video paths)
        while keeping the detector/validator/analyzer/association state alive."""
        if outputs is not None:
            outputs = filter_outputs(
                self.validator,
                self.association_step.stitching_algorithm,
                self.analyzer if self._analyzing else None,
                outputs=outputs,
            )
        self.result = Result(outputs=outputs)

    # ------------------------------------------------------------------------------------
    # Multi-video (batch) support: reset or carry over the state between videos without
    # reloading the models, and checkpoint it.
    # ------------------------------------------------------------------------------------

    def _state_groups(self) -> dict:
        return {
            TRACKING_STATE: dict(association_step=self.association_step, validator=self.validator),
            ANALYZER_STATE: dict(analyzer=self.analyzer),
        }

    def _set_state_group(self, group: str, objs: dict) -> None:
        if group == TRACKING_STATE:
            self.association_step = objs["association_step"]
            self.validator = objs["validator"]
        else:
            self.analyzer = objs["analyzer"]

    def capture_pristine_state(self) -> None:
        """Remember the state of the freshly built tracker (call before tracking anything), so
        ``start_new_video(keep_identities=False)`` can bring it back without reloading the models."""
        self._pristine = {group: StateSnapshot(objs) for group, objs in self._state_groups().items()}

    def _require_pristine(self) -> dict:
        pristine = getattr(self, "_pristine", None)
        if pristine is None:
            raise RuntimeError("capture_pristine_state() must be called right after building the tracker.")
        return pristine

    def start_new_video(self, outputs: Optional[List[dict]], keep_identities: bool, label: Optional[str] = None) -> None:
        """Prepare the tracker for the next video of a batch, keeping the models loaded.

        Args:
            outputs: the output configs of the new video (its per-video paths).
            keep_identities: True when the new video continues the previous one (shared-tracker
                mode): tracks, IDs and memories carry over and the continuity check is armed.
                False for an independent video: the state is reset to the pristine one.
            label: names the transition in the continuity-check messages.
        """
        if keep_identities:
            self.association_step.rebase_for_new_video(label)
        else:
            for group, snapshot in self._require_pristine().items():
                self._set_state_group(group, snapshot.restore())
        self.set_outputs(outputs)

    @property
    def continuity_report(self) -> Optional[dict]:
        """Outcome of the continuity check of the current video (shared-tracker mode)."""
        return getattr(self.association_step, "last_continuity_report", None)

    def save_state(self, base: str) -> None:
        """Checkpoint the tracker's state (not its models) to ``<base>.<group>.pkl``."""
        for group, objs in self._state_groups().items():
            payload, _ = dumps(objs)
            save_state_file(state_file(base, group), group, payload)

    def load_state(self, base: str) -> None:
        """Restore a state saved by ``save_state`` (or by a pipelined tracker) into this tracker."""
        for group, snapshot in self._require_pristine().items():
            path = state_file(base, group)
            payload = load_state_file(path, group)
            if payload is None:
                raise FileNotFoundError(f"Missing tracker state file: {path}")
            self._set_state_group(group, snapshot.restore_from(payload))

    def forward(self, mode: Optional[str] = "predict", *args, **kwargs) -> Any:
        if mode == "predict":
            return self.predict(*args, **kwargs)
        elif mode == "loss":
            return self.loss(*args, **kwargs)
        else:
            raise RuntimeError(f'Invalid mode "{mode}". ' "Only supports loss and predict mode.")

    def train(self, mode: bool = True):
        train_detector = self._detection_mode == "loss" and mode
        self.detector.train(train_detector)
        if isinstance(self.association_step.tracking_algorithm, nn.Module):
            self.association_step.tracking_algorithm.train(mode)
        if isinstance(self.analyzer, nn.Module) and self._analyzing:
            self.analyzer.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def loss(self, inputs: List[torch.Tensor], data_samples: List[PoseDataSample]) -> dict:
        losses = dict()
        batched_outputs = []
        for seq_inputs, seq_data_samples in zip(inputs, data_samples):
            seq_outputs = self.detector(inputs=seq_inputs, data_samples=seq_data_samples, mode=self._detection_mode)
            self._maybe_update_losses(losses, seq_outputs)
            output = self._process_sequence(
                seq_outputs,
                seq_data_samples,
                losses=losses,
                remove_gt_instances=True,
                remove_pred_instances=True,
            )
            if self._analyzing:
                batched_outputs.append(output)
        if self._analyzing:
            outputs = self.analyzer.loss(inputs=batched_outputs, data_samples=data_samples)
            self._maybe_update_losses(losses, outputs)
        return losses

    def val_step(self, data_samples: Union[dict, tuple, list], *args, **kwargs) -> list:
        return self.test_step(data_samples=data_samples, *args, **kwargs)

    def test_step(self, data_samples: Union[dict, tuple, list], *args, **kwargs) -> list:
        batched_outputs = []
        inputs = data_samples["inputs"]
        data_samples = data_samples["data_samples"]
        for seq_inputs, seq_data_samples in zip(inputs, data_samples):
            outputs = self.detector(inputs=seq_inputs, data_samples=seq_data_samples, mode="predict")
            output = self._process_sequence(
                outputs,
                seq_data_samples,
                losses=None,
                remove_gt_instances=True,
            )
            if self._analyzing:
                batched_outputs.append(output)
        if self._analyzing:
            action_preds, action_embds = self.analyzer.test_step(batched_outputs)
            output.pred_track_instances.update(dict(action_preds=action_preds, action_embds=action_embds))
            return [output]
        return batched_outputs

    def predict(self, video: VideoReader, save: bool = True, reset_after_save: bool = False) -> Result:
        assert isinstance(video, VideoReader)

        total_frames = len(video)
        t0 = perf_counter()
        batch_tracking(
            video=video,
            detector=self.detector,
            batch_size=self.batch_size,
            result=self.result,
            association_step=self.association_step,
            validator=self.validator,
            analyzer=self.analyzer,
            verbose=self.verbose,
            profile=self.profile,
        )
        if self.verbose:
            display_latency(
                np.array([perf_counter() - t0]) / total_frames,
                "Tracking Latency",
                buffer_size=0,
                precision=4,
            )
        if save:
            self.result.save()
        if reset_after_save:
            self.result.reset()
        return self.result

    def _process_sequence(
        self,
        detections,
        data_samples,
        losses=None,
        remove_gt_instances=False,
        remove_pred_instances=False,
        remove_pred_track_instances=False,
    ):
        self._init_association_step()
        self._load_predictions(detections, data_samples)
        for seq_data_sample in data_samples:
            output = self.association_step.associate(data_sample=seq_data_sample)
            if isinstance(losses, dict):
                self._maybe_update_losses(losses, output)
            if self._analyzing:
                output = self.analyzer.data_preprocessor(dict(data_samples=output))
            if remove_gt_instances and hasattr(output, "gt_instances"):
                del output.gt_instances
                del output.gt_instance_labels
            if remove_pred_instances:
                del output.pred_instances
            if remove_pred_track_instances:
                del output.pred_track_instances
        return output

    @staticmethod
    def _slim_down_output(output: dict):
        pass  # TODO enlàve TOUTE ce qui ne sert pas dans le analyzer!

    @staticmethod
    def _maybe_update_losses(losses, outputs):
        if isinstance(outputs, dict):
            for k, v in outputs.items():
                if "loss" in k and isinstance(v, torch.Tensor) and v.requires_grad:
                    if k in losses:
                        losses[k] = losses[k] + v
                    else:
                        losses[k] = v

    @staticmethod
    def _load_predictions(outputs: List[dict], data_samples: List[PoseDataSample]) -> Tuple:
        assert len(outputs) == len(data_samples)
        for output, data_sample in zip(outputs, data_samples):
            assert output["img_id"] == data_sample.img_id and output["seq_id"] == data_sample.seq_id
            data_sample.pred_instances = output["pred_instances"]


def _wait_for(event, alive=None, what: str = "", poll: float = 1.0) -> None:
    """Wait for a multiprocessing event, failing fast if the worker process(es) died meanwhile."""
    while not event.wait(poll):
        if alive is not None and not alive():
            raise RuntimeError(f"A PrecisionTrack worker process stopped unexpectedly while {what}.")


class SharedFrameBatch:
    def __init__(self, shape: Tuple, input_is_loaded):
        self.shape = shape
        self.B, self.H, self.W, self.C = shape
        self.nbytes = 2 * np.prod(shape)

        self.shm = shared_memory.SharedMemory(create=True, size=self.nbytes)
        self.frames_np = np.ndarray((2, self.B, self.H, self.W, self.C), dtype=np.uint8, buffer=self.shm.buf)

        self.shm_indices = shared_memory.SharedMemory(create=True, size=2 * self.B * np.dtype(np.uint64).itemsize)
        self.indices_np = np.ndarray((2, self.B), dtype=np.uint64, buffer=self.shm_indices.buf)

        self.input_is_loaded = input_is_loaded
        # Optional callable telling whether the consuming processes are still alive, so a crash
        # surfaces as an error instead of an endless wait.
        self.alive = None

        self.fill_status = [0, 0]
        self.running_batch = 0

    def _wait_loaded(self):
        _wait_for(self.input_is_loaded, self.alive, "tracking a video")
        self.input_is_loaded.clear()

    def is_full(self):
        return self.fill_status[self.running_batch] / self.B == 1

    def update(self, frame_idx: int, frame: np.ndarray, send_pipe):
        rel_idx = frame_idx % self.B
        if self.is_full():
            assert rel_idx == 0
            send_pipe.send((self.running_batch, self.B))
            self._wait_loaded()
            self.fill_status[self.running_batch] = 0
            self.running_batch = 1 if self.running_batch == 0 else 0
        self.frames_np[self.running_batch, rel_idx, ...] = frame
        self.indices_np[self.running_batch, rel_idx, ...] = frame_idx
        self.fill_status[self.running_batch] += 1

    def send_remaining(self, send_pipe):
        send_pipe.send((self.running_batch, self.fill_status[self.running_batch]))
        self._wait_loaded()

    def reset_fill(self):
        """Reset the fill counters so the buffer can stream a new video from scratch."""
        self.fill_status = [0, 0]
        self.running_batch = 0

    def close(self):
        for shm in [self.shm, self.shm_indices]:
            shm.close()
            try:
                shm.unlink()
            except FileNotFoundError:
                pass


def _load_initial_state(pristine: StateSnapshot, initial_state: str, group: str) -> dict:
    path = state_file(initial_state, group)
    payload = load_state_file(path, group)
    if payload is None:
        raise FileNotFoundError(f"Missing tracker state file: {path}")
    return pristine.restore_from(payload)


def tracking_process(
    detector_cfg,
    assigner_cfg,
    shape,
    shm_name,
    shm_indices_name,
    input_pipe,
    input_is_loaded,
    tracking_ready,
    stop_tracking,
    ann_input_is_loaded,
    trk_output_connexion,
    validator_cfg=None,
    outout_cfg=None,
    verbose=False,
    events=None,
    batch_mode=False,
    initial_state=None,
):
    detector_cfg["verbose"] = verbose
    detector = build_detection_backend(detector_cfg)

    assigner_cfg["verbose"] = verbose
    association_step = AssociationStep(**assigner_cfg)
    switches = None
    validator = None
    if validator_cfg is not None:
        validator = TRACKING.build(validator_cfg)

    # Multi-video (batch) mode: remember the pristine state to reset between independent videos
    # without reloading the models, and optionally resume from a checkpoint.
    pristine = None
    if batch_mode:
        pristine = StateSnapshot(dict(association_step=association_step, validator=validator))
        if initial_state is not None:
            objs = _load_initial_state(pristine, initial_state, TRACKING_STATE)
            association_step, validator = objs["association_step"], objs["validator"]

    result = Result(outputs=outout_cfg)  # TODO refactor the result saving pipeline # noqa

    B, H, W, C = shape

    existing_shm = shared_memory.SharedMemory(name=shm_name)
    frames_np = np.ndarray((2, B, H, W, C), dtype=np.uint8, buffer=existing_shm.buf)

    shm_indices = shared_memory.SharedMemory(name=shm_indices_name)
    indices_np = np.ndarray((2, B), dtype=np.uint64, buffer=shm_indices.buf)

    tracking_ready.set()
    try:
        while not stop_tracking.is_set():
            if input_pipe.poll():
                batch_idx, info = input_pipe.recv()
                if batch_idx >= 0:
                    batch_size = info
                    frames = [frames_np[batch_idx, i, ...] for i in range(batch_size)]
                    indices = indices_np[batch_idx, :batch_size].tolist()
                    input_is_loaded.set()
                    outputs = detector(inputs=frames, data_samples=indices)
                    for i, output in enumerate(outputs):
                        output["img"] = frames[i]
                        output = association_step(output, switches)
                        if validator is not None:
                            frame = frames_np[batch_idx, i, ...]
                            if validator._frame_size is None:
                                validator.frame_size = frame.shape[:2]
                            output, switches = validator(frame, output)
                        trk_output_connexion.send(output)
                        ann_input_is_loaded.wait()
                        ann_input_is_loaded.clear()
                        # result(output)
                elif batch_idx == _END_VIDEO:
                    # End of a video (batch mode): the analyzing process saves the video's outputs
                    # (the marker travels behind all its in-flight outputs), then the state is
                    # optionally checkpointed.
                    input_is_loaded.set()
                    trk_output_connexion.send((VIDEO_END, info))
                    ann_input_is_loaded.wait()
                    ann_input_is_loaded.clear()
                    if info.get("state_base"):
                        payload, _ = dumps(dict(association_step=association_step, validator=validator))
                        save_state_file(state_file(info["state_base"], TRACKING_STATE), TRACKING_STATE, payload)
                    if events is not None:
                        events.put(("tracking_video_end", dict(continuity=association_step.last_continuity_report)))
                elif batch_idx == _BEGIN_VIDEO:
                    # Start of the next video (batch mode): either carry the state over (one
                    # recording split into consecutive videos) or reset it (independent videos).
                    input_is_loaded.set()
                    if info.get("keep_identities"):
                        association_step.rebase_for_new_video(info.get("label"))
                    else:
                        if pristine is None:
                            raise RuntimeError("Resetting the tracker between videos requires batch_mode=True.")
                        objs = pristine.restore()
                        association_step, validator = objs["association_step"], objs["validator"]
                    switches = None
                    trk_output_connexion.send((VIDEO_BEGIN, info))
                    ann_input_is_loaded.wait()
                    ann_input_is_loaded.clear()
                elif batch_idx == _CLOSE:
                    input_is_loaded.set()
                    trk_output_connexion.send(None)
    except Exception:
        trace = traceback.format_exc()
        print(f"[tracking_process] CRASHED:\n{trace}", flush=True)
        if events is not None:
            events.put(("error", f"[tracking_process] {trace}"))
        # Unblock the main process if it is waiting for input_is_loaded
        if not input_is_loaded.is_set():
            input_is_loaded.set()
        # Send sentinel so analyzing_process can shut down cleanly
        try:
            trk_output_connexion.send(None)
        except Exception:
            pass

    # result.save()
    for shm in [existing_shm, shm_indices]:
        shm.close()
    tracking_ready.clear()


def analyzing_process(
    ann_input_connexion,
    ann_input_is_loaded,
    analyzer_ready,
    analyzer_cfg=None,
    outout_cfg=None,
    save=True,
    ann_ctrl_connexion=None,
    save_done=None,
    events=None,
    batch_mode=False,
    initial_state=None,
):
    analyzer = analyzer_cfg
    if analyzer is not None:
        analyzer = MODELS.build(analyzer_cfg)

    pristine = None
    if batch_mode:
        pristine = StateSnapshot(dict(analyzer=analyzer))
        if initial_state is not None:
            analyzer = _load_initial_state(pristine, initial_state, ANALYZER_STATE)["analyzer"]

    result = Result(outputs=outout_cfg)

    analyzer_ready.set()

    while True:
        if ann_input_connexion.poll():
            try:
                output = ann_input_connexion.recv()
            except EOFError:
                print("[analyzing_process] pipe closed unexpectedly (tracking_process likely crashed).", flush=True)
                break
            ann_input_is_loaded.set()
            if isinstance(output, tuple) and len(output) == 2 and output[0] in (VIDEO_END, VIDEO_BEGIN):
                kind, info = output
                try:
                    if kind == VIDEO_END:
                        # Save the video's outputs; nothing is left to save at shutdown.
                        if save:
                            result.save()
                        result = Result(outputs=None)
                        if info.get("state_base"):
                            payload, _ = dumps(dict(analyzer=analyzer))
                            save_state_file(state_file(info["state_base"], ANALYZER_STATE), ANALYZER_STATE, payload)
                    else:
                        new_outputs_cfg = ann_ctrl_connexion.recv() if ann_ctrl_connexion is not None else None
                        result = Result(outputs=new_outputs_cfg)
                        if not info.get("keep_identities"):
                            if pristine is None:
                                raise RuntimeError("Resetting the analyzer between videos requires batch_mode=True.")
                            analyzer = pristine.restore()["analyzer"]
                except Exception:
                    trace = traceback.format_exc()
                    print(f"[analyzing_process] {kind} failed:\n{trace}", flush=True)
                    if events is not None:
                        events.put(("error", f"[analyzing_process] {trace}"))
                if save_done is not None:
                    save_done.set()
            elif output is not None:
                if analyzer is not None:
                    try:
                        output = analyzer.predict(output)
                    except Exception:
                        print(f"[analyzing_process] analyzer.predict failed:\n{traceback.format_exc()}", flush=True)
                result(output)
            else:
                break
    if save:
        result.save()  # TODO refactor the result saving pipeline
    analyzer_ready.clear()


class PipelinedTracker:
    def __init__(
        self,
        detector: Config,
        assigner: Config,
        expected_resolution: Tuple,
        validator: Optional[Config] = None,
        analyzer: Optional[Config] = None,
        outputs: Optional[List[dict]] = None,
        verbose: Optional[bool] = True,
        batch_size: Optional[int] = 1,
        batch_mode: Optional[bool] = False,
        initial_state: Optional[str] = None,
        *args,
        **kwargs,
    ):
        """Tracker running detection/association and action analysis in two worker processes,
        fed by the main process.

        Args:
            batch_mode: Enable multi-video use (``begin_video``/``end_video``): the models stay
                loaded across videos, and the state can be reset or carried over between them.
            initial_state: In batch mode, a checkpoint (base path, see ``end_video``) to resume
                from instead of the pristine state.
        """
        super().__init__()

        self.expected_resolution = expected_resolution
        shape = (batch_size,) + self.expected_resolution

        # Kept so per-video outputs can be re-filtered/re-split in batch mode.
        self._filter_validator = validator
        self._filter_stitching = assigner.stitching_algorithm
        self._filter_analyzer = analyzer

        self.stop_tracking = mp.Event()
        self.main_connexion, tracking_input_connexion = mp.Pipe()
        self.input_is_loaded = mp.Event()
        self.tracking_ready = mp.Event()

        trk_output_connexion, ann_input_connexion = mp.Pipe()
        ann_input_is_loaded = mp.Event()
        self.analyzer_ready = mp.Event()

        # Batch (multi-video) machinery: a control pipe to hand the next video's output cfg to the
        # analyzing process, an event signalling it is done with a boundary, and an event queue
        # bringing results (continuity checks) and errors back from the workers.
        self.ann_ctrl_main, ann_ctrl_child = mp.Pipe()
        self.save_done = mp.Event()
        self.events = mp.Queue()
        initial_state = str(initial_state) if initial_state is not None else None

        self.shared_batch = SharedFrameBatch(shape, self.input_is_loaded)

        outputs, timestamps_output = self._split_timestamps(outputs)
        self.timestamps_output = OUTPUTS.build(timestamps_output) if timestamps_output else None

        self.tracking = mp.Process(
            target=tracking_process,
            args=(
                detector,
                assigner,
                shape,
                self.shared_batch.shm.name,
                self.shared_batch.shm_indices.name,
                tracking_input_connexion,
                self.input_is_loaded,
                self.tracking_ready,
                self.stop_tracking,
                ann_input_is_loaded,
                trk_output_connexion,
                validator,
                outputs,
                verbose,
            ),
            kwargs=dict(events=self.events, batch_mode=batch_mode, initial_state=initial_state),
        )
        self.tracking.start()
        _wait_for(self.tracking_ready, self.tracking.is_alive, "loading the tracking models")

        self.analyzing = mp.Process(
            target=analyzing_process,
            args=(
                ann_input_connexion,
                ann_input_is_loaded,
                self.analyzer_ready,
                analyzer,
                outputs,
                True,
                ann_ctrl_child,
                self.save_done,
            ),
            kwargs=dict(events=self.events, batch_mode=batch_mode, initial_state=initial_state),
        )
        self.analyzing.start()
        _wait_for(self.analyzer_ready, self.analyzing.is_alive, "loading the analysis models")
        self.shared_batch.alive = self._workers_alive
        self._closed = False

    def _workers_alive(self) -> bool:
        return self.tracking.is_alive() and self.analyzing.is_alive()

    def _split_timestamps(self, outputs: Optional[List[dict]]) -> Tuple[Optional[List[dict]], Optional[dict]]:
        """Apply output filtering and split the ``CsvTimestamps`` cfg (handled in the main
        process) from the rest (handled in the analyzing process)."""
        if outputs is None:
            return None, None
        outputs = filter_outputs(self._filter_validator, self._filter_stitching, self._filter_analyzer, outputs=outputs)
        timestamps_output = None
        filtered_outputs = []
        for output_cfg in outputs:
            if output_cfg.get("type") == "CsvTimestamps":
                timestamps_output = output_cfg
            else:
                filtered_outputs.append(output_cfg)
        return (filtered_outputs if filtered_outputs else None), timestamps_output

    def _assert_resolution(self, video: VideoReader) -> None:
        res = (video.resolution[1], video.resolution[0], 3)
        if res != self.expected_resolution:
            raise ValueError(
                "A PipelinedTracker requires a constant resolution across the videos it streams. "
                f"Expected {self.expected_resolution}, got {res} for this video."
            )

    def _raise_worker_errors(self) -> None:
        """Raise the first error reported by a worker process, if any (other events are kept)."""
        pending = []
        error = None
        while True:
            try:
                event = self.events.get_nowait()
            except Exception:
                break
            if event[0] == "error" and error is None:
                error = event[1]
            else:
                pending.append(event)
        self._pending_events = getattr(self, "_pending_events", []) + pending
        if error is not None:
            raise RuntimeError(f"A PrecisionTrack worker process failed:\n{error}")

    def _next_event(self, kind: str, what: str) -> dict:
        pending = getattr(self, "_pending_events", [])
        for i, event in enumerate(pending):
            if event[0] == kind:
                return pending.pop(i)[1]
        while True:
            try:
                event = self.events.get(timeout=1.0)
            except Exception:
                if not self._workers_alive():
                    raise RuntimeError(f"A PrecisionTrack worker process stopped unexpectedly while {what}.")
                continue
            if event[0] == "error":
                raise RuntimeError(f"A PrecisionTrack worker process failed:\n{event[1]}")
            if event[0] == kind:
                return event[1]
            pending.append(event)
            self._pending_events = pending

    def stream(self, video: VideoReader) -> None:
        """Stream a single video through the pipeline. Does NOT tear down the child processes,
        so it can be called repeatedly (with ``end_video``/``begin_video`` in between) in batch
        mode. Call ``close()`` when done. For a one-shot, use ``__call__``."""
        self._assert_resolution(video)
        fps = video.fps
        try:
            for i, frame in tqdm(enumerate(video), total=len(video)):
                assert frame.shape == self.expected_resolution
                if self.timestamps_output is not None:
                    self.timestamps_output(dict(img_id=i, fps=fps))
                self.shared_batch.update(i, frame, self.main_connexion)
            self.shared_batch.send_remaining(self.main_connexion)
            if self.timestamps_output is not None:
                self.timestamps_output.save()
        except Exception:
            error_trace = traceback.format_exc()  # TODO log
            print(error_trace)
            raise

    def set_timestamps_output(self, timestamps_cfg: Optional[dict]) -> None:
        """Re-point the main-process timestamps output at a new video's per-video path."""
        self.timestamps_output = OUTPUTS.build(timestamps_cfg) if timestamps_cfg else None

    def end_video(self, state_base: Optional[str] = None) -> dict:
        """Batch mode: flush the current video. Its outputs are saved once this returns and, if
        ``state_base`` is given, the tracker's state is checkpointed to ``<state_base>.*.pkl``.

        Returns:
            dict: ``continuity``, the outcome of the video's continuity check (or None).
        """
        self.save_done.clear()
        self.main_connexion.send((_END_VIDEO, dict(state_base=str(state_base) if state_base else None)))
        _wait_for(self.input_is_loaded, self._workers_alive, "finishing a video")
        self.input_is_loaded.clear()
        _wait_for(self.save_done, self._workers_alive, "saving a video's outputs")
        self.save_done.clear()
        info = self._next_event("tracking_video_end", "finishing a video")
        self._raise_worker_errors()
        return info

    def begin_video(self, outputs: Optional[List[dict]], keep_identities: bool, label: Optional[str] = None) -> None:
        """Batch mode: prepare the next video. ``keep_identities`` carries the state over (the
        video continues the previous one); otherwise the state is reset to the pristine one."""
        next_outputs, next_timestamps = self._split_timestamps(outputs)
        self.set_timestamps_output(next_timestamps)

        self.save_done.clear()
        self.main_connexion.send((_BEGIN_VIDEO, dict(keep_identities=bool(keep_identities), label=label)))
        _wait_for(self.input_is_loaded, self._workers_alive, "starting a video")
        self.input_is_loaded.clear()
        self.ann_ctrl_main.send(next_outputs)
        _wait_for(self.save_done, self._workers_alive, "starting a video")
        self.save_done.clear()
        self._raise_worker_errors()

        # Ready the shared frame buffer for a fresh (img_id 0-based) video.
        self.shared_batch.reset_fill()

    def close(self) -> None:
        """Tear down the child processes and free the shared memory. Triggers the final
        video's save inside the analyzing process (unless ``end_video`` already saved it)."""
        if self._closed:
            return
        self._closed = True
        try:
            if self._workers_alive():
                self.main_connexion.send((_CLOSE, -1))
                _wait_for(self.input_is_loaded, self._workers_alive, "closing")
                self.input_is_loaded.clear()
        except RuntimeError:
            pass
        self.stop_tracking.set()
        trk_cleared = wait_until_clear(self.tracking_ready, timeout=60)
        an_cleared = wait_until_clear(self.analyzer_ready, timeout=60)
        for lbl, cleared in zip(["Tracking", "Analyzer"], [trk_cleared, an_cleared]):
            if not cleared:
                print_log(f"{lbl} process was not closed properly.", level=WARNING)

        for step in [self.tracking, self.analyzing]:
            step.join(timeout=60)
            if step.is_alive():
                step.terminate()
                step.join()

        self.shared_batch.close()

    def __call__(self, video: VideoReader) -> None:
        """One-shot: track a single video and tear everything down (legacy behavior)."""
        try:
            self.stream(video)
        except Exception:
            pass  # already logged in stream(); teardown still runs below
        finally:
            self.close()
