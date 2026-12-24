"""Tests for the batch-tracking building blocks: video collection and ordering, resume planning,
runtime-free state snapshots, the shared-tracker continuity check and the video prefetcher."""

import os
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from addict import Dict
from mmengine import Config

from precision_track.apis import batch_progress as bp
from precision_track.apis.association_step import AssociationStep
from precision_track.apis.state import StateSnapshot, dumps, load_state_file, loads, save_state_file, state_file
from precision_track.models.runtimes.base import BaseRuntime
from precision_track.utils.io import VideoReader
from precision_track.utils.video_prefetch import VideoPrefetcher, prefetch_capacity

ROOT = os.path.join(os.getcwd(), "tests")
VIDEO_EXTS = [".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg"]


def touch(path: Path, content: bytes = b"x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


# ------------------------------------------------------------------------------------------------
# Collecting and ordering the videos
# ------------------------------------------------------------------------------------------------


def test_natural_order_and_hidden_files(tmp_path):
    for name in ["part10.mp4", "part2.mp4", "part1.MP4", ".part3.mp4", "._part4.mp4", "notes.txt"]:
        touch(tmp_path / name)
    touch(tmp_path / "sub" / "part5.avi")
    touch(tmp_path / ".hidden_dir" / "part6.avi")

    names = [p.name for p in bp.collect_directory_videos(tmp_path, VIDEO_EXTS)]
    assert names == ["part1.MP4", "part2.mp4", "part10.mp4"]

    names = [p.name for p in bp.collect_directory_videos(tmp_path, VIDEO_EXTS, recursive=True)]
    assert names == ["part1.MP4", "part2.mp4", "part10.mp4", "part5.avi"]


def test_videos_list_parsing(tmp_path):
    touch(tmp_path / "videos" / "b.mp4")
    absolute = touch(tmp_path / "elsewhere" / "a.mp4")
    list_file = tmp_path / "videos" / "list.txt"
    list_file.write_text(f"# my batch\n\nb.mp4   # relative to the list\n{absolute}\n../videos/c.mp4\n")

    videos = bp.parse_videos_list(list_file)
    assert videos == [tmp_path / "videos" / "b.mp4", absolute, tmp_path / "videos" / "c.mp4"]  # order kept, c may not exist yet

    list_file.write_text("b.mp4\n./b.mp4\n")
    with pytest.raises(ValueError, match="already listed"):
        bp.parse_videos_list(list_file)

    with pytest.raises(FileNotFoundError):
        bp.parse_videos_list(tmp_path / "missing.txt")


def test_stem_collisions():
    videos = [Path("/d1/cam1.mp4"), Path("/d2/cam1.avi"), Path("/d1/cam2.mp4")]
    assert bp.find_stem_collisions(videos) == {"cam1": [Path("/d1/cam1.mp4"), Path("/d2/cam1.avi")]}


# ------------------------------------------------------------------------------------------------
# Resume planning
# ------------------------------------------------------------------------------------------------


def _batch(tmp_path, n=3):
    videos = [touch(tmp_path / "videos" / f"part{i + 1}.mp4", f"video{i}".encode()) for i in range(n)]
    out_dirs = [tmp_path / "out" / v.stem for v in videos]
    return videos, out_dirs


def _complete(videos, out_dirs, i, mode, previous=None, cfg_hash="h", with_state=True):
    if with_state:
        touch(Path(str(bp.state_base(out_dirs[i])) + ".tracking.pkl"))
    bp.write_marker(out_dirs[i], videos[i], mode, previous, cfg_hash, frames=10, seconds=1.0)


def test_resume_fresh_mode(tmp_path):
    videos, out_dirs = _batch(tmp_path)
    plan = bp.plan_resume(videos, out_dirs, bp.FRESH, "h")
    assert plan.todo == [0, 1, 2] and plan.done == []

    _complete(videos, out_dirs, 0, bp.FRESH)
    _complete(videos, out_dirs, 2, bp.FRESH, cfg_hash="other")
    plan = bp.plan_resume(videos, out_dirs, bp.FRESH, "h")
    assert plan.todo == [1] and plan.done == [0, 2]
    assert any("different configuration" in note for note in plan.notes)

    # A replaced video no longer matches its marker.
    time.sleep(0.01)
    videos[0].write_bytes(b"re-exported video")
    assert bp.plan_resume(videos, out_dirs, bp.FRESH, "h").todo == [0, 1]

    assert bp.plan_resume(videos, out_dirs, bp.FRESH, "h", force=True).todo == [0, 1, 2]


def test_resume_shared_mode_chain(tmp_path):
    videos, out_dirs = _batch(tmp_path)
    _complete(videos, out_dirs, 0, bp.SHARED)
    _complete(videos, out_dirs, 1, bp.SHARED, previous=videos[0])

    plan = bp.plan_resume(videos, out_dirs, bp.SHARED, "h")
    assert plan.done == [0, 1] and plan.todo == [2]
    assert plan.resume_state == bp.state_base(out_dirs[1])

    # Markers of fresh-mode runs do not form a chain.
    assert bp.plan_resume(videos, out_dirs, bp.FRESH, "h").done == [0, 1]
    _complete(videos, out_dirs, 0, bp.FRESH)
    plan = bp.plan_resume(videos, out_dirs, bp.SHARED, "h")
    assert plan.done == [] and plan.resume_state is None


def test_resume_shared_mode_broken_chain_and_missing_state(tmp_path):
    videos, out_dirs = _batch(tmp_path)
    _complete(videos, out_dirs, 0, bp.SHARED)
    _complete(videos, out_dirs, 1, bp.SHARED, previous=videos[2])  # tracked after another video
    plan = bp.plan_resume(videos, out_dirs, bp.SHARED, "h")
    assert plan.done == [0] and plan.todo == [1, 2]
    assert any("different video" in note for note in plan.notes)

    videos, out_dirs = _batch(tmp_path / "b")
    _complete(videos, out_dirs, 0, bp.SHARED)
    _complete(videos, out_dirs, 1, bp.SHARED, previous=videos[0], with_state=False)
    plan = bp.plan_resume(videos, out_dirs, bp.SHARED, "h")
    assert plan.done == [0] and plan.resume_state == bp.state_base(out_dirs[0])
    assert any("missing" in note for note in plan.notes)

    bp.remove_marker(out_dirs[0])
    assert bp.plan_resume(videos, out_dirs, bp.SHARED, "h").todo == [0, 1, 2]


def test_batch_progress_eta():
    progress = bp.BatchProgress(1000)
    assert progress.eta is None and "after the first video" in progress.summary()
    progress.add(250, 5.0)
    assert progress.fps == pytest.approx(50)
    assert progress.eta == pytest.approx(15)
    assert progress.summary() == "batch 25% | 50 fps | ETA 15s"
    assert bp.format_duration(3725) == "1h02m"


# ------------------------------------------------------------------------------------------------
# State snapshots without runtimes
# ------------------------------------------------------------------------------------------------


class FakeRuntime(BaseRuntime):
    def __init__(self, checkpoint):
        super().__init__(checkpoint=checkpoint, device="cpu")
        self.weights = torch.arange(1000.0)  # stands for a heavy model

    def predict(self, inputs, data_samples):
        return inputs

    def loss(self, inputs, data_samples):
        return {}

    def tensor(self, inputs, data_samples):
        return {}

    def _assert_runtime(self):
        pass


class Holder:
    def __init__(self, runtime):
        self.runtime = runtime
        self.memory = {"tracks": [1, 2, 3], "embedding": torch.ones(4)}


def test_state_snapshot_keeps_runtimes_out(tmp_path):
    runtime = FakeRuntime("model.onnx")
    validator, stitching = Holder(runtime), Holder(runtime)  # two holders sharing one runtime
    payload, runtimes = dumps(dict(validator=validator, stitching=stitching))

    assert list(runtimes.values()) == [runtime]
    assert len(payload) < runtime.weights.numel() * 4  # the model's weights are not in the payload

    restored = loads(payload, runtimes)
    assert restored["validator"] is not validator
    assert restored["validator"].runtime is runtime  # re-linked, not copied
    assert restored["stitching"].runtime is runtime
    assert restored["validator"].memory["tracks"] == [1, 2, 3]

    snapshot = StateSnapshot(dict(validator=validator))
    validator.memory["tracks"].append(4)  # state evolves after the snapshot
    assert snapshot.restore()["validator"].memory["tracks"] == [1, 2, 3]
    assert snapshot.restore()["validator"] is not snapshot.restore()["validator"]

    # Round trip through a file, re-linked to the runtimes of another (here: the same) tracker.
    base = tmp_path / "tracker_state"
    save_state_file(state_file(base, "tracking"), "tracking", dumps(dict(validator=validator))[0])
    assert state_file(base, "tracking").name == "tracker_state.tracking.pkl"
    data = load_state_file(state_file(base, "tracking"), "tracking")
    assert snapshot.restore_from(data)["validator"].memory["tracks"] == [1, 2, 3, 4]
    assert load_state_file(state_file(base, "analyzer"), "analyzer") is None
    with pytest.raises(ValueError):
        load_state_file(state_file(base, "tracking"), "analyzer")


def test_state_snapshot_refuses_unknown_runtime():
    payload, _ = dumps(Holder(FakeRuntime("a.onnx")))
    other = dumps(Holder(FakeRuntime("b.onnx")))[1]
    with pytest.raises(Exception, match="not loaded by the current tracker"):
        loads(payload, other)


# ------------------------------------------------------------------------------------------------
# Continuity check (shared-tracker mode)
# ------------------------------------------------------------------------------------------------


@pytest.fixture
def association_step():
    cfg = Config.fromfile(os.path.join(ROOT, "configs/tracking.py"))
    return AssociationStep(**cfg.assigner, continuity_window=3)


def _end_of_video(step, n_tracks, last_frame=99):
    step.tracks = {i: Dict(frame_ids=deque([last_frame], maxlen=5), tentative=False) for i in range(n_tracks)}
    step.tracks[100] = Dict(frame_ids=deque([last_frame], maxlen=5), tentative=True)  # not carried: tentative
    step.tracks[101] = Dict(frame_ids=deque([last_frame - 10], maxlen=5), tentative=False)  # not carried: lost


def _simulate_new_video(step, recovered, new_ids, frames=3):
    for frame in range(frames):
        for i in recovered:
            step.tracks[i]["frame_ids"].append(frame)
        for i in new_ids:
            step.tracks.setdefault(i, Dict(frame_ids=deque([frame], maxlen=5), tentative=True))
        step._check_continuity()


def test_continuity_ok(association_step):
    _end_of_video(association_step, 10)
    association_step.rebase_for_new_video("a -> b")
    _simulate_new_video(association_step, recovered=range(10), new_ids=[])
    report = association_step.last_continuity_report
    assert report["status"] == "ok" and report["carried"] == 10 and report["recovered"] == 10
    assert association_step._continuity is None  # evaluated once


def test_continuity_warns_on_broken_associations(association_step):
    _end_of_video(association_step, 10)
    association_step.rebase_for_new_video("a -> c")
    _simulate_new_video(association_step, recovered=range(9), new_ids=[200])  # one lost, one new
    report = association_step.last_continuity_report
    assert report["status"] == "warning" and report["recovered"] == 9 and report["new_ids"] == 1
    assert report["label"] == "a -> c"

    _end_of_video(association_step, 10)
    association_step.rebase_for_new_video()
    _simulate_new_video(association_step, recovered=range(5), new_ids=[])  # most lost
    assert association_step.last_continuity_report["status"] == "warning"


def test_continuity_tolerates_occlusions_and_newcomers(association_step):
    _end_of_video(association_step, 10)
    association_step.rebase_for_new_video()
    _simulate_new_video(association_step, recovered=range(9), new_ids=[])  # one occluded, no new ID
    assert association_step.last_continuity_report["status"] == "ok"

    _end_of_video(association_step, 0)
    association_step.tracks = {}
    association_step.rebase_for_new_video()
    _simulate_new_video(association_step, recovered=[], new_ids=[300])
    assert association_step.last_continuity_report["status"] == "skipped"


# ------------------------------------------------------------------------------------------------
# Read-ahead
# ------------------------------------------------------------------------------------------------


def _write_video(path: Path, n_frames: int, seed: int) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (32, 24))
    rng = np.random.default_rng(seed)
    for _ in range(n_frames):
        writer.write(rng.integers(0, 255, (24, 32, 3), dtype=np.uint8))
    writer.release()
    return path


def _meta(path):
    reader = VideoReader(str(path))
    return dict(width=reader.width, height=reader.height, fps=reader.fps, frames=len(reader))


def test_prefetcher_matches_video_reader(tmp_path):
    paths = [_write_video(tmp_path / f"v{i}.avi", n, i) for i, n in enumerate([7, 5, 6])]
    broken = touch(tmp_path / "broken.avi", b"not a video")
    with VideoPrefetcher(paths + [broken], [_meta(p) for p in paths] + [dict(width=1, height=1, fps=1, frames=1)], capacity=3) as prefetcher:
        first = prefetcher.next_video()
        assert isinstance(first, VideoReader) and len(first) == 7 and first.resolution == (32, 24)
        expected = list(VideoReader(str(paths[0])))
        frames = list(first)
        assert len(frames) == 7 and all(np.array_equal(a, b) for a, b in zip(frames, expected))
        assert first.read() is None and first.position == 7

        second = prefetcher.next_video()
        assert second.read() is not None
        second.close()  # abandoned mid-way (e.g. a failure): the rest of the video is skipped

        third = prefetcher.next_video()
        expected = [VideoReader(str(paths[2])).read()]
        assert np.array_equal(third.read(), expected[0])
        third.close()

        with pytest.raises(IOError):
            prefetcher.next_video().read()


def test_prefetch_capacity_is_bounded():
    assert prefetch_capacity((24, 32, 3), batch_size=4) == 8
    assert prefetch_capacity((2720, 2720, 3), batch_size=30) == 48  # 1 GiB of 22.2 MB frames
    assert prefetch_capacity((20000, 20000, 3), batch_size=30) == 2  # a frame larger than the budget
