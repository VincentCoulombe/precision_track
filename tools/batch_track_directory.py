import argparse
import multiprocessing as mp
import sys
import traceback
from logging import INFO, WARNING
from pathlib import Path
from time import perf_counter

import cv2
import yaml
from mmengine.logging import print_log
from track import build_video_config, decide_pipelined
from train_detection import str2bool

from precision_track import PipelinedTracker, Tracker
from precision_track.apis import batch_progress as bp
from precision_track.registry import TRACKING
from precision_track.utils import assert_user_configs_valid, refine_corrections_offline
from precision_track.utils.io import SUPPORTED_VIDEO_BACKEND
from precision_track.utils.paths import resolve_from_tools
from precision_track.utils.video_prefetch import VideoPrefetcher, prefetch_capacity

TOOL = "batch_track_directory"
USER_CONFIGS_PATH = "../configs/user_configs.yaml"


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Batch track many videos, running the full configured tracking pipeline on each. Re-running the same command resumes an interrupted batch."
        )
    )
    parser.add_argument("directory", nargs="?", default=None, help="Directory containing the videos to track (or use --videos-list).")
    parser.add_argument(
        "--videos-list",
        dest="videos_list",
        default=None,
        help=(
            "Text file listing the videos to track, one path per line (# for comments; relative paths are resolved "
            "from the file's directory). The videos are tracked in the order of the file."
        ),
    )
    parser.add_argument("--recursive", type=str2bool, default=False, help="Recurse into sub-directories. Default to False.")
    parser.add_argument(
        "--restart-tracker-instance",
        dest="restart_tracker_instance",
        type=str2bool,
        default=True,
        help=(
            "If True (default), every video is tracked independently (IDs restart per video). "
            "If False, the tracker spans all the videos so track IDs stay consistent across them "
            "(for one long recording split into consecutive sub-videos)."
        ),
    )
    parser.add_argument(
        "--force",
        type=str2bool,
        default=False,
        help="Re-track every video, including those already completed by a previous run. Default to False.",
    )
    args = parser.parse_args()
    if (args.directory is None) == (args.videos_list is None):
        parser.error("provide either a directory or --videos-list (exactly one of them).")
    return args


# ------------------------------------------------------------------------------------------------
# Inputs and pre-flight checks
# ------------------------------------------------------------------------------------------------


def collect_videos(args):
    if args.videos_list is not None:
        return bp.parse_videos_list(Path(args.videos_list))
    return bp.collect_directory_videos(Path(args.directory), SUPPORTED_VIDEO_BACKEND, recursive=args.recursive)


def probe_video(video: Path) -> dict:
    vcap = cv2.VideoCapture(str(video))
    try:
        if not vcap.isOpened():
            raise IOError("cannot be opened as a video")
        meta = dict(
            width=int(vcap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(vcap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=float(vcap.get(cv2.CAP_PROP_FPS)),
            frames=int(vcap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
    finally:
        vcap.release()
    if meta["frames"] <= 0 or meta["width"] <= 0 or meta["height"] <= 0:
        raise IOError("contains no readable frame")
    return meta


def preflight(videos, shared: bool, pipelined: bool):
    """Check every video before doing any work. Returns their metadata."""
    problems, metas = [], []
    for video in videos:
        if not video.is_file():
            problems.append(f"{video}: file not found")
            metas.append(None)
            continue
        try:
            metas.append(probe_video(video))
        except IOError as exc:
            problems.append(f"{video}: {exc}")
            metas.append(None)

    for stem, paths in bp.find_stem_collisions(videos).items():
        listed = ", ".join(str(p) for p in paths)
        problems.append(f"{listed}: same file name '{stem}', they would overwrite each other's outputs. Rename them.")

    if problems:
        raise SystemExit("Cannot start the batch:\n  - " + "\n  - ".join(problems))

    if shared and len(videos) > 1:
        first = metas[0]
        for video, meta in zip(videos[1:], metas[1:]):
            if (meta["width"], meta["height"]) != (first["width"], first["height"]):
                msg = (
                    f"{video.name} is {meta['width']}x{meta['height']}, but {videos[0].name} is {first['width']}x{first['height']}. "
                    "A tracker spanning several videos requires a constant resolution."
                )
                if pipelined:
                    raise SystemExit(msg)
                print_log(msg + " Proceeding, but ID continuity may be unreliable.", logger="current", level=WARNING)
            if abs(meta["fps"] - first["fps"]) > 1e-3:
                print_log(
                    f"{video.name} runs at {meta['fps']:.3f} fps, but {videos[0].name} runs at {first['fps']:.3f} fps: "
                    "are they really consecutive parts of the same recording?",
                    logger="current",
                    level=WARNING,
                )
    return metas


def output_directories(videos):
    """``<saving_directory>/<video stem>``: where each video's outputs (and marker) go."""
    with open(USER_CONFIGS_PATH, "r") as f:
        user_configs = yaml.safe_load(f)
    saving_directory = resolve_from_tools(user_configs["tracking"]["saving_directory"])
    validation_file = (user_configs.get("validation") or {}).get("validation_configuration_file")
    cfg_hash = bp.config_hash([USER_CONFIGS_PATH, resolve_from_tools(validation_file) if validation_file else None])
    return [Path(saving_directory) / video.stem for video in videos], cfg_hash


# ------------------------------------------------------------------------------------------------
# Tracking
# ------------------------------------------------------------------------------------------------


def build_tracker(config, pipelined: bool, shared: bool, meta: dict, initial_state=None):
    """One tracker for the whole batch: its models are loaded once."""
    assigner = config.get("assigner")
    if shared:
        assigner["auto_reset"] = False  # keep the ID registry alive across videos
    common = dict(
        detector=config.get("detector"),
        assigner=assigner,
        validator=config.get("validator"),
        analyzer=config.get("analyzer"),
        outputs=None,
        batch_size=config.get("batch_size"),
        verbose=True,
    )
    if pipelined:
        return PipelinedTracker(
            expected_resolution=(meta["height"], meta["width"], 3),
            batch_mode=True,
            initial_state=initial_state,
            **common,
        )
    tracker = Tracker(**common)
    tracker.capture_pristine_state()
    if initial_state is not None:
        tracker.load_state(initial_state)
    return tracker


def close_tracker(tracker) -> None:
    if isinstance(tracker, PipelinedTracker):
        try:
            tracker.close()
        except Exception:
            print_log(f"Could not close the tracker cleanly:\n{traceback.format_exc()}", logger="current", level=WARNING)


class RefinementValidator:
    """The validator used by the offline correction refinement, built once for the batch."""

    def __init__(self):
        self._validator = None

    def get(self, tracker, validator_cfg):
        validator = getattr(tracker, "validator", None)
        if validator is not None and hasattr(validator, "identities"):
            return validator
        if self._validator is None:
            self._validator = TRACKING.build(validator_cfg)
        return self._validator


def track_batch(videos, metas, out_dirs, plan, cfg_hash, shared: bool, pipelined: bool, batch_size: int):
    todo = plan.todo
    mode = bp.SHARED if shared else bp.FRESH
    progress = bp.BatchProgress(sum(metas[i]["frames"] for i in todo))
    refinement = RefinementValidator()
    failures, continuity, incomplete = [], [], []
    tracker, tracked = None, 0
    # In shared mode, the video the next one continues (the resumed prefix's last one, if any).
    previous = plan.done[-1] if (shared and plan.resume_state is not None) else None
    initial_state = plan.resume_state

    # Read-ahead: the videos to track are decoded in order, in the background, ahead of the tracker.
    largest_frame = (max(metas[i]["height"] for i in todo), max(metas[i]["width"] for i in todo), 3)
    prefetcher = VideoPrefetcher([videos[i] for i in todo], [metas[i] for i in todo], prefetch_capacity(largest_frame, batch_size or 1))
    batch_start = perf_counter()
    try:
        for n, i in enumerate(todo):
            video, out_dir, meta = videos[i], out_dirs[i], metas[i]
            print_log(f"[{n + 1}/{len(todo)}] Tracking {video.name} ({meta['frames']:,} frames) | {progress.summary()}", logger="current")
            started = perf_counter()
            keep = shared and previous is not None
            label = f"{videos[previous].name} -> {video.name}" if keep else None
            view = prefetcher.next_video()
            try:
                bp.remove_marker(out_dir)
                config = build_video_config(str(video), tool=TOOL, validate=False)
                if tracker is None:
                    tracker = build_tracker(config, pipelined, shared, meta, initial_state=initial_state)
                    initial_state = None
                elif pipelined and tracker.expected_resolution != (meta["height"], meta["width"], 3):
                    # Independent videos of another resolution: the pipeline's frame buffer is
                    # sized for one resolution, so it is rebuilt (shared mode forbids this case).
                    close_tracker(tracker)
                    tracker = build_tracker(config, pipelined, shared, meta)

                if pipelined:
                    tracker.begin_video(config.get("outputs"), keep_identities=keep, label=label)
                    tracker.stream(view)
                    report = tracker.end_video(state_base=bp.state_base(out_dir) if shared else None).get("continuity")
                else:
                    tracker.start_new_video(config.get("outputs"), keep_identities=keep, label=label)
                    tracker.predict(view, save=True, reset_after_save=True)
                    report = tracker.continuity_report
                    if shared:
                        tracker.save_state(bp.state_base(out_dir))

                if config.get("with_offline_correction_refinement") and config.get("validator") is not None:
                    refine_corrections_offline(config.get("outputs"), refinement.get(tracker, config.get("validator")))

                seconds = perf_counter() - started
                bp.write_marker(
                    out_dir,
                    video,
                    mode,
                    previous=videos[previous] if keep else None,
                    cfg_hash=cfg_hash,
                    frames=view.position,
                    seconds=seconds,
                    continuity=report if keep else None,
                )
                if keep and report and report.get("status") == "warning":
                    continuity.append(report)
                if is_incomplete(view.position, meta["frames"]):
                    # Decoding stopped early (e.g. a truncated or corrupt file): what was readable is tracked.
                    incomplete.append((video, view.position, meta["frames"]))
                    print_log(
                        f"{video.name}: only {view.position:,} of the ~{meta['frames']:,} frames announced by the file could be decoded. "
                        "The file may be truncated or corrupt: its outputs stop there.",
                        logger="current",
                        level=WARNING,
                    )
                progress.add(meta["frames"], seconds)
                tracked += 1
                previous = i
                print_log(
                    f"[{n + 1}/{len(todo)}] {video.name} done in {bp.format_duration(seconds)} "
                    f"({view.position / max(seconds, 1e-9):.0f} fps) | {progress.summary()}",
                    logger="current",
                )
            except Exception as exc:
                print_log(f"[{n + 1}/{len(todo)}] {video.name} FAILED:\n{traceback.format_exc()}", logger="current", level=WARNING)
                failures.append((video, exc))
                progress.frames_todo -= meta["frames"]
                view.close()
                if pipelined:
                    # The worker processes may be in an unknown state: start a new pipeline.
                    close_tracker(tracker)
                    tracker = None
                if shared:
                    print_log(
                        "Stopping: in shared-tracker mode the videos must be tracked in sequence. "
                        f"Fix the problem with {video.name} and run the same command again: the batch resumes from it.",
                        logger="current",
                        level=WARNING,
                    )
                    break
    finally:
        prefetcher.close()
        if tracker is not None:
            close_tracker(tracker)

    return tracked, failures, continuity, incomplete, perf_counter() - batch_start, progress


def is_incomplete(decoded: int, announced: int) -> bool:
    """Whether far fewer frames were decoded than the container announced (its count is often off by a few)."""
    return announced - decoded > max(5, 0.01 * announced)


def print_summary(n_videos, plan, tracked, failures, continuity, incomplete, seconds, progress, shared):
    lines = [
        f"Batch summary: {tracked} tracked, {len(plan.done)} already done (skipped), {len(failures)} failed, "
        f"{n_videos - len(plan.done) - tracked - len(failures)} not reached | {bp.format_duration(seconds)}"
        + (f" ({progress.fps:.0f} fps)" if progress.fps else "")
    ]
    for video, exc in failures:
        first_line = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
        lines.append(f"  FAILED   {video}: {first_line}")
    for video, decoded, announced in incomplete:
        lines.append(f"  INCOMPLETE  {video}: {decoded:,} of ~{announced:,} frames decoded (truncated or corrupt file?)")
    for report in continuity:
        lines.append(
            f"  CONTINUITY WARNING  {report['label']}: {report['recovered']}/{report['carried']} carried-over tracks found again, "
            f"{report['new_ids']} new ID(s)"
        )
    if failures and not shared:
        lines.append("Run the same command again to retry the failed videos (completed ones are skipped).")
    print_log("\n".join(lines), logger="current", level=WARNING if (failures or continuity or incomplete) else INFO)


def main(args):
    videos = collect_videos(args)
    source = args.videos_list if args.videos_list is not None else args.directory
    if not videos:
        print_log(f"No video files found in {source}.", logger="current", level=WARNING)
        return 0

    shared = not args.restart_tracker_instance
    print_log(f"Found {len(videos)} video(s) to track in {source}.", logger="current")

    # Validate once, before any work starts, rather than once per video.
    assert_user_configs_valid(USER_CONFIGS_PATH, tool=TOOL)

    first_config = build_video_config(str(videos[0]), tool=TOOL, validate=False)
    pipelined = decide_pipelined(first_config)
    metas = preflight(videos, shared=shared, pipelined=pipelined)
    out_dirs, cfg_hash = output_directories(videos)

    plan = bp.plan_resume(videos, out_dirs, bp.SHARED if shared else bp.FRESH, cfg_hash, force=args.force)
    for note in plan.notes:
        print_log(note, logger="current", level=WARNING)
    if plan.done:
        resume_txt = f", resuming the chain after {videos[plan.done[-1]].name}" if plan.resume_state is not None else ""
        print_log(
            f"{len(plan.done)} video(s) already tracked by a previous run are skipped{resume_txt} (use --force=true to redo them).",
            logger="current",
        )
    if not plan.todo:
        print_log("Every video is already tracked. Nothing to do.", logger="current")
        return 0

    tracked, failures, continuity, incomplete, seconds, progress = track_batch(
        videos, metas, out_dirs, plan, cfg_hash, shared, pipelined=pipelined, batch_size=first_config.get("batch_size")
    )
    print_summary(len(videos), plan, tracked, failures, continuity, incomplete, seconds, progress, shared)
    return 1 if failures else 0


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    sys.exit(main(parse_args()))
