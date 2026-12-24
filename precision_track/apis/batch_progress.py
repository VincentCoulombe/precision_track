"""Bookkeeping for batch tracking: collecting the videos, ordering them, and resuming a batch.

Every video tracked by ``tools/batch_track_directory.py`` gets a completion marker,
``<saving_directory>/<video stem>/batch_track.json``, written only once all of its outputs are
on disk. Re-running the same batch skips the videos whose marker still matches the video file,
so an interrupted analysis resumes where it stopped instead of starting over.

In shared-tracker mode (one tracker spanning consecutive fragments of one recording), the
tracker's state is also checkpointed next to each marker (``tracker_state.*.pkl``), so a resumed
batch continues the chain exactly as if it had never stopped.
"""

import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

MARKER_FILENAME = "batch_track.json"
STATE_BASENAME = "tracker_state"
MARKER_VERSION = 1

FRESH = "fresh"
SHARED = "shared"


# --------------------------------------------------------------------------------------------
# Collecting and ordering the videos
# --------------------------------------------------------------------------------------------


def natural_key(path: Path) -> List:
    """Sort key ordering numbers by value: ``part2`` before ``part10``."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(path))]


def _is_hidden(path: Path, root: Path) -> bool:
    return any(part.startswith(".") for part in path.relative_to(root).parts)


def collect_directory_videos(directory: Path, extensions: Iterable[str], recursive: bool = False) -> List[Path]:
    """Videos inside ``directory`` (hidden files and folders skipped), in natural order."""
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"{directory} is not a directory.")
    exts = {e.lower() for e in extensions}
    entries = directory.rglob("*") if recursive else directory.iterdir()
    videos = [f for f in entries if f.is_file() and f.suffix.lower() in exts and not _is_hidden(f, directory)]
    return sorted(videos, key=natural_key)


def parse_videos_list(list_file: Path) -> List[Path]:
    """Read a list of videos: one path per line, ``#`` starts a comment, blank lines are ignored.

    Relative paths are resolved from the list file's directory. The order of the file is kept
    as-is (in shared-tracker mode, it is the order of the recording's fragments). A video
    listed twice raises a ``ValueError``.
    """
    list_file = Path(list_file)
    if not list_file.is_file():
        raise FileNotFoundError(f"Videos list not found: {list_file}")
    base = list_file.resolve().parent
    videos, seen = [], {}
    with open(list_file, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.split("#", 1)[0].strip()
            if not line:
                continue
            path = Path(os.path.expanduser(line))
            if not path.is_absolute():
                path = base / path
            path = Path(os.path.normpath(path))
            if path in seen:
                raise ValueError(f"{list_file}:{line_no}: '{line}' is already listed on line {seen[path]}.")
            seen[path] = line_no
            videos.append(path)
    return videos


def find_stem_collisions(videos: Sequence[Path]) -> Dict[str, List[Path]]:
    """Videos sharing a file stem, which would write into the same output directory."""
    by_stem: Dict[str, List[Path]] = {}
    for video in videos:
        by_stem.setdefault(Path(video).stem, []).append(Path(video))
    return {stem: paths for stem, paths in by_stem.items() if len(paths) > 1}


# --------------------------------------------------------------------------------------------
# Fingerprints, config hash and markers
# --------------------------------------------------------------------------------------------


def video_fingerprint(video: Path) -> dict:
    """Identifies a video file: a changed (re-exported, replaced) file no longer matches."""
    stat = os.stat(video)
    return dict(path=str(Path(video).resolve()), size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def config_hash(paths: Iterable[Optional[str]]) -> str:
    """Hash of the configuration files a batch depends on (missing files are skipped)."""
    digest = hashlib.sha256()
    for path in paths:
        if path and os.path.isfile(path):
            digest.update(Path(path).read_bytes())
    return digest.hexdigest()[:16]


def _atomic_write_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def marker_path(output_dir: Path) -> Path:
    return Path(output_dir) / MARKER_FILENAME


def state_base(output_dir: Path) -> Path:
    """Base path of the tracker-state checkpoint written after a video (shared-tracker mode)."""
    return Path(output_dir) / STATE_BASENAME


def read_marker(output_dir: Path) -> Optional[dict]:
    path = marker_path(output_dir)
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            marker = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return marker if isinstance(marker, dict) and marker.get("status") == "done" else None


def write_marker(
    output_dir: Path,
    video: Path,
    mode: str,
    previous: Optional[Path],
    cfg_hash: str,
    frames: int,
    seconds: float,
    continuity: Optional[dict] = None,
) -> dict:
    marker = dict(
        version=MARKER_VERSION,
        status="done",
        video=video_fingerprint(video),
        mode=mode,
        previous=str(Path(previous).resolve()) if previous is not None else None,
        config_hash=cfg_hash,
        frames=int(frames),
        seconds=round(float(seconds), 3),
        frames_per_second=round(frames / seconds, 2) if seconds > 0 else None,
        continuity=continuity,
        finished_at=datetime.now().isoformat(timespec="seconds"),
    )
    _atomic_write_json(marker_path(output_dir), marker)
    return marker


def remove_marker(output_dir: Path) -> None:
    """Forget a video's completion (it is about to be re-tracked)."""
    try:
        os.remove(marker_path(output_dir))
    except FileNotFoundError:
        pass


def marker_matches(marker: Optional[dict], video: Path) -> bool:
    if not marker:
        return False
    current = video_fingerprint(video)
    recorded = marker.get("video") or {}
    return all(recorded.get(k) == current[k] for k in ("path", "size", "mtime_ns"))


def state_files_exist(base: Path) -> bool:
    base = Path(base)
    return any(base.parent.glob(base.name + ".*.pkl"))


# --------------------------------------------------------------------------------------------
# Resume planning
# --------------------------------------------------------------------------------------------


class ResumePlan:
    """What a (re-)run of a batch has to do.

    Attributes:
        todo: indices (into the ordered video list) of the videos to track, in order.
        done: indices of the videos already completed (skipped).
        resume_state: in shared-tracker mode, the checkpoint to restore before tracking
            ``todo[0]`` (``None`` to start from a fresh tracker).
        notes: human-readable remarks (config changed, chain broken, ...).
    """

    def __init__(self, todo: List[int], done: List[int], resume_state: Optional[Path] = None, notes: Optional[List[str]] = None):
        self.todo = todo
        self.done = done
        self.resume_state = resume_state
        self.notes = notes or []


def plan_resume(
    videos: Sequence[Path],
    output_dirs: Sequence[Path],
    mode: str,
    cfg_hash: str,
    force: bool = False,
) -> ResumePlan:
    """Decide which videos still have to be tracked.

    - ``force``: everything is redone.
    - fresh mode: every video whose marker matches is skipped, independently of the others.
    - shared mode: the longest prefix of the list completed *as one chain* (shared-mode markers,
      each pointing at the previous video of the list) is skipped, and tracking resumes after it
      from the tracker state checkpointed after the prefix's last video. Anything after a gap is
      redone, since its tracker state depended on the missing video.
    """
    n = len(videos)
    if force:
        return ResumePlan(todo=list(range(n)), done=[])

    markers = [read_marker(d) for d in output_dirs]
    notes = []

    def note_config(i):
        recorded = markers[i].get("config_hash")
        if recorded and recorded != cfg_hash:
            notes.append(f"{Path(videos[i]).name} was tracked with a different configuration (use --force=true to redo it).")

    if mode == FRESH:
        done = [i for i in range(n) if marker_matches(markers[i], videos[i])]
        for i in done:
            note_config(i)
        todo = [i for i in range(n) if i not in set(done)]
        return ResumePlan(todo=todo, done=done, notes=notes)

    prefix = 0
    for i in range(n):
        marker = markers[i]
        if not marker_matches(marker, videos[i]) or marker.get("mode") != SHARED:
            break
        expected_previous = str(Path(videos[i - 1]).resolve()) if i > 0 else None
        if marker.get("previous") != expected_previous:
            notes.append(f"{Path(videos[i]).name} was tracked after a different video; the chain is resumed before it.")
            break
        prefix = i + 1

    # The checkpoint taken after the prefix's last video is required to continue the chain.
    while prefix > 0 and not state_files_exist(state_base(output_dirs[prefix - 1])):
        notes.append(f"The tracker state saved after {Path(videos[prefix - 1]).name} is missing; it is tracked again.")
        prefix -= 1

    for i in range(prefix):
        note_config(i)
    if 0 < prefix < n and any(marker_matches(markers[i], videos[i]) for i in range(prefix, n)):
        notes.append("Videos after the resume point were already tracked; they are tracked again to keep the chain continuous.")

    return ResumePlan(
        todo=list(range(prefix, n)),
        done=list(range(prefix)),
        resume_state=state_base(output_dirs[prefix - 1]) if prefix > 0 else None,
        notes=notes,
    )


# --------------------------------------------------------------------------------------------
# Progress / ETA
# --------------------------------------------------------------------------------------------


def format_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "?"
    seconds = int(round(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


class BatchProgress:
    """Batch-level progress: share of frames done, measured throughput and ETA."""

    def __init__(self, frames_todo: int):
        self.frames_todo = max(int(frames_todo), 0)
        self.frames_done = 0
        self.seconds = 0.0

    def add(self, frames: int, seconds: float) -> None:
        self.frames_done += int(frames)
        self.seconds += float(seconds)

    @property
    def fps(self) -> Optional[float]:
        return self.frames_done / self.seconds if self.seconds > 0 and self.frames_done > 0 else None

    @property
    def eta(self) -> Optional[float]:
        fps = self.fps
        if fps is None:
            return None
        return max(self.frames_todo - self.frames_done, 0) / fps

    def summary(self) -> str:
        pct = 100.0 * self.frames_done / self.frames_todo if self.frames_todo else 100.0
        fps = self.fps
        fps_txt = f"{fps:.0f} fps" if fps is not None else "? fps"
        eta_txt = format_duration(self.eta) if fps is not None else "after the first video"
        return f"batch {pct:.0f}% | {fps_txt} | ETA {eta_txt}"
