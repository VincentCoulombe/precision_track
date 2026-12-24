"""Read-ahead of the videos of a batch.

Tracking is sequential by nature, but decoding the next frames does not have to wait for the
GPU: :class:`VideoPrefetcher` decodes the videos of a batch, one after the other, in a
background thread (OpenCV releases the GIL while decoding) and buffers a bounded number of
frames. It moves on to the next video as soon as the current one is fully decoded, so the
first frames of video k+1 are ready when the tracker finishes video k.

Each video is handed out as a :class:`PrefetchedVideo`, a drop-in :class:`VideoReader` for the
trackers (``read()``, iteration, ``len()``, ``fps``, ``resolution``).
"""

import queue
import threading
from typing import List, Optional, Sequence

import cv2
import numpy as np

from .io import VideoReader

# Upper bound on the memory taken by the read-ahead buffer.
DEFAULT_PREFETCH_BYTES = 1 << 30  # 1 GiB
_END = "end"
_FRAME = "frame"
_ERROR = "error"


def prefetch_capacity(frame_shape: Sequence[int], batch_size: int, max_bytes: int = DEFAULT_PREFETCH_BYTES) -> int:
    """Number of frames to buffer: two detection batches, within ``max_bytes`` (at least 2)."""
    frame_bytes = int(np.prod(frame_shape)) or 1
    return int(max(2, min(max(2 * int(batch_size), 8), max_bytes // frame_bytes)))


class PrefetchedVideo(VideoReader):
    """One video of a :class:`VideoPrefetcher`, readable like a :class:`VideoReader`.

    Frames can only be read in order, once. ``close()`` discards the frames left unread (e.g.
    after a failure), so the prefetcher can move on to the next video.
    """

    def __init__(self, prefetcher: "VideoPrefetcher", index: int, filename: str, meta: dict):
        # Deliberately no super().__init__(): the file is decoded by the prefetcher's thread.
        self.filename = filename
        self._prefetcher = prefetcher
        self._index = index
        self._width = int(meta["width"])
        self._height = int(meta["height"])
        self._fps = float(meta["fps"])
        self._frame_cnt = int(meta["frames"])
        self._fourcc = meta.get("fourcc", 0)
        self._position = 0
        self._finished = False
        self._cache = None

    @property
    def vcap(self):
        raise AttributeError("A prefetched video has no VideoCapture of its own.")

    @property
    def opened(self):
        return not self._finished

    def read(self) -> Optional[np.ndarray]:
        if self._finished:
            return None
        kind, payload = self._prefetcher._get(self._index)
        if kind == _FRAME:
            self._position += 1
            return payload
        self._finished = True
        if kind == _ERROR:
            raise payload
        return None

    def __iter__(self):
        if self._position != 0:
            raise RuntimeError("A prefetched video can only be iterated once, from its start.")
        return self

    def __next__(self) -> np.ndarray:
        frame = self.read()
        if frame is None:
            raise StopIteration
        return frame

    def get_frame(self, frame_id):
        raise NotImplementedError("A prefetched video is read sequentially; random access is not supported.")

    def current_frame(self):
        raise NotImplementedError("A prefetched video is read sequentially; random access is not supported.")

    def cvt2frames(self, *args, **kwargs):
        raise NotImplementedError

    def close(self) -> None:
        """Drop the frames of this video that were not read."""
        while not self._finished:
            kind, payload = self._prefetcher._get(self._index)
            if kind != _FRAME:
                self._finished = True


class VideoPrefetcher:
    """Decode ``videos`` in order, in a background thread, ahead of the tracker.

    Args:
        videos: paths of the videos, in the order they will be consumed.
        metas: for each video, ``dict(width, height, fps, frames)`` (e.g. from a pre-flight scan).
        capacity: maximal number of decoded frames buffered ahead.

    Use ``next_video()`` to get the next video (as a :class:`PrefetchedVideo`), and ``close()``
    (or a ``with`` block) when done.
    """

    def __init__(self, videos: Sequence[str], metas: Sequence[dict], capacity: int):
        assert len(videos) == len(metas)
        self.videos: List[str] = [str(v) for v in videos]
        self.metas = list(metas)
        self._queue: "queue.Queue" = queue.Queue(maxsize=max(int(capacity), 1))
        self._stop = threading.Event()
        self._next = 0
        self._thread = threading.Thread(target=self._decode_all, name="VideoPrefetcher", daemon=True)
        self._thread.start()

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.5)
                return True
            except queue.Full:
                continue
        return False

    def _decode_all(self) -> None:
        for index, path in enumerate(self.videos):
            vcap = None
            try:
                vcap = cv2.VideoCapture(path)
                if not vcap.isOpened():
                    raise IOError(f"Could not open the video {path}.")
                while not self._stop.is_set():
                    ok, frame = vcap.read()
                    if not ok:
                        break
                    if not self._put((index, _FRAME, frame)):
                        return
                if not self._put((index, _END, None)):
                    return
            except Exception as exc:  # surfaced to the consumer, in order
                if not self._put((index, _ERROR, exc)):
                    return
            finally:
                if vcap is not None:
                    vcap.release()
            if self._stop.is_set():
                return

    def _get(self, index: int):
        while True:
            try:
                item_index, kind, payload = self._queue.get(timeout=1.0)
            except queue.Empty:
                if not self._thread.is_alive() and self._queue.empty():
                    raise RuntimeError("The video prefetching thread stopped unexpectedly.")
                continue
            if item_index == index:
                return kind, payload
            if item_index > index:  # should not happen: videos are consumed in order
                raise RuntimeError(f"Video #{index} was requested after video #{item_index} started.")
            # item_index < index: leftovers of a video that was closed early; discard.

    def next_video(self) -> PrefetchedVideo:
        if self._next >= len(self.videos):
            raise StopIteration("All the videos of the batch were handed out.")
        index = self._next
        self._next += 1
        return PrefetchedVideo(self, index, self.videos[index], self.metas[index])

    def close(self) -> None:
        self._stop.set()
        # Unblock the decoding thread if it waits on a full queue.
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass
        self._thread.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
