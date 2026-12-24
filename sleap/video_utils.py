import os
import os.path as osp
from contextlib import contextmanager
from time import perf_counter
from typing import Optional, Tuple

import cv2


def video_resolution(video_path: str) -> Tuple[int, int]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    return height, width


def frame_count(video_path: str) -> int:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return count


def downsize_video(video_path: str, output_path: str, width: int, height: int, lossless: bool = True) -> str:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fourcc = cv2.VideoWriter_fourcc(*("FFV1" if lossless else "XVID"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    os.makedirs(osp.dirname(osp.abspath(output_path)), exist_ok=True)
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        out.write(cv2.resize(frame, (width, height)))

    cap.release()
    out.release()
    return output_path


def ensure_resolution(video_path: str, img_size: Optional[Tuple[int, int]]) -> Tuple[str, Tuple[int, int], Tuple[int, int]]:
    ori_height, ori_width = video_resolution(video_path)
    if img_size is None:
        return video_path, (ori_height, ori_width), (ori_height, ori_width)

    new_height, new_width = img_size
    if (ori_height, ori_width) == (new_height, new_width):
        return video_path, (ori_height, ori_width), (ori_height, ori_width)

    stem, _ = osp.splitext(video_path)
    rescaled_path = f"{stem}_{new_height}x{new_width}_ffv1.avi"
    if not osp.isfile(rescaled_path):
        print(f"Rescaling video from {ori_height}x{ori_width} to {new_height}x{new_width}")
        downsize_video(video_path, rescaled_path, width=new_width, height=new_height)
    else:
        print(f"Reusing already rescaled video: {rescaled_path}")
    return rescaled_path, (ori_height, ori_width), (new_height, new_width)


class ResizedFrameReader:
    """Frames of a video at the tracking resolution, for SLEAP's optical-flow (flow-shift) tracker.

    ``apply_tracking`` reads each frame's image through ``LabeledFrame.image`` (``video[frame_idx]``)
    while it tracks, so flow-shift tracking decodes the video a second time after inference, as
    sleap_nn does natively. When tracking runs at a lower resolution than the recording, the frames
    must be resized to the coordinates of the poses. Reading with OpenCV, resizing with
    ``cv2.resize`` and converting to RGB gives exactly the pixels sleap_io reads from the resized
    copies made by ``downsize_video``. Sequential reads avoid seeking; the time
    spent reading is accumulated in ``seconds``.
    """

    def __init__(self, video_path: str, size_wh: Tuple[int, int]):
        self.video_path = video_path
        self.size_wh = tuple(int(v) for v in size_wh)
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {video_path}")
        self.next_idx = 0
        self.seconds = 0.0
        self.reads = 0

    def __getitem__(self, frame_idx: int):
        start = perf_counter()
        frame_idx = int(frame_idx)
        if frame_idx != self.next_idx:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = self.cap.read()
        if not ok:
            raise IndexError(f"Frame {frame_idx} of {self.video_path} could not be read.")
        self.next_idx = frame_idx + 1
        if frame.shape[1::-1] != self.size_wh:
            frame = cv2.resize(frame, self.size_wh)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        self.seconds += perf_counter() - start
        self.reads += 1
        return frame

    def close(self) -> None:
        self.cap.release()


@contextmanager
def frames_from(reader: Optional[ResizedFrameReader]):
    """Serve ``LabeledFrame.image`` from ``reader`` (no-op when ``reader`` is None)."""
    if reader is None:
        yield None
        return
    import sleap_io as sio

    original = sio.LabeledFrame.image
    sio.LabeledFrame.image = property(lambda lf: reader[lf.frame_idx])
    try:
        yield reader
    finally:
        sio.LabeledFrame.image = original
