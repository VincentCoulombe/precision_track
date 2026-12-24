import argparse
import os.path as osp
from time import perf_counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from dlc_io import (
    find_full_pickle,
    find_tracked_h5,
    match_detector_box,
    project_dest_folder,
    read_detector_boxes,
    read_project_config,
    read_tracked_h5,
    tracked_frames,
)
from pt_format import CsvBoundingBoxes, CsvKeypoints, keypoints_cxcywh
from tabulate import tabulate
from video_utils import ensure_resolution, frame_count

BBOX_FORMATS = {"cxcywh": ["cx", "cy", "w", "h"], "xywh": ["x", "y", "w", "h"]}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", help="Path to the video to track")
    parser.add_argument("--project", required=True, help="Path to the DLC project's config.yaml")
    parser.add_argument("--out-dir", required=True, help="Directory receiving tracked_kpts.csv and tracked_bboxes.csv")
    parser.add_argument("--n-tracks", type=int, default=None, help="Number of animals to stitch. Defaults to the project's individuals count.")
    parser.add_argument("--shuffle", type=int, default=1, help="Shuffle index of the trained model. Defaults to 1.")
    parser.add_argument("--batch-size", type=int, default=30, help="Inference batch size. Defaults to 30.")
    parser.add_argument(
        "--img-size",
        type=int,
        nargs=2,
        default=None,
        metavar=("HEIGHT", "WIDTH"),
        help="Rescale the video before tracking, e.g. --img-size 640 640.",
    )
    parser.add_argument("--dest-folder", default=None, help="Where DLC writes its own artifacts. Defaults to the video's directory.")
    parser.add_argument(
        "--bbox-format",
        choices=sorted(BBOX_FORMATS),
        default="cxcywh",
        help="On-disk bbox layout. Keep cxcywh for evaluate_mot, which reformats predictions itself; xywh is for ground-truth-shaped files.",
    )
    parser.add_argument("--pcutoff", type=float, default=0.0, help="Drop keypoints whose likelihood falls below this. Defaults to 0 (keep everything).")
    parser.add_argument(
        "--bbox-exclude-keypoints",
        nargs="*",
        default=[],
        metavar="BODYPART",
        help="Bodypart names (or indices) to leave out of the bounding box, e.g. --bbox-exclude-keypoints tail tailend. "
        "Use it when your ground-truth boxes do not cover an extremity the skeleton does. Keypoint output is unaffected.",
    )
    parser.add_argument("--device", default=None, help="Torch device, e.g. cuda:0 or cpu.")
    parser.add_argument("--skip-analysis", action="store_true", help="Reuse the tracked .h5 already present instead of re-running DLC.")
    return parser.parse_args()


def analyze(video: str, config_path: str, args, n_tracks: int, dest_folder: str) -> Optional[float]:
    import deeplabcut

    kwargs = dict(
        shuffle=args.shuffle,
        batchsize=args.batch_size,
        destfolder=dest_folder,
        auto_track=True,
        n_tracks=n_tracks,
        save_as_csv=False,
    )
    if args.device:
        kwargs["device"] = args.device

    start = perf_counter()
    deeplabcut.analyze_videos(config_path, [video], **kwargs)
    return perf_counter() - start


def report_latency(elapsed: Optional[float], n_frames: int) -> None:
    if elapsed is None:
        print(f"\nReused an existing DLC analysis for {n_frames} frames; no timing available.")
        return
    table = [
        ["Frames", f"{n_frames:d}"],
        ["Total time (s)", f"{elapsed:.3f}"],
        ["Latency per frame (ms)", f"{1000 * elapsed / max(n_frames, 1):.3f}"],
        ["Throughput (FPS)", f"{n_frames / elapsed:.3f}"],
    ]
    print("\n" + tabulate(table, headers=["DeepLabCut: analyze_videos", "Value"], tablefmt="github", stralign="left"))


def resolve_box_keypoints(bodyparts: List[str], excluded: Sequence[str]) -> np.ndarray:
    mask = np.ones(len(bodyparts), dtype=bool)
    for entry in excluded:
        if entry in bodyparts:
            mask[bodyparts.index(entry)] = False
        elif entry.lstrip("-").isdigit() and 0 <= int(entry) < len(bodyparts):
            mask[int(entry)] = False
        else:
            raise SystemExit(f"--bbox-exclude-keypoints: '{entry}' is not one of {bodyparts} nor a valid index.")
    if not mask.any():
        raise SystemExit("--bbox-exclude-keypoints would exclude every keypoint; the bounding box would be undefined.")
    return mask


def to_precision_track_csvs(
    h5_path: str,
    out_dir: str,
    bbox_format: str,
    pcutoff: float,
    bbox_exclude: Sequence[str] = (),
    native_boxes: Optional[Dict] = None,
):
    df, individuals, bodyparts = read_tracked_h5(h5_path)
    frame_ids, poses = tracked_frames(df, individuals, bodyparts)
    box_mask = resolve_box_keypoints(bodyparts, bbox_exclude)
    if not box_mask.all():
        dropped = [bp for bp, keep in zip(bodyparts, box_mask) if not keep]
        print(f"Bounding boxes derived from {int(box_mask.sum())}/{len(bodyparts)} keypoints (excluding {dropped}).")

    kpts_output = CsvKeypoints(path=osp.join(out_dir, "tracked_kpts.csv"), instance_data="pred_track_instances", precision=32)
    bboxes_output = CsvBoundingBoxes(
        path=osp.join(out_dir, "tracked_bboxes.csv"),
        subtype="tracked_bboxes",
        instance_data="pred_track_instances",
        precision=64,
        save_bbox_format=BBOX_FORMATS[bbox_format],
    )

    n_instances, n_fallbacks, n_native, n_native_missed = 0, 0, 0, 0
    for frame_id, frame_poses in zip(frame_ids, poses):
        ids, labels, bboxes, scores, keypoints, keypoint_scores = [], [], [], [], [], []
        for instance_id, pose in enumerate(frame_poses):
            xy, likelihood = pose[:, :2].copy(), pose[:, 2].copy()
            invalid = np.isnan(xy).any(axis=1) | np.isnan(likelihood) | (likelihood < pcutoff)
            if invalid.all():
                continue
            xy[invalid] = np.nan
            likelihood[invalid] = 0.0

            matched = None
            if native_boxes is not None:
                raw_xy = pose[:, :2].astype(np.float64).copy()
                raw_xy[np.isnan(pose[:, 2])] = np.nan
                matched = match_detector_box(raw_xy, native_boxes.get(int(frame_id)))
                n_native += matched is not None
                n_native_missed += matched is None

            if matched is not None:
                box, score = matched
            else:
                box_xy = xy[box_mask]
                if np.isnan(box_xy).all():
                    box_xy = xy
                    n_fallbacks += 1
                box, score = keypoints_cxcywh(box_xy), float(np.mean(likelihood[~invalid]))

            ids.append(instance_id)
            labels.append(0)
            bboxes.append(box)
            scores.append(score)
            keypoints.append(np.nan_to_num(xy, nan=0.0))
            keypoint_scores.append(likelihood)

        if not ids:
            continue
        n_instances += len(ids)
        instance_data = dict(
            labels=np.asarray(labels, dtype=np.int64),
            instances_id=np.asarray(ids, dtype=np.int64),
            bboxes=np.stack(bboxes),
            scores=np.asarray(scores, dtype=np.float64),
            keypoints=np.stack(keypoints),
            keypoint_scores=np.stack(keypoint_scores),
        )
        data_sample = {"img_id": int(frame_id), "pred_track_instances": instance_data}
        kpts_output(data_sample)
        bboxes_output(data_sample)

    print(f"Converted {n_instances} instances over {len(frame_ids)} frames ({len(individuals)} individuals x {len(bodyparts)} bodyparts).")
    if n_fallbacks:
        print(f"{n_fallbacks} instance(s) had no surviving box keypoint and fell back to the full keypoint hull.")
    if native_boxes is not None:
        print(f"Detector boxes: {n_native} instance(s) kept their own box, {n_native_missed} fell back to the keypoint box.")
    to_precision_track_csvs.last_stats = dict(native=n_native, native_missed=n_native_missed, hull_fallbacks=n_fallbacks)
    return kpts_output, bboxes_output


def tracklets_to_precision_track_csvs(tracklet_pickle: str, out_dir: str, bbox_format: str, pcutoff: float = 0.0):
    import pickle

    with open(tracklet_pickle, "rb") as handle:
        tracklets = pickle.load(handle)
    by_frame: Dict[int, List] = {}
    for track_id, frames in tracklets.items():
        if track_id in ("header", "single") or not isinstance(frames, dict):
            continue
        for frame_key, pose in frames.items():
            by_frame.setdefault(int(str(frame_key).replace("frame", "")), []).append((int(track_id), np.asarray(pose, dtype=np.float64)))

    kpts_output = CsvKeypoints(path=osp.join(out_dir, "tracked_kpts.csv"), instance_data="pred_track_instances", precision=32)
    bboxes_output = CsvBoundingBoxes(
        path=osp.join(out_dir, "tracked_bboxes.csv"),
        subtype="tracked_bboxes",
        instance_data="pred_track_instances",
        precision=64,
        save_bbox_format=BBOX_FORMATS[bbox_format],
    )
    n_instances = 0
    for frame_id in sorted(by_frame):
        ids, bboxes, scores, keypoints, keypoint_scores = [], [], [], [], []
        for track_id, pose in sorted(by_frame[frame_id], key=lambda item: item[0]):
            xy, likelihood = pose[:, :2].copy(), pose[:, 2].copy()
            invalid = np.isnan(xy).any(axis=1) | np.isnan(likelihood) | (likelihood < pcutoff)
            if invalid.all():
                continue
            xy[invalid] = np.nan
            likelihood[invalid] = 0.0
            ids.append(track_id)
            bboxes.append(keypoints_cxcywh(xy))
            scores.append(float(np.mean(likelihood[~invalid])))
            keypoints.append(np.nan_to_num(xy, nan=0.0))
            keypoint_scores.append(likelihood)
        if not ids:
            continue
        n_instances += len(ids)
        instance_data = dict(
            labels=np.zeros(len(ids), dtype=np.int64),
            instances_id=np.asarray(ids, dtype=np.int64),
            bboxes=np.stack(bboxes),
            scores=np.asarray(scores, dtype=np.float64),
            keypoints=np.stack(keypoints),
            keypoint_scores=np.stack(keypoint_scores),
        )
        data_sample = {"img_id": int(frame_id), "pred_track_instances": instance_data}
        kpts_output(data_sample)
        bboxes_output(data_sample)
    n_tracklets = sum(1 for k in tracklets if k not in ("header", "single"))
    print(f"Converted {n_instances} instances from {n_tracklets} unstitched tracklets over {len(by_frame)} frames.")
    return kpts_output, bboxes_output


def rescale_outputs(outputs, tracked_res: Tuple[int, int], original_res: Tuple[int, int]) -> None:
    if tracked_res == original_res:
        return
    tracked_wh = (tracked_res[1], tracked_res[0])
    original_wh = (original_res[1], original_res[0])
    print(f"Rescaling outputs from {tracked_res[0]}x{tracked_res[1]} back to {original_res[0]}x{original_res[1]}")
    for output in outputs:
        output.scale(tracked_wh, original_wh)


def main(args):
    config_path = osp.abspath(args.project)
    config = read_project_config(config_path)
    n_tracks = args.n_tracks or len(config.get("individuals", []))
    if not n_tracks:
        raise SystemExit("Could not determine the number of animals to track; pass --n-tracks.")

    video, original_res, tracked_res = ensure_resolution(osp.abspath(args.video), tuple(args.img_size) if args.img_size else None)
    dest_folder = project_dest_folder(video, args.dest_folder)

    elapsed = None if args.skip_analysis else analyze(video, config_path, args, n_tracks, dest_folder)
    report_latency(elapsed, frame_count(video))

    h5_path = find_tracked_h5(video, dest_folder)
    print(f"Reading DLC tracks from {h5_path}")
    full_pickle = find_full_pickle(video, dest_folder)
    native = read_detector_boxes(full_pickle) if full_pickle else {}
    outputs = to_precision_track_csvs(
        h5_path, osp.abspath(args.out_dir), args.bbox_format, args.pcutoff, args.bbox_exclude_keypoints, native_boxes=native or None
    )

    rescale_outputs(outputs, tracked_res, original_res)
    for output in outputs:
        output.save()


if __name__ == "__main__":
    main(parse_args())
