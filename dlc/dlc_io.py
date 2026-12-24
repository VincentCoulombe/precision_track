import glob
import os
import os.path as osp
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

TRACKED_H5_SUFFIXES = ("_el.h5", "_bx.h5", "_sk.h5", "_ctd.h5")


def individual_names(n_individuals: int) -> List[str]:
    return [f"individual{i + 1}" for i in range(n_individuals)]


def build_collected_data(
    frames: Sequence[Tuple[str, np.ndarray]],
    individuals: List[str],
    bodyparts: List[str],
    scorer: str,
    folder_name: str,
) -> pd.DataFrame:
    columns = pd.MultiIndex.from_product(
        [[scorer], individuals, bodyparts, ["x", "y"]],
        names=["scorer", "individuals", "bodyparts", "coords"],
    )
    n_cols = len(individuals) * len(bodyparts) * 2

    index, rows = [], []
    for filename, keypoints in frames:
        row = np.full(n_cols, np.nan, dtype=np.float64)
        n_instances = min(len(keypoints), len(individuals))
        if n_instances:
            stride = len(bodyparts) * 2
            flat = np.asarray(keypoints[:n_instances], dtype=np.float64).reshape(n_instances, stride)
            row[: n_instances * stride] = flat.reshape(-1)
        index.append(("labeled-data", folder_name, filename))
        rows.append(row)

    return pd.DataFrame(rows, index=pd.MultiIndex.from_tuples(index), columns=columns)


def write_collected_data(df: pd.DataFrame, dest_dir: str, scorer: str) -> Tuple[str, str]:
    os.makedirs(dest_dir, exist_ok=True)
    h5_path = osp.join(dest_dir, f"CollectedData_{scorer}.h5")
    csv_path = osp.join(dest_dir, f"CollectedData_{scorer}.csv")
    df.to_hdf(h5_path, key="df_with_missing", mode="w")
    df.to_csv(csv_path)
    return h5_path, csv_path


def multianimal_config_updates(
    individuals: List[str],
    bodyparts: List[str],
    skeleton: List[List[str]],
    identity: bool = False,
) -> Dict:
    return {
        "individuals": list(individuals),
        "multianimalbodyparts": list(bodyparts),
        "uniquebodyparts": [],
        "bodyparts": "MULTI!",
        "skeleton": [list(edge) for edge in skeleton],
        "identity": bool(identity),
    }


def find_tracked_h5(video_path: str, dest_folder: str) -> str:
    stem = osp.splitext(osp.basename(video_path))[0]
    candidates = []
    for suffix in TRACKED_H5_SUFFIXES:
        candidates.extend(glob.glob(osp.join(dest_folder, f"{stem}DLC*{suffix}")))
    if not candidates:
        available = sorted(osp.basename(p) for p in glob.glob(osp.join(dest_folder, f"{stem}DLC*.h5")))
        raise FileNotFoundError(
            f"No tracked DLC output ({'/'.join(TRACKED_H5_SUFFIXES)}) found for '{stem}' in '{dest_folder}'. "
            f"Files present: {available or 'none'}. Did analyze_videos run with auto_track=True?"
        )
    return max(candidates, key=osp.getmtime)


def read_tracked_h5(h5_path: str) -> Tuple[pd.DataFrame, List[str], List[str]]:
    df = pd.read_hdf(h5_path)
    if "scorer" in (df.columns.names or []):
        df = df.droplevel("scorer", axis=1)
    if "individuals" not in (df.columns.names or []):
        df = pd.concat({"individual1": df}, axis=1, names=["individuals"])

    individuals = list(df.columns.get_level_values("individuals").unique())
    bodyparts = list(df.columns.get_level_values("bodyparts").unique())
    return df, individuals, bodyparts


def tracked_frames(
    df: pd.DataFrame,
    individuals: List[str],
    bodyparts: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    ordered = df.reindex(
        columns=pd.MultiIndex.from_product(
            [individuals, bodyparts, ["x", "y", "likelihood"]],
            names=["individuals", "bodyparts", "coords"],
        )
    )
    poses = ordered.to_numpy(dtype=np.float64).reshape(len(ordered), len(individuals), len(bodyparts), 3)
    return np.asarray(ordered.index, dtype=np.int64), poses


def read_project_config(config_path: str) -> Dict:
    import yaml

    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def project_dest_folder(video_path: str, destfolder: Optional[str]) -> str:
    return destfolder if destfolder else osp.dirname(osp.abspath(video_path))


def find_full_pickle(video_path: str, dest_folder: str) -> Optional[str]:
    stem = osp.splitext(osp.basename(video_path))[0]
    candidates = glob.glob(osp.join(dest_folder, f"{stem}DLC*_full.pickle"))
    return max(candidates, key=osp.getmtime) if candidates else None


def read_detector_boxes(full_pickle_path: str) -> Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    import pickle

    with open(full_pickle_path, "rb") as handle:
        data = pickle.load(handle)
    boxes = {}
    for key, frame in data.items():
        if not (isinstance(key, str) and key.startswith("frame")) or "bboxes" not in frame:
            continue
        coords = np.asarray(frame["coordinates"][0], dtype=np.float64)
        boxes[int(key[len("frame") :])] = (
            np.transpose(coords, (1, 0, 2)),
            np.asarray(frame["bboxes"], dtype=np.float64).reshape(-1, 4),
            np.asarray(frame["bbox_scores"], dtype=np.float64).reshape(-1),
        )
    return boxes


def match_detector_box(xy: np.ndarray, frame_boxes, tol: float = 1e-3) -> Optional[Tuple[np.ndarray, float]]:
    if frame_boxes is None:
        return None
    det_xy, det_boxes, det_scores = frame_boxes
    valid = ~np.isnan(xy).any(axis=1)
    if not valid.any() or len(det_xy) == 0:
        return None
    err = np.nanmax(np.abs(det_xy[:, valid, :] - xy[None, valid, :]).reshape(len(det_xy), -1), axis=1)
    best = int(np.argmin(err))
    if not err[best] <= tol:
        return None
    x, y, w, h = det_boxes[best]
    return np.array([x + w / 2, y + h / 2, w, h], dtype=np.float64), float(det_scores[best])


TRACKLET_SUFFIXES = {"box": "bx", "ellipse": "el", "skeleton": "sk"}


def find_tracklet_pickle(video_path: str, dest_folder: str, track_method: str) -> Optional[str]:
    stem = osp.splitext(osp.basename(video_path))[0]
    candidates = glob.glob(osp.join(dest_folder, f"{stem}DLC*_{TRACKLET_SUFFIXES[track_method]}.pickle"))
    return max(candidates, key=osp.getmtime) if candidates else None
