# SPDX-FileCopyrightText: 2025 Idiap Research Institute <contact@idiap.ch>
#
# SPDX-FileContributor: Pierre Vuillecard  <pierre.vuillecard@idiap.ch>
#
# SPDX-License-Identifier: CC-BY-NC-4.0

"""Head detection and tracking, following the OmniHead pipeline.

https://github.com/idiap/OmniHead

* Detection: YOLO11m head detector (TorchScript) from the Hugging Face repo
  ``Idiap/HeadTracking``.
* Tracking: Ultralytics BoT-SORT with the custom config shipped in that repo.
* Post-processing: per-track size filtering, interpolation of missing frames
  and moving-average smoothing of the boxes.

The weights are downloaded automatically on first use (into ``./weights/HeadTracking``
by default) and reused after that.
"""

import os
from typing import Optional

import numpy as np
import pandas as pd
from huggingface_hub import hf_hub_download
from ultralytics import YOLO

HF_REPO_ID = "Idiap/HeadTracking"
DETECTOR_FILE = "yolo11m_merged.torchscript"
TRACKER_CFG_FILE = "config/botsort_custom.yaml"
DEFAULT_WEIGHTS_DIR = os.path.join("weights", "HeadTracking")

TRACK_COLUMNS = ["xmin", "ymin", "xmax", "ymax", "pid", "frame_id", "conf"]


def download_head_tracking_models(weights_dir: str = DEFAULT_WEIGHTS_DIR):
    """Download (if needed) the head detector and the tracker config from Hugging Face.

    Returns:
        (detector_path, tracker_cfg_path)
    """
    detector_path = hf_hub_download(HF_REPO_ID, DETECTOR_FILE, local_dir=weights_dir)
    tracker_cfg_path = hf_hub_download(HF_REPO_ID, TRACKER_CFG_FILE, local_dir=weights_dir)
    return detector_path, tracker_cfg_path


def _to_ultralytics_device(device: str) -> str:
    device = str(device).lower()
    if device == "cuda":
        return "cuda:0"
    return device


class HeadTracker:
    """YOLO11 head detector + BoT-SORT tracker (OmniHead setup).

    Args:
        device: "cpu", "cuda" or "cuda:N".
        conf_thr: detection confidence threshold.
        iou: NMS IoU threshold.
        weights_dir: where the Hugging Face files are stored.
        tracker_cfg: optional path to a custom tracker yaml (defaults to the OmniHead BoT-SORT config).
    """

    def __init__(
        self,
        device: str = "cpu",
        conf_thr: float = 0.3,
        iou: float = 0.5,
        weights_dir: str = DEFAULT_WEIGHTS_DIR,
        tracker_cfg: Optional[str] = None,
    ):
        self.detector_path, default_tracker_cfg = download_head_tracking_models(weights_dir)
        self.tracker_cfg = tracker_cfg or default_tracker_cfg
        self.device = _to_ultralytics_device(device)
        self.conf_thr = conf_thr
        self.iou = iou
        self.reset()

    def reset(self):
        """Start a new sequence (drops the tracker state)."""
        self.model = YOLO(self.detector_path, task="detect")

    def track(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Track heads in the next frame of a video.

        Args:
            frame_bgr: HxWx3 uint8 image in BGR order (as read by OpenCV).

        Returns:
            (N, 6) array of [xmin, ymin, xmax, ymax, track_id, conf].
        """
        results = self.model.track(
            frame_bgr,
            tracker=self.tracker_cfg,
            persist=True,
            conf=self.conf_thr,
            iou=self.iou,
            classes=[0],
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or boxes.id is None or len(boxes) == 0:
            return np.zeros((0, 6))
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.cpu().numpy()[:, None]
        conf = boxes.conf.cpu().numpy()[:, None]
        return np.hstack([xyxy, ids, conf])

    def detect(self, image_bgr: np.ndarray) -> np.ndarray:
        """Detect heads in a single image (no tracking). Ids are 1..N.

        Returns:
            (N, 6) array of [xmin, ymin, xmax, ymax, id, conf].
        """
        results = self.model.predict(
            image_bgr,
            conf=self.conf_thr,
            iou=self.iou,
            classes=[0],
            device=self.device,
            verbose=False,
        )
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return np.zeros((0, 6))
        xyxy = boxes.xyxy.cpu().numpy()
        ids = np.arange(1, len(xyxy) + 1)[:, None]
        conf = boxes.conf.cpu().numpy()[:, None]
        return np.hstack([xyxy, ids, conf])


# ============================ Post-processing ============================ #


def interpolate_track(track: pd.DataFrame) -> pd.DataFrame:
    """Fill missing frames of one track by linear interpolation of the boxes (conf=0)."""
    track = track.sort_values("frame_id")
    frames = track["frame_id"].to_numpy()
    all_frames = np.arange(frames.min(), frames.max() + 1)
    if len(all_frames) == len(frames):
        return track
    out = {"frame_id": all_frames, "pid": track["pid"].iloc[0]}
    for col in ["xmin", "ymin", "xmax", "ymax"]:
        out[col] = np.interp(all_frames, frames, track[col].to_numpy())
    conf = pd.Series(track["conf"].to_numpy(), index=frames)
    out["conf"] = conf.reindex(all_frames, fill_value=0.0).to_numpy()
    return pd.DataFrame(out)[TRACK_COLUMNS]


def smooth_track(track: pd.DataFrame, window_size: int = 5) -> pd.DataFrame:
    """Centred moving average of the boxes of one (gapless) track."""
    track = track.sort_values("frame_id").copy()
    cols = ["xmin", "ymin", "xmax", "ymax"]
    track[cols] = track[cols].rolling(window_size, center=True, min_periods=1).mean()
    return track


def postprocess_tracks(
    detections: pd.DataFrame,
    interpolate: bool = True,
    smooth: bool = True,
    smooth_window_size: int = 5,
    min_head_size: float = 0,
) -> pd.DataFrame:
    """OmniHead-style track cleaning.

    Args:
        detections: DataFrame with TRACK_COLUMNS.
        interpolate: fill gaps inside each track.
        smooth: moving-average smoothing of the boxes.
        smooth_window_size: smoothing window (frames).
        min_head_size: drop tracks whose average box width (px) is below this value (0 = keep all).
    """
    if len(detections) == 0:
        return detections
    tracks = []
    for _, track in detections.groupby("pid"):
        if min_head_size > 0 and (track["xmax"] - track["xmin"]).mean() < min_head_size:
            continue
        if interpolate:
            track = interpolate_track(track)
        if smooth:
            track = smooth_track(track, smooth_window_size)
        tracks.append(track)
    if not tracks:
        return pd.DataFrame(columns=TRACK_COLUMNS)
    out = pd.concat(tracks)[TRACK_COLUMNS]
    out["pid"] = out["pid"].astype(int)
    out["frame_id"] = out["frame_id"].astype(int)
    return out.sort_values(["frame_id", "pid"]).reset_index(drop=True)
