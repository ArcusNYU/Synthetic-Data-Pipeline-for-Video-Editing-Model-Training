"""
[MediaPipe Face Landmarker -- OOD pipeline step A.1]
Reference: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/python

API:
    with FaceLandmarkTracker(model_path) as mesh:
        out = mesh.infer_video(frames_rgb, fps)      # [T,H,W,3] uint8 RGB
    # out = {"landmarks_xy" [T,K,2], "mediapipe_transform" [T,4,4],
    #        "face_valid" [T], "face_bbox" [T,4]}

`landmarks_xy` + `mediapipe_transform` go into geometry.npz. `face_bbox` / `face_valid` are
NOT stored: they exist so the same detection pass can drive the 6DRepNet crop (OOD/repnet.py)
and, when a clip has no SCHP face track yet, the face center/scale features of the keyframe
search (OOD/geom.py::landmark_face_track).
# FIXME: 一个重要区别在于 目前的 demo暂时还无法提供 geometry.npz
# 也就是说本来OOD demo 测试 OOD文件夹中应该存在提前放好 且包含 face_center_norm & face_scale_norm 的 geometry.npz
# 但是目前main.py还没有完全跑 原因在于还不知道OOD demo 测试下来 main pipe需要额外提供哪些东西
# 所以做法就是现在的demo 先利用 mediapipe生成的数据 转成 face_center_norm & face_scale_norm
# 再被后续的流程加以利用

NOTE:
- Running mode VIDEO (not IMAGE).
- VIDEO mode requires STRICTLY increasing timestamps per landmarker instance. Since the
  model stays resident across clips, the tracker keeps a running offset so clip N+1 does not
  restart at 0 and trip mediapipe's monotonicity check. Call `reset()` between clips so the
  tracker does not carry a stale face across a scene cut.
- Delegate: the CPU graph runs at ~2-3ms/frame, so a whole 81-frame clip costs well under a
  second; the GPU delegate is attempted first when requested and silently falls back.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Sequence

import numpy as np

logger = logging.getLogger(__name__)


# Canonical FaceMesh vertex ids (478-point topology). Six rigid, well-localized points --
# eye corners + nose bridge/tip -- are enough to define a similarity transform of the face,
# and unlike the mouth/jaw they barely move with expression. Storing 478 points per frame
# would inflate geometry.npz for no downstream gain.
ALIGNMENT_IDS: Sequence[int] = (
    33,    # subject-right eye, outer corner
    133,   # subject-right eye, inner corner
    362,   # subject-left eye, inner corner
    263,   # subject-left eye, outer corner
    168,   # nose bridge (between the eyes)
    1,     # nose tip
)


class FaceLandmarkTracker:
    """Stateful MediaPipe FaceLandmarker wrapper with whole-clip video inference."""

    def __init__(
        self,
        model_path: str | Path,
        num_faces: int = 1,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        landmark_ids: Sequence[int] = ALIGNMENT_IDS,
        use_gpu: bool = False,
        # NOTE: No GPU delegate is available on most linux wheels and it is unnecessary.
    ):
        import mediapipe as mp

        model_path = Path(model_path)
        if model_path.suffix != ".task":
            raise ValueError(
                f"expected a MediaPipe Tasks bundle (.task), got {model_path.name}. "
                f"The .onnx export cannot be loaded by mediapipe.tasks."
            )

        self._mp = mp
        self.landmark_ids = list(int(i) for i in landmark_ids)
        # Monotonic clock shared by every clip this instance ever sees (cross-clip):
        self._ts_cursor_ms = 0

        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        def _build(delegate) -> "mp.tasks.vision.FaceLandmarker":
            base = (BaseOptions(model_asset_path=str(model_path), delegate=delegate)
                    if delegate is not None else
                    BaseOptions(model_asset_path=str(model_path)))
            options = FaceLandmarkerOptions(
                base_options=base,
                running_mode=VisionRunningMode.VIDEO,
                num_faces=int(num_faces),
                min_face_detection_confidence=float(min_face_detection_confidence),
                min_face_presence_confidence=float(min_face_presence_confidence),
                min_tracking_confidence=float(min_tracking_confidence),
                output_face_blendshapes=False,       # expression coefficients are unused
                output_facial_transformation_matrixes=True,
            )
            return FaceLandmarker.create_from_options(options)

        self._build = _build
        landmarker = None
        if use_gpu:
            try:
                landmarker = _build(BaseOptions.Delegate.GPU)
            except Exception as e:  # noqa: BLE001 - GPU delegate is unavailable on most linux wheels
                logger.warning("[mediapipe] GPU delegate unavailable (%s); using CPU", e)
        self.landmarker = landmarker or _build(BaseOptions.Delegate.CPU)

    # ---- lifecycle ----
    def reset(self) -> None:
        """Drop the tracking state between clips (a scene cut is not a tracked motion).
           This operation does not reset the timestamp cursor.
        """
        self.close()
        self.landmarker = self._build(None)

    def close(self) -> None:
        if getattr(self, "landmarker", None) is not None:
            self.landmarker.close()
            self.landmarker = None

    # __enter__ & __exit__: context manager protocol -> with xxx as xxx.
    def __enter__(self) -> "FaceLandmarkTracker":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- main API ----
    def infer_video(self, frames_rgb: np.ndarray, fps: float) -> Dict[str, np.ndarray]:
        """Run the landmarker over a clip.

        Returns:
            landmarks_xy        [T,K,2] float32  selected landmarks in PIXEL coordinates of
                                                 the clip's own (H, W); (0,0) when invalid.
            mediapipe_transform [T,4,4] float32  canonical-face -> detected-face transform;
                                                 identity when invalid.
            face_valid          [T]     uint8    1 when a face was detected.
            face_bbox           [T,4]   float32  (x0,y0,x1,y1) pixel bbox over ALL 478
                                                 landmarks, clipped to the frame.
        """
        frames = np.asarray(frames_rgb)
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
            raise ValueError(f"frames_rgb must be [T,H,W,3] uint8, got {frames.shape} {frames.dtype}")
        T, H, W = frames.shape[:3]
        K = len(self.landmark_ids)
        step_ms = 1000.0 / float(fps if fps else 24.0)

        landmarks_xy = np.zeros((T, K, 2), dtype=np.float32)
        transform = np.tile(np.eye(4, dtype=np.float32), (T, 1, 1))
        face_valid = np.zeros(T, dtype=np.uint8)
        face_bbox = np.zeros((T, 4), dtype=np.float32)

        for t in range(T):
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(frames[t]),
            )
            # Timestamps must strictly increase, so derive them from the frame index rather
            # than from wall clock, and keep the cursor moving across clips.
            ts_ms = self._ts_cursor_ms + int(round(t * step_ms))
            result = self.landmarker.detect_for_video(mp_image, ts_ms)

            if not result.face_landmarks:
                continue
            face = result.face_landmarks[0]
            pts = np.array([[lm.x * W, lm.y * H] for lm in face], dtype=np.float32)

            face_valid[t] = 1
            landmarks_xy[t] = pts[self.landmark_ids]
            face_bbox[t] = (
                float(np.clip(pts[:, 0].min(), 0, W)), float(np.clip(pts[:, 1].min(), 0, H)),
                float(np.clip(pts[:, 0].max(), 0, W)), float(np.clip(pts[:, 1].max(), 0, H)),
            )
            if result.facial_transformation_matrixes:
                transform[t] = np.asarray(
                    result.facial_transformation_matrixes[0], dtype=np.float32,
                    # [0]: default obtaining the first face's transformation matrix.
                ).reshape(4, 4)

        self._ts_cursor_ms += int(round(T * step_ms)) + 1
        # +1: ensure the next clip starts later than the end of the current clip.
        return {
            "landmarks_xy": landmarks_xy,
            "mediapipe_transform": transform,
            "face_valid": face_valid,
            "face_bbox": face_bbox,
        }
