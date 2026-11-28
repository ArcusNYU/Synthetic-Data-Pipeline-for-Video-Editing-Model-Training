"""
[6DRepNet head-pose estimator -- OOD pipeline step A.2]
Reference: https://github.com/thohemp/6DRepNet

API:
    pose = HeadPoseEstimator(weight_path, device="cuda", batch_size=81)
    out  = pose.infer_video(frames_rgb, boxes=face_bbox_xyxy)   # [T,H,W,3] uint8 RGB
    # out = {"ortho6d" [T,6], "rotation_matrix" [T,3,3], "quaternion" [T,4],
    #        "euler_deg" [T,3], "pose_valid" [T]}

NOTE:
- The network is a head-pose REGRESSOR, not a detector: it wants a face crop. `boxes`
  comes from the MediaPipe face landmarker (OOD/media.py), so the two models of step A
  share one detection pass and is based on `pose_valid` condition.
  Frames without a box are skipped and filled with the identity rotation.
- Crop convention is copied from the upstream demo: expand the face box by 20% of the
  opposite side, resize the short side to 224, center-crop 224, ImageNet normalize.
- Input frames are RGB (decord/`utils.io` convention). The upstream `SixDRepNet_Detector.
  predict` starts with cv2.cvtColor(BGR2RGB) only because it is fed cv2.imread output --
  converting here would feed the network channel-swapped images.
- The whole clip is one batch by default: the model is ~150MB and 81 crops at 224x224 are
  nothing on an A100, so it can stay GPU-resident for the entire dataset run.
- Euler convention (geometry.npz contract): columns are (pitch, yaw, roll) in DEGREES,
  the X-Y-Z decomposition of the predicted rotation matrix R = Rz(roll) Ry(yaw) Rx(pitch),
  right-handed, each angle in [-180, 180]. Identical to what upstream `predict` returns.
  (Upstream's draw_axis negates yaw, but that is a drawing-only convention -- the stored
  values are NOT negated.)
"""
# FIXME: 对于缺失值例如valid为False的情况 可以使用插值的方法进行补全

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch

# OOD/ -> repo root; the 6DRepNet checkout is vendored at <root>/6DRepNet.
_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent
SIXDREPNET_DIR = PROJECT_ROOT / "6DRepNet" / "sixdrepnet"

if str(_HERE) not in sys.path:                     # sibling modules stay importable
    sys.path.insert(0, str(_HERE))
from geom import rotmat_to_quat                    # noqa: E402

_INPUT_SIZE = 224
_BBOX_PAD = 0.2                                    # FIXME?? upstream demo.py face-box expansion 设置进入config中
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ------------------------------------------------------------
# Vendored-package import
# ------------------------------------------------------------
def _import_sixdrepnet(repo_dir: Path) -> Tuple[type, ModuleType]:
    """Import 6DRepNet's `model.SixDRepNet` + `utils` without poisoning our own `utils`.

    NOTE:
    The upstream package uses FLAT imports (`import utils`, `from backbone.repvgg import
    ...`), so its directory has to be on sys.path -- and then its `utils.py` shadows FACET's
    `utils/` package for every later import. So: stash our `utils` module, import theirs,
    then restore. `model` keeps a reference to the module object in its globals, so it goes
    on working after the name is dropped from sys.modules.

    We deliberately do NOT import the installed `sixdrepnet` package (its __init__ appends
    to sys.path and only re-exports the single-image detector wrapper, which has no batch
    entry point and no way to read back the raw 6D vector).
    """
    repo_dir = Path(repo_dir)
    if not (repo_dir / "model.py").exists():
        raise FileNotFoundError(
            f"6DRepNet source not found at {repo_dir}; expected the upstream "
            f"`sixdrepnet` directory (model.py / utils.py / backbone/)."
        )
    ours = sys.modules.pop("utils", None)
    sys.path.insert(0, str(repo_dir))
    try:
        sixd_utils = importlib.import_module("utils")
        sixd_model = importlib.import_module("model")
    finally:
        try:
            sys.path.remove(str(repo_dir))
        except ValueError:
            pass
        sys.modules.pop("utils", None)
        if ours is not None:
            sys.modules["utils"] = ours
    return sixd_model.SixDRepNet, sixd_utils


# ------------------------------------------------------------
# Public class
# ------------------------------------------------------------
class HeadPoseEstimator:
    """Stateful, GPU-resident 6DRepNet wrapper with batched whole-clip inference."""

    def __init__(
        self,
        weight_path: str | Path,
        device: torch.device | str = "cuda",
        batch_size: int = 81,
        bbox_pad: float = _BBOX_PAD,
        repo_dir: str | Path = SIXDREPNET_DIR,
    ):
        net_cls, sixd_utils = _import_sixdrepnet(Path(repo_dir))
        self._ortho6d_to_rotmat = sixd_utils.compute_rotation_matrix_from_ortho6d
        self._rotmat_to_euler = sixd_utils.compute_euler_angles_from_rotation_matrices

        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.bbox_pad = float(bbox_pad)

        # NOTE:deploy=True: the released 6DRepNet_300W_LP_AFLW2000.pth is a REPARAMETERIZED
        # RepVGG checkpoint (single fused 3x3 conv per block), so the model has to be built
        # in deploy mode or load_state_dict finds rbr_dense/rbr_1x1 keys that do not exist.
        # pretrained=False only disables loading an ImageNet RepVGG *backbone* file; the
        # head-pose weights arrive through the explicit load_state_dict below.
        model = net_cls(
            backbone_name="RepVGG-B1g2", backbone_file="", deploy=True, pretrained=False,
        )
        state = torch.load(str(weight_path), map_location="cpu", weights_only=False)
        if isinstance(state, dict) and "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
        model.eval().to(self.device)
        self.model = model

    # ---- preprocessing ----
    def _crop(self, frame_rgb: np.ndarray, box: np.ndarray) -> np.ndarray:
        """Face box -> [224,224,3] float32 CHW-ready crop (ImageNet normalized, RGB)."""
        # 1. bbox crop:
        H, W = frame_rgb.shape[:2]
        x0, y0, x1, y1 = (float(v) for v in box)
        bw, bh = abs(x1 - x0), abs(y1 - y0)
        # NOTE: Upstream pads the x range by the box HEIGHT and the y range by the box WIDTH.
        # It looks like a transposition slip, but it is part of the evaluated recipe, so
        # keep it verbatim -- the network was benchmarked with exactly these crops.
        x0 = max(0, int(x0 - self.bbox_pad * bh))
        y0 = max(0, int(y0 - self.bbox_pad * bw))
        x1 = min(W, int(x1 + self.bbox_pad * bh))
        y1 = min(H, int(y1 + self.bbox_pad * bw))
        crop = frame_rgb[y0:y1, x0:x1]
        if crop.size == 0:
            crop = frame_rgb

        # 2. resize & center crop:
        # transforms.Resize(224) + CenterCrop(224): short side -> 224, then center crop.
        h, w = crop.shape[:2]
        s = _INPUT_SIZE / float(min(h, w))
        nh, nw = max(int(round(h * s)), _INPUT_SIZE), max(int(round(w * s)), _INPUT_SIZE)
        crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, left = (nh - _INPUT_SIZE) // 2, (nw - _INPUT_SIZE) // 2
        crop = crop[top:top + _INPUT_SIZE, left:left + _INPUT_SIZE]

        x = crop.astype(np.float32) / 255.0
        return (x - _IMAGENET_MEAN) / _IMAGENET_STD

    # ---- forward ----
    def _forward_ortho6d(self, x: torch.Tensor) -> torch.Tensor:
        """[B,3,224,224] -> [B,6] raw continuous 6D rotation representation.

        `SixDRepNet.forward` already collapses the 6D vector into a rotation matrix, so the
        backbone is walked by hand to intercept `linear_reg`'s output. Re-deriving the 6D
        vector from the matrix is not possible (the Gram-Schmidt step in
        compute_rotation_matrix_from_ortho6d discards the two vectors' magnitudes), and
        patching the vendored file would mean shipping a modified upstream repo.
        """
        net = self.model
        x = net.layer0(x)
        x = net.layer1(x)
        x = net.layer2(x)
        x = net.layer3(x)
        x = net.layer4(x)
        x = net.gap(x)
        x = torch.flatten(x, 1)
        return net.linear_reg(x)

    @torch.no_grad()
    def infer_video(
        self,
        frames_rgb: np.ndarray,                     # [T,H,W,3] uint8 RGB
        boxes: Optional[np.ndarray] = None,         # [T,4] face bbox (x0,y0,x1,y1) pixels
        valid: Optional[np.ndarray] = None,         # [T] bool/uint8 detection flags
    ) -> Dict[str, np.ndarray]:
        """Batched head pose over a whole clip.

        `boxes=None` runs on the full frames, which is only sensible for pre-cropped
        portrait clips -- the data pipeline always passes MediaPipe boxes.

        Frames marked invalid (no face detected) are never fed to the network; their rows
        are filled with the identity rotation / zero angles and pose_valid=0, so consumers
        must gate on pose_valid rather than on the values themselves.
        """
        frames = np.asarray(frames_rgb)
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
            raise ValueError(f"frames_rgb must be [T,H,W,3] uint8, got {frames.shape} {frames.dtype}")
        T, H, W = frames.shape[:3]

        if boxes is None:
            boxes = np.tile(np.array([0, 0, W, H], dtype=np.float32), (T, 1))
            ok = np.ones(T, dtype=bool)
        else:
            boxes = np.asarray(boxes, dtype=np.float32).reshape(T, 4)
            ok = np.isfinite(boxes).all(axis=1)
            ok &= (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        if valid is not None:
            ok &= np.asarray(valid).reshape(T) > 0

        ortho6d = np.zeros((T, 6), dtype=np.float32)
        rotmat = np.tile(np.eye(3, dtype=np.float32), (T, 1, 1))
        euler = np.zeros((T, 3), dtype=np.float32)

        idx = np.flatnonzero(ok)
        for s in range(0, idx.size, self.batch_size):
            chunk = idx[s:s + self.batch_size]
            crops = np.stack([self._crop(frames[i], boxes[i]) for i in chunk])   # [B,224,224,3]
            xb = torch.from_numpy(np.ascontiguousarray(crops.transpose(0, 3, 1, 2)))
            xb = xb.to(self.device, non_blocking=True)

            o6d = self._forward_ortho6d(xb)                                      # [B,6]
            rmat = self._ortho6d_to_rotmat(o6d)                                  # [B,3,3]
            eul = self._rotmat_to_euler(rmat) * 180.0 / np.pi                    # [B,3] deg

            ortho6d[chunk] = o6d.float().cpu().numpy()
            rotmat[chunk] = rmat.float().cpu().numpy()
            euler[chunk] = eul.float().cpu().numpy()

        quat = rotmat_to_quat(rotmat)
        quat[~ok] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)             # identity
        return {
            "ortho6d": ortho6d,
            "rotation_matrix": rotmat,
            "quaternion": quat,
            "euler_deg": euler,
            "pose_valid": ok.astype(np.uint8),
        }

    # ---- meta.json helper ----
    @staticmethod
    def pose_percentiles(euler_deg: np.ndarray, pose_valid: np.ndarray) -> Dict[str, float]:
        """meta.json "pose" block: the p10/p90 spread of yaw and pitch over VALID frames.

        Percentiles -> The block describes how much head rotation a clip
        covers, which is what donor/acceptor matching and coverage analysis consume.
        Returns an empty dict when no frame has a pose -- the caller then skips the block
        instead of writing NaNs into meta.json.
        """
        e = np.asarray(euler_deg, dtype=np.float64).reshape(-1, 3)
        ok = np.asarray(pose_valid).reshape(-1) > 0
        if not ok.any():
            return {}
        pitch, yaw = e[ok, 0], e[ok, 1]
        return {
            "yaw_p10": float(np.percentile(yaw, 10)),
            "yaw_p90": float(np.percentile(yaw, 90)),
            "pitch_p10": float(np.percentile(pitch, 10)),
            "pitch_p90": float(np.percentile(pitch, 90)),
        }
