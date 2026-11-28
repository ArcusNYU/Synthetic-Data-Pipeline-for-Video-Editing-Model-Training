"""
[OOD standalone segmentation helper.]

Reads a single source clip `{clip_id}.mp4` from the OOD folder, runs the SAME
Sapiens2 seg recipe main.py / demo.py use (utils/parse.py :: SapiensParser),
and writes the resulting binary mask sequence back into the OOD folder as:

    masks.npz       [T,H,W] uint8 in {0,1}, key "mask"  (the M_raw the pipeline reads)
    masks_raw.mp4   [T,H,W,3] uint8 visualization (foreground = 255)

Recipe (identical to demo.py stage_compose so masks.npz is drop-in compatible):
    parsing = parser.parse_video(video_rgb)                       # [T,H,W] class ids
    mask    = SapiensParser.select(parsing, label_ids)            # binary {0,1}
    mask    = SapiensParser.morphological_close(mask, k, iters)   # seal holes
    mask    = SapiensParser.smooth(mask, k)                       # temporal majority

Usage:
    python OOD/seg.py                          # resolve meta.json, then auto-detect the source mp4
    python OOD/seg.py --label-ids 4            # hair only (default)
    python OOD/seg.py --label-ids 3 4          # face_neck + hair
"""
from __future__ import annotations
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "8")
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")  # for A100

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent
for _p in (str(PROJECT_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.io import write_mp4

logger = logging.getLogger("ood.seg")

# Sapiens2 class 4 = Hair (see utils/parse.py header for the full 29-class table).
DEFAULT_LABEL_IDS = (4,)
DEFAULT_SEG_WEIGHT = PROJECT_ROOT / "weights/Sapiens"

# Outputs / control videos this repo generates -- excluded when auto-detecting the source clip.
_GENERATED = {
    "bald.mp4", "bald_raw.mp4", "transfer.mp4", "transfer_raw.mp4", "masked_transfer.mp4", "masks_raw.mp4",
    "ctrl_bald.mp4", "masks_bald.mp4", "ctrl_transfer.mp4", "masks_transfer.mp4",
    "bald_blend.mp4", "transfer_blend.mp4", "train.mp4",
}


def _resolve_clip_id(root: Path, clip_id: Optional[str]) -> str:
    """Resolve an explicit id, metadata id, or the sole non-generated mp4."""
    if clip_id:
        return clip_id
    for name in ("meta.json", "manifest.json"):
        path = root / name
        if not path.exists():
            continue
        try:
            candidate = (json.loads(path.read_text(encoding="utf-8")) or {}).get("clip_id")
        except (OSError, json.JSONDecodeError):
            continue
        if candidate and (root / f"{candidate}.mp4").exists():
            return str(candidate)

    cands = [p for p in sorted(root.glob("*.mp4")) if p.name not in _GENERATED]
    if len(cands) != 1:
        raise FileNotFoundError(
            f"cannot infer the source clip from meta.json or the mp4 files in {root}; "
            f"non-generated candidates: {[p.name for p in cands]}"
        )
    return cands[0].stem


def _read_video_rgb(path: Path) -> np.ndarray:
    """mp4 -> [T,H,W,3] uint8 RGB (ALL frames; no trim / no pad)."""
    from decord import VideoReader, cpu

    vr = VideoReader(str(path), ctx=cpu(0))
    return vr.get_batch(range(len(vr))).asnumpy()


def _mask_to_video(mask: np.ndarray) -> np.ndarray:
    """[T,H,W] {0,1} -> [T,H,W,3] uint8 grayscale (foreground = 255)."""
    m = (mask > 0).astype(np.uint8) * 255
    return np.repeat(m[..., None], 3, axis=-1)


def segment_clip(
    root: Path,
    clip_id: Optional[str] = None,
    label_ids=DEFAULT_LABEL_IDS,
    seg_weight: Path = DEFAULT_SEG_WEIGHT,
    device: str = "cuda",
    batch_size: int = 8,
    closing_kernel_size: int = 3,
    closing_iterations: int = 1,
    temporal_smooth_k: int = 3,
    fps: int = 24,
) -> None:
    from utils.parse import SapiensParser

    cid = _resolve_clip_id(root, clip_id)
    video_path = root / f"{cid}.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"clip video not found: {video_path}")

    logger.info("[seg] reading %s", video_path.name)
    video_rgb = _read_video_rgb(video_path)  # [T,H,W,3] uint8
    T, H, W, _ = video_rgb.shape
    logger.info("[seg] decoded %d frames @ %dx%d", T, W, H)

    logger.info("[seg] Sapiens2 parse (label_ids=%s)", list(label_ids))
    parser = SapiensParser(seg_weight, device=device, batch_size=batch_size)
    parsing = parser.parse_video(video_rgb)                              # [T,H,W] class ids
    mask = SapiensParser.select(parsing, list(label_ids))               # {0,1}
    mask = SapiensParser.morphological_close(mask, closing_kernel_size, closing_iterations)
    mask = SapiensParser.smooth(mask, k=temporal_smooth_k)
    mask = mask.astype(np.uint8)

    npz_path = root / "masks.npz"
    mp4_path = root / "masks_raw.mp4"
    np.savez_compressed(npz_path, mask=mask)
    write_mp4(_mask_to_video(mask), mp4_path, fps=fps)

    coverage = float(mask.mean())
    logger.info(
        "[seg] wrote %s + %s (coverage %.3f%% of pixels)",
        npz_path.name, mp4_path.name, coverage * 100,
    )


def main() -> None:
    p = argparse.ArgumentParser("OOD Sapiens2 segmentation -> masks.npz + masks_raw.mp4")
    p.add_argument("--root", default=str(_HERE), help="OOD folder holding {clip_id}.mp4 (default: this script's dir)")
    p.add_argument("--clip-id", default=None,
                   help="optional override; normally read from meta.json or inferred automatically")
    p.add_argument("--label-ids", type=int, nargs="+", default=list(DEFAULT_LABEL_IDS),
                   help="Sapiens2 class ids to merge into the mask (default: 4=Hair)")
    p.add_argument("--seg-weight", default=str(DEFAULT_SEG_WEIGHT), help="local HF snapshot dir for facebook/sapiens2-seg-1b")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--closing-kernel-size", type=int, default=3)
    p.add_argument("--closing-iterations", type=int, default=1)
    p.add_argument("--temporal-smooth-k", type=int, default=3)
    p.add_argument("--fps", type=int, default=24)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    segment_clip(
        root=Path(args.root).resolve(),
        clip_id=args.clip_id,
        label_ids=tuple(args.label_ids),
        seg_weight=Path(args.seg_weight),
        device=args.device,
        batch_size=args.batch_size,
        closing_kernel_size=args.closing_kernel_size,
        closing_iterations=args.closing_iterations,
        temporal_smooth_k=args.temporal_smooth_k,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()
