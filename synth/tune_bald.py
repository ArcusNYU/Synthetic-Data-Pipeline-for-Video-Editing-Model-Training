#!/usr/bin/env python3
"""Tune the bald.mp4 composite offline, against an already-generated bald_raw.mp4.

stage_bald builds bald.mp4 in one call:

    bald = paste_back_video(gt, teacher, masks, dilate_size=blend_dilate_size,
                            core_grow_px=bald_video_core_grow_px,
                            feather_px=bald_video_feather_px,
                            color_match=bald_video_color_match)

This script drives that exact call (imported from geom, not re-implemented) over a sweep of the
knobs, so a combo that looks right here can be copied into Config /
--blend-dilate-size / --bald-video-core-grow / --bald-video-feather. 
It needs only what the bald stage leaves next to a clip:

    bald_raw.mp4    the VACE teacher                             (fg of the blend)
    <clip>.mp4      the source clip                              (bg pasted back)
    masks.npz       the hair mask                                (drives edit_alpha)

The mask is masks.npz -- the SAME tight parser silhouette stage_bald hands edit_alpha
(clip.read_masks()), so this tunes exactly what production composites. It is tight on purpose: its
boundary is where the parser decided the hair ends, so the GT just OUTSIDE it still carries the soft
hair-edge pixels the parser dropped. That is the whole reason the composite has to DILATE the mask -- at
dilate_size=1 the alpha==1 core sits right on that boundary and the paste-back returns those
strands. Growing the core buries them; a wider/softer ramp hides the step. (If only the dilated
masks.mp4 is present it is eroded back by --gen-dilate-size as an approximate fallback, but masks.npz
is the real silhouette -- prefer it.)

What bounds the knobs: VACE repaints INSIDE --gen-dilate-size and copies the input outside it, so its
output carries a seam of its own at that mask edge (gen_dilate_size//2 px out) -- bright
generated scalp meeting untouched GT. The composite must reach alpha 0 BEFORE that edge, or it
blends VACE's seam into bald.mp4 on top of the one it is there to hide, and you get two rings.
So `reach` really does have to fit inside the budget; if it does not, the fix is a bigger
--gen-dilate-size (and a regenerated bald_raw.mp4), not a bigger feather. Four readouts:
    solid    radius the composite is PURE teacher out to. Inward feather costs feather+1 px;
             feather=0 costs nothing. Its job is burying parser-missed soft strands, so this --
             not reach -- is what leak% answers to.
    reach    where alpha hits 0, i.e. the outer line nothing crosses. Must stay under the budget.
             It does NOT move with feather any more; only dilate and core widen it.
    leak%    how much of the hair the teacher cleared still shows through as GT -- i.e. residual
             strands, the "pixels outside the mask" complaint. Drive it to ~0 with solid.
    ring     mean |composite - GT| across the band where there was NO hair, i.e. the visible
             ring itself. Colour matching is what removes it; feather only spreads it.
    jitter   brightness flicker of the composite where the teacher shows (second time
             difference of the blurred luma), next to `vace`, the same for bald_raw.mp4. The
             per-frame membrane adds flicker the teacher does not have; --color-temporal
             smooths its field in time (geom._membrane_video), and jitter -> vace is the target.

Feather now trades against leak%, not against reach: every px of inward ramp is a px taken off
solid. So raise dilate/core and feather together, or leak% comes back.

Inputs default to the demo layout: <root>/bald/bald_raw.mp4 next to <root>/masks.npz.
Per combo it writes to <root>/tune_bald/:
    bald_<tag>.png        still of the diagnosed frame, full frame + zoom, with boundary lines
    bald_<tag>.mp4        the composite itself
    bald_<tag>_lines.mp4  fixed zoom on the head, three panels -- composite | teacher (bald_raw) |
                          flicker -- each with the same 1-source-px boundary lines:
                            red      VACE generation-mask edge (gen_dilate_size), VACE's own seam
                            magenta  alpha = 0, the outer edge of the blend (reach)
                            cyan     alpha = 1, the inner edge of the feather ramp (solid)
                          flicker is how much MORE the composite changed since the previous frame
                          than the GT did, white at 16+ levels. A shimmer that hugs magenta/cyan is
                          the blend edge moving with the mask; one that hugs red, or already shows
                          in the teacher panel, is VACE.

--blend-dilate-size defaults to 15, the locked base dilation every demo.py blend shares; the
examples below sweep core (--c) and feather (--f) on top of it.

Recommended testing order (see --help epilogue):
    1. hair first: hold feather at 0, sweep core up until leak% ~ 0      -> fixes residual strands
    2. ring next : keep --color-match membrane, add feather AND the same px back onto --c
    3. finalise  : eyeball the mp4/contours of the 2-3 finalists, commit the trio to Config

Only numpy + opencv are needed (no torch): `pip install numpy opencv-python`.

Examples
--------
    python tune_bald.py -i 0                  # d15_c0_f6 on synth/samples/instance0
    python tune_bald.py -i 0 --no-video --c 0,4,8,12,16 --f 0
    python tune_bald.py -i 0 --c 10 --f 6,9,12,15
    python tune_bald.py -i 0 --frame 40       # diagnose a specific frame
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
SAMPLES = _HERE / "samples"     # instance0/, instance1/, ... as in demo.py

from geom import (                                                           # noqa: E402
    dilate_mask_seq, drop_faint_fragments, drop_hair_specks, edit_alpha, edit_alpha_reach, edit_alpha_solid,
    gen_mask_seq, letterbox_mask, paste_back_video, settle_islands,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("tune_bald")

# Filenames stage_bald / vace_api leave in a clip folder, so the source clip can be auto-found as
# "the mp4 that is none of these".
_GENERATED_MP4 = {
    "bald_raw.mp4", "bald.mp4", "transfer.mp4", "transfer_raw.mp4", "masked_transfer.mp4",
    "masks_raw.mp4", "ctrl_bald.mp4", "masks_bald.mp4",
    "ctrl_transfer.mp4", "masks_transfer.mp4", "bald_blend.mp4", "transfer_blend.mp4",
    "train.mp4",
}


def _manifest_gen_dilate_size(root: Path) -> Tuple[Optional[int], Dict[str, float]]:
    """Bald-generation mask recorded by either current or legacy demo manifests:
    (gen_dilate_size, the island settings). The settings are {} for clips generated with plain
    dilation. Runs from the short-lived smaller kernel for the islands besides the largest
    (gen_minor_dilate_size) are redrawn with the uniform one."""
    path = root / "manifest.json"
    if not path.exists():
        return None, {}
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        bald = manifest.get("bald_video") or manifest.get("bald") or {}
        value = bald.get("gen_dilate_size", bald.get("dilate_size"))
        islands = {key: float(bald[key])
                   for key in ("gen_token_px", "gen_fill_hole_frac", "gen_speck_frac",
                               "gen_fragment_min_contrast", "gen_island_min_frames")
                   if bald.get(key) is not None}
        return (None if value is None else int(value)), islands
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        logger.warning("[load] could not read gen_dilate_size from %s: %s", path, exc)
        return None, {}


# ============================================================
# I/O (cv2 only -- previews, not the production ffmpeg pipeline)
# ============================================================
def read_video_rgb(path: Path) -> np.ndarray:
    """mp4 -> [T,H,W,3] uint8 RGB via cv2 (BGR on the wire)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open {path}")
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"{path} decoded to 0 frames")
    return np.stack(frames, axis=0)


def _ffmpeg_cmd(w: int, h: int, fps: float, path: Path, crf: int) -> List[str]:
    return [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-r", str(float(fps)),
        "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(int(crf)), "-an",
        str(path),
    ]


def _write_mp4_ffmpeg(frames: np.ndarray, path: Path, fps: float) -> bool:
    """[T,H,W,3] uint8 RGB -> H.264/yuv420p mp4 by piping raw frames to ffmpeg.

    This is the ONLY encoding VS Code / browsers (Chromium `<video>`) can actually
    play; cv2's `mp4v` fourcc emits MPEG-4 Part 2, which they refuse to decode and
    show as unsupported binary. Mirrors the production encoder in utils/io.py.
    Returns False if ffmpeg is not on PATH.
    """
    if shutil.which("ffmpeg") is None:
        return False
    f = np.ascontiguousarray(frames, dtype=np.uint8)
    # yuv420p needs even dimensions; pad one black row/col if the sheet is odd-sized.
    h, w = f.shape[1], f.shape[2]
    ph, pw = h % 2, w % 2
    if ph or pw:
        f = np.pad(f, ((0, 0), (0, ph), (0, pw), (0, 0)), mode="edge")
        h, w = f.shape[1], f.shape[2]
    proc = subprocess.Popen(_ffmpeg_cmd(w, h, fps, path, crf=18),
                            stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    _, err = proc.communicate(f.tobytes())
    if proc.returncode != 0:
        logger.error("  ffmpeg failed for %s: %s", path.name, err.decode(errors="ignore")[:300])
        return False
    return True


def write_video_rgb(frames: np.ndarray, path: Path, fps: float) -> bool:
    """[T,H,W,3] uint8 RGB -> mp4. Returns False if no encoder was available.

    Prefers ffmpeg (H.264/yuv420p) so the preview is playable in VS Code / browsers;
    falls back to cv2 H.264 (`avc1`) and finally cv2 `mp4v` when ffmpeg is missing.
    """
    if _write_mp4_ffmpeg(frames, path, fps):
        return True

    t, h, w = frames.shape[:3]
    for fourcc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), float(fps), (w, h))
        if not writer.isOpened():
            continue
        for f in frames:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()
        if fourcc == "mp4v":
            logger.warning("  ffmpeg/avc1 unavailable; wrote %s with cv2 'mp4v' -- VS Code / "
                           "browsers cannot preview this codec (players like VLC can).", path.name)
        return True

    logger.error("  no mp4 encoder available; skipping %s (PNG still written)", path.name)
    return False


def write_video_stream(
    frames: Iterable[np.ndarray], path: Path, fps: float, size: Tuple[int, int], crf: int = 12,
) -> bool:
    """Like write_video_rgb, but encodes one frame at a time, so a wide zoomed sheet never has to
    sit in memory whole. `size` is (h, w), even, and every frame must match it.

    crf 12 rather than 18: the point of this video is a few levels of frame-to-frame shimmer, and
    the encoder's own temporal noise must stay well below that.
    """
    h, w = size
    if shutil.which("ffmpeg") is not None:
        proc = subprocess.Popen(_ffmpeg_cmd(w, h, fps, path, crf),
                                stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for f in frames:
                proc.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
        except BrokenPipeError:
            pass
        finally:
            proc.stdin.close()
        err = proc.stderr.read()
        proc.wait()
        if proc.returncode != 0:
            logger.error("  ffmpeg failed for %s: %s", path.name, err.decode(errors="ignore")[:300])
            return False
        return True

    for fourcc in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), float(fps), (w, h))
        if not writer.isOpened():
            continue
        for f in frames:
            writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        writer.release()
        return True
    logger.error("  no mp4 encoder available; skipping %s", path.name)
    return False


def erode_seq(masks: np.ndarray, kernel_size: int) -> np.ndarray:
    """Per-frame ellipse erosion of a [T,H,W] {0,1} mask -- the inverse of dilate_mask_seq."""
    k = int(kernel_size)
    if k <= 1:
        return (np.asarray(masks) > 0).astype(np.uint8)
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = (np.asarray(masks) > 0).astype(np.uint8)
    return np.stack([cv2.erode(m[t], kernel) for t in range(m.shape[0])], axis=0)


def load_masks(
    path: Path, num_frames: int, dilated_by: int, force_raw: bool, keys: Tuple[str, ...] = ("mask",),
) -> np.ndarray:
    """Load the hair mask as the TIGHT silhouette edit_alpha expects -> [T,H,W] uint8.

    .npz is taken as the silhouette directly, from the first of `keys` it holds. An .mp4 is
    assumed to be the dilated mask the pipeline uploads, so it is eroded back by `dilated_by`
    unless --mask-raw says otherwise.
    """
    if path.suffix == ".npz":
        with np.load(path) as data:
            key = next((k for k in keys if k in data.files), data.files[0])
            arr = np.asarray(data[key])
        if arr.ndim == 4 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        m = (arr > 0).astype(np.uint8)
        logger.info("[mask] %s: silhouette read directly, shape %s", path.name, m.shape)
    else:
        v = read_video_rgb(path)
        m = (v.mean(axis=-1) > 127).astype(np.uint8)
        if force_raw or dilated_by <= 1:
            logger.info("[mask] %s: used as-is (%d frames)", path.name, m.shape[0])
        else:
            m = erode_seq(m, dilated_by)
            logger.warning(
                "[mask] %s is the DILATED mask; eroded by kernel %d to approximate the "
                "silhouette. Drop the real masks.npz next to it for an exact match.",
                path.name, dilated_by,
            )
    return _fit_frames(m, num_frames)


def _fit_frames(arr: np.ndarray, num_frames: int) -> np.ndarray:
    n = arr.shape[0]
    if n == num_frames:
        return arr
    if n > num_frames:
        return arr[:num_frames]
    pad = np.repeat(arr[-1:], num_frames - n, axis=0)
    return np.concatenate([arr, pad], axis=0)


# ============================================================
# Metrics + diagnostics
# ============================================================
def hair_leak(
    gt: np.ndarray, teacher: np.ndarray, alpha: np.ndarray, mask: np.ndarray,
    painted: int, change_thr: int = 24, covered_thr: float = 0.5,
) -> float:
    """Fraction of the hair the teacher removed that the composite still shows as GT.

    Where the teacher differs from the GT it removed hair (repainted scalp). Where the composite's
    alpha is low there, the GT -- the original hair -- is what survives. That intersection is
    exactly the "residual strands outside the mask" the eye catches, as a fraction of everything
    the teacher cleared. 0 means the core buried all of it; a few percent is a visible fringe.
    """
    band = (dilate_mask_seq(mask, kernel_size=2 * int(painted) + 1) > 0) & (np.asarray(mask) == 0)
    removed = (np.abs(gt.astype(np.int16) - teacher.astype(np.int16)).max(-1) > int(change_thr))
    removed &= band
    total = int(removed.sum())
    if total == 0:
        return 0.0
    showing = removed & (np.asarray(alpha) < float(covered_thr))
    return float(showing.sum()) / float(total)


def lowfreq_jitter(video: np.ndarray, alpha: np.ndarray, sigma_px: float = 4.0) -> float:
    """Mean |L(t+1) - 2 L(t) + L(t-1)| over alpha > 0, L = luma blurred by `sigma_px` -> levels.

    A brightness flicker is a second difference in time -- a patch goes up and comes back --
    while steady motion barely registers in one, and the blur keeps texture and codec grain out.
    Motion still leaves a floor, so read it only against other settings on the same
    bald_raw.mp4, never as an absolute.
    """
    n = video.shape[0]
    if n < 3:
        return 0.0
    luma = np.array([0.299, 0.587, 0.114], np.float32)

    def low(t: int) -> np.ndarray:
        return cv2.GaussianBlur(video[t].astype(np.float32) @ luma, (0, 0), sigma_px)

    prev, cur = low(0), low(1)
    total, count = 0.0, 0
    for t in range(1, n - 1):
        nxt = low(t + 1)
        m = np.asarray(alpha[t]) > 0
        if m.any():
            total += float(np.abs(nxt - 2.0 * cur + prev)[m].sum())
            count += int(m.sum())
        prev, cur = cur, nxt
    return total / count if count else 0.0


def band_ring(
    gt: np.ndarray, comp: np.ndarray, alpha: np.ndarray, mask: np.ndarray,
    hair_pad: int = 4,
) -> float:
    """Mean |composite - GT| across the transition band, where there was no hair -> 0-255.

    In the band the composite is a mixture of teacher and GT. Where hair was, a difference is the
    point. Where there was NOT, the two should already agree, so anything left is the teacher's
    colour offset bleeding through -- which is exactly the ring the eye picks up. Colour matching
    drives this down; widening the feather does not, it only spreads it thinner.
    """
    band = (np.asarray(alpha) > 0.0) & (np.asarray(alpha) < 1.0)
    band &= dilate_mask_seq(mask, kernel_size=2 * int(hair_pad) + 1) == 0
    if not band.any():
        return 0.0
    diff = np.abs(gt.astype(np.int16) - comp.astype(np.int16)).max(-1)
    return float(diff[band].mean())


# Boundary lines, shared by the still and the lines video, painted in this order (later wins).
_C_SILHOUETTE = (255, 255, 0)   # yellow : parser silhouette (still only)
_C_SOLID = (0, 255, 255)        # cyan   : alpha reaches 1, inner edge of the feather ramp
_C_REACH = (255, 0, 255)        # magenta: alpha reaches 0, outer edge of the blend
_C_VACE = (255, 0, 0)           # red    : VACE generation-mask edge, i.e. VACE's own seam
_SOLID_ALPHA = 0.99             # smoothstep + blur only approaches 1
_FLICKER_FULL = 16              # excess frame-to-frame change (8-bit levels) drawn as full white
_LABEL_H = 22
_HEADER_H = 24
_GUTTER = 4                     # even, like every other offset, so lines stay on the 4:2:0 grid


def _frame_edge(mask2d: np.ndarray) -> np.ndarray:
    """[H,W] mask -> [H,W] bool of its outermost pixels, minus the picture border.

    A mask that runs off the frame has no seam there, so the border rows/cols are dropped.
    """
    edge = np.zeros(np.asarray(mask2d).shape, np.uint8)
    cv2.drawContours(edge, _contours(mask2d), -1, 1, 1)
    edge[0, :] = edge[-1, :] = 0
    edge[:, 0] = edge[:, -1] = 0
    return edge > 0


def _boundary_edges(
    alpha2d: np.ndarray, gen2d: np.ndarray,
) -> List[Tuple[np.ndarray, Tuple[int, int, int]]]:
    """(edge, colour) for the blend's alpha=1 and alpha=0 lines and VACE's mask edge."""
    return [
        (_frame_edge(alpha2d >= _SOLID_ALPHA), _C_SOLID),
        (_frame_edge(alpha2d > 0), _C_REACH),
        (_frame_edge(gen2d), _C_VACE),
    ]


def _label(img: np.ndarray, text: str) -> np.ndarray:
    """Stack a black caption bar above an RGB panel."""
    h, w = img.shape[:2]
    bar = np.zeros((_LABEL_H, w, 3), np.uint8)
    cv2.putText(bar, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([bar, img], axis=0)


def _row(panels: List[Tuple[str, np.ndarray]]) -> np.ndarray:
    """Label and horizontally stack panels that already share a height."""
    return np.concatenate([_label(img, name) for name, img in panels], axis=1)


def _contours(mask2d: np.ndarray) -> list:
    m = (np.asarray(mask2d) > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cnts


def _bbox(mask2d: np.ndarray, pad: int, shape: Tuple[int, int]) -> Tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask2d > 0)
    h, w = shape
    if ys.size == 0:
        return 0, 0, w, h
    y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
    return x0, y0, x1, y1


def contact_sheet(
    gt: np.ndarray, teacher: np.ndarray, comp: np.ndarray, alpha: np.ndarray,
    mask: np.ndarray, gen_mask: np.ndarray, zoom_h: int = 300,
) -> np.ndarray:
    """One still per combo: full-frame row over a zoomed-boundary row.

    Contours make the geometry legible: yellow is the parser silhouette (where the mask thinks the
    hair ends), cyan is where alpha reaches 1 (the teacher wins outright inside it), magenta is
    where alpha reaches 0 (fully back to GT outside it), red is VACE's generation-mask edge. The
    residual-hair fix is cyan swallowing the strands just past yellow; the ramp is the band
    between cyan and magenta, and magenta must stay inside red.
    """
    heat = cv2.applyColorMap((np.clip(alpha, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)

    over = comp.copy()
    for edge, colour in [(_frame_edge(mask), _C_SILHOUETTE)] + _boundary_edges(alpha, gen_mask):
        over[edge] = colour

    full = _row([("GT (bg)", gt), ("teacher (fg)", teacher), ("composite", comp),
                 ("contours", over), ("alpha", heat)])

    x0, y0, x1, y1 = _bbox(gen_mask, pad=12, shape=mask.shape)
    scale = zoom_h / max(1, y1 - y0)
    def _crop(img):
        c = img[y0:y1, x0:x1]
        return cv2.resize(c, (max(1, int((x1 - x0) * scale)), zoom_h), interpolation=cv2.INTER_NEAREST)
    zoom = _row([("GT zoom", _crop(gt)), ("composite zoom", _crop(comp)),
                 ("contours zoom", _crop(over))])

    # Pad the narrower row so the two concatenate.
    width = max(full.shape[1], zoom.shape[1])
    def _pad(row):
        if row.shape[1] == width:
            return row
        return np.concatenate([row, np.zeros((row.shape[0], width - row.shape[1], 3), np.uint8)], axis=1)
    return np.concatenate([_pad(full), _pad(zoom)], axis=0)


def _upscale(img: np.ndarray, s: int) -> np.ndarray:
    """Nearest-neighbour upscale by an integer factor (works for bool masks too)."""
    return np.repeat(np.repeat(img, s, axis=0), s, axis=1)


def _legend_bar(width: int, items: List[Tuple[str, Tuple[int, int, int]]]) -> np.ndarray:
    bar = np.zeros((_HEADER_H, width, 3), np.uint8)
    x = 6
    for text, colour in items:
        cv2.putText(bar, text, (x, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
        x += cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0] + 18
    return bar


def lines_layout(gen_mask: np.ndarray) -> Tuple[Tuple[int, int, int, int], int, Tuple[int, int]]:
    """-> (crop box, zoom factor, (h, w) of every lines-video frame).

    The box is the union of VACE's mask over the whole clip, so the view never moves and every
    combo is framed identically. The factor is even: each source pixel then covers whole 2x2
    chroma blocks of the yuv420p encode, so a one-pixel line keeps its colour.
    """
    x0, y0, x1, y1 = _bbox(np.any(gen_mask > 0, axis=0), pad=12, shape=gen_mask.shape[1:3])
    s = 4 if (y1 - y0) <= 160 else 2
    h = _HEADER_H + _LABEL_H + (y1 - y0) * s
    w = 3 * (x1 - x0) * s + 2 * _GUTTER
    return (x0, y0, x1, y1), s, (h, w)


def lines_frames(
    gt: np.ndarray, teacher: np.ndarray, comp: np.ndarray, alpha: np.ndarray,
    gen_mask: np.ndarray, box: Tuple[int, int, int, int], scale: int,
    legend: List[Tuple[str, Tuple[int, int, int]]],
) -> Iterator[np.ndarray]:
    """Yield the lines video one frame at a time: composite | teacher | flicker, zoomed on `box`.

    Lines are one SOURCE pixel wide, painted after the upscale so they never thicken. Flicker is
    max(0, |comp_t - comp_t-1| - |gt_t - gt_t-1|) per pixel (max over RGB): the change the
    composite adds on top of the real motion, so a blend edge or a VACE seam that jumps between
    frames lights up while the head turning does not.
    """
    x0, y0, x1, y1 = box
    n = comp.shape[0]
    crop = np.s_[y0:y1, x0:x1]
    prev: Optional[Tuple[np.ndarray, np.ndarray]] = None
    for t in range(n):
        c = comp[t][crop].astype(np.int16)
        g = gt[t][crop].astype(np.int16)
        if prev is None:
            flicker = np.zeros(c.shape[:2], np.uint8)
        else:
            excess = np.abs(c - prev[0]).max(-1) - np.abs(g - prev[1]).max(-1)
            flicker = np.clip(excess * (255.0 / _FLICKER_FULL), 0, 255).astype(np.uint8)
        prev = (c, g)

        edges = [(_upscale(e[crop], scale), colour)
                 for e, colour in _boundary_edges(alpha[t], gen_mask[t])]
        panels = []
        for name, img in (
            ("composite", comp[t][crop]),
            ("teacher (bald_raw, before colour match)", teacher[t][crop]),
            ("flicker vs GT", np.repeat(flicker[..., None], 3, axis=-1)),
        ):
            up = _upscale(img, scale)
            for edge, colour in edges:
                up[edge] = colour
            panels.append(_label(up, name))
        gutter = np.full((panels[0].shape[0], _GUTTER, 3), 32, np.uint8)
        row = np.concatenate([panels[0], gutter, panels[1], gutter, panels[2]], axis=1)
        header = _legend_bar(row.shape[1], [(f"frame {t}/{n - 1}", (255, 255, 255))] + legend)
        yield np.concatenate([header, row], axis=0)


# ============================================================
# Driver
# ============================================================
def _find_clip(root: Path, explicit: Optional[str]) -> Path:
    if explicit:
        p = (root / explicit) if not Path(explicit).is_absolute() else Path(explicit)
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    cands = [p for p in root.glob("*.mp4") if p.name not in _GENERATED_MP4]
    if len(cands) != 1:
        raise SystemExit(
            f"could not auto-pick the source clip in {root} (found {[p.name for p in cands]}); "
            f"pass --clip"
        )
    return cands[0]


def add_root_args(p: argparse.ArgumentParser) -> None:
    """`-i/--instance` (as in demo.py) or an explicit `--root`; neither = the only instance."""
    g = p.add_mutually_exclusive_group()
    g.add_argument("--instance", "-i", default=None,
                   help="synth/samples/instance* folder, e.g. instance0 or 0; optional when "
                        "exactly one instance folder exists")
    g.add_argument("--root", default=None, help="any clip folder, instead of --instance")


def resolve_root(args: argparse.Namespace) -> Path:
    """Same rule as demo.py `_resolve_instance`, plus `--root` for folders outside synth/samples/."""
    if args.root:
        return Path(args.root).expanduser().resolve()
    if args.instance:
        folder = args.instance if args.instance.startswith("instance") else f"instance{args.instance}"
        root = SAMPLES / folder
        if not root.is_dir():
            raise SystemExit(f"instance folder not found: {root}")
        return root.resolve()
    found = sorted(p for p in SAMPLES.glob("instance*") if p.is_dir())
    if len(found) != 1:
        raise SystemExit(
            f"pass -i/--instance or --root; found {len(found)} instance folders under {SAMPLES}: "
            f"{[p.name for p in found]}"
        )
    return found[0].resolve()


def _ints(text: str) -> List[int]:
    return [int(x) for x in str(text).replace(" ", "").split(",") if x != ""]


def _floats(text: str) -> List[float]:
    return [float(x) for x in str(text).replace(" ", "").split(",") if x != ""]


def _temporal_combos(sigmas: List[float], bands: List[float]) -> List[Tuple[float, float]]:
    """(sigma, band) pairs; the band is meaningless with smoothing off, so sigma 0 runs once."""
    combos: List[Tuple[float, float]] = []
    for s in sigmas:
        for b in ([0.0] if s <= 0 else bands):
            if (s, b) not in combos:
                combos.append((s, b))
    return combos


_EPILOGUE = """
recommended testing order
-------------------------
  --blend-dilate-size stays at its default 15 (the locked base); every step tunes core (--c) and
  feather (--f). Add -i N to pick synth/samples/instanceN.
  0. SANITY: confirm what colour matching is worth on this clip.
       python tune_bald.py --no-video --c 6 --f 4 --color-match none
       python tune_bald.py --no-video --c 6 --f 4 --color-match membrane
     compare the `ring` column. If it barely moves, the ring is not a colour offset and no
     feather will fix it either -- look at bald/bald_raw.mp4 instead.
  1. HAIR (kill the leak): feather 0, grow the core until leak% ~ 0.
       python tune_bald.py --no-video --c 0,4,8,12,16 --f 0
     read down the leak% column and note the smallest `solid` that reaches ~0; that is how far the
     strands run past the silhouette, and it is the one thing feather cannot do for you.
  2. RING (soften the boundary): add feather, and add the SAME px back onto --c so `solid`
     does not move -- the ramp is drawn inward now, so it comes straight out of the leak budget.
       python tune_bald.py --c 6,9,12 --f 4,8,12
     with colour matched the ring should already be small, so take the smallest feather that
     looks clean -- every extra px is a px of core, which may require a wider --gen-dilate-size.
  2'. FLICKER: compare the per-frame membrane with the time-smoothed one, and the handover band.
       python tune_bald.py --c 20 --f 5 --color-temporal 0,2 --color-temporal-band 0,6,12
     read jitter against vace and watch the lines video's flicker panel inside cyan.
  3. BUDGET: reach must stay under --gen-dilate-size//2, or the ramp drags VACE's own seam in.
     If the combo does not fit, raise --gen-dilate-size and regenerate bald_raw.mp4; demo.py
     derives the minimum kernel when gen_dilate_size is None.
  4. FINALISE: set bald_video_core_grow_px / bald_video_feather_px in demo.py Config.
"""


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, epilog=_EPILOGUE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_root_args(p)
    p.add_argument("--clip", default=None, help="source clip mp4 (default: auto-detect)")
    p.add_argument("--bald-raw", default=None,
                   help="teacher video (default: <root>/bald/bald_raw.mp4)")
    p.add_argument("--masks", default=None, help="mask npz|mp4 (default: masks.npz else masks.mp4)")
    p.add_argument("--out", default=None, help="output dir (default: <root>/tune_bald)")
    p.add_argument(
        "--blend-dilate-size",
        dest="dilate",
        default="15",
        help="shared blend_dilate_size sweep (default 15, the locked base)",
    )
    p.add_argument("--c", dest="core", default="0",
                   help="core: bald_video_core_grow_px, comma list (default 0)")
    p.add_argument("--f", dest="feather", default="6",
                   help="feather: bald_video_feather_px, comma list (default 6)")
    p.add_argument("--color-match", choices=["none", "global", "lowfreq", "membrane"], default="membrane",
                   help="match the teacher to the GT before blending (default membrane); "
                        "compare against 'none' to see what the ring costs")
    p.add_argument("--color-sigma", type=float, default=None,
                   help="px; locality of the colour field (default: from head size)")
    p.add_argument("--color-temporal", default="2",
                   help="membrane time smoothing sigma in frames, comma list; 0 = per-frame fit "
                        "(what data/Build does today). Default 2")
    p.add_argument("--color-temporal-band", default="0",
                   help="px inward from the blend boundary over which the per-frame field hands "
                        "over to the time-smoothed one, comma list; 0 smooths the boundary too. "
                        "Default 0")
    p.add_argument("--gen-dilate-size", type=int, default=None,
                   help="kernel VACE was given (default: manifest, else 47)")
    p.add_argument("--mask-raw", action="store_true",
                   help="treat --masks as the tight silhouette already (no erosion)")
    p.add_argument("--frame", type=int, default=-1, help="frame for the still (default: most hair)")
    p.add_argument("--fps", type=float, default=24.0, help="preview fps (default 24)")
    p.add_argument("--no-video", action="store_true", help="write only the PNG stills")
    p.add_argument("--no-lines", action="store_true",
                   help="skip bald_<tag>_lines.mp4 (zoomed composite/teacher/flicker with the "
                        "VACE and blend boundary lines)")
    args = p.parse_args()

    root = resolve_root(args)
    manifest_gen, islands = _manifest_gen_dilate_size(root)
    gen_dilate_size = int(args.gen_dilate_size) if args.gen_dilate_size is not None else (manifest_gen or 47)
    clip = _find_clip(root, args.clip)
    bald_raw = Path(args.bald_raw) if args.bald_raw else root / "bald" / "bald_raw.mp4"
    if args.masks:
        masks_path = Path(args.masks)
    else:
        masks_path = root / "masks.npz" if (root / "masks.npz").exists() else root / "masks.mp4"
    out_dir = Path(args.out) if args.out else root / "tune_bald"
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("[load] clip     = %s", clip.name)
    logger.info("[load] teacher  = %s", bald_raw.name)
    logger.info("[load] masks    = %s", masks_path.name)
    gt = read_video_rgb(clip)
    teacher = read_video_rgb(bald_raw)
    t = min(gt.shape[0], teacher.shape[0])
    gt, teacher = gt[:t], teacher[:t]
    if gt.shape[1:3] != teacher.shape[1:3]:
        raise SystemExit(f"clip {gt.shape[1:3]} and teacher {teacher.shape[1:3]} differ in size")
    masks = load_masks(masks_path, t, gen_dilate_size, args.mask_raw)
    if masks.shape[1:3] != gt.shape[1:3]:
        raise SystemExit(f"mask {masks.shape[1:3]} and clip {gt.shape[1:3]} differ in size")
    # As stage_bald, composite included.
    if "gen_speck_frac" in islands:
        masks = drop_hair_specks(masks, islands["gen_speck_frac"])
    if "gen_fragment_min_contrast" in islands:
        masks = drop_faint_fragments(masks, gt, islands["gen_fragment_min_contrast"])

    fi = int(np.argmax(masks.reshape(t, -1).sum(1))) if args.frame < 0 else int(args.frame)
    # Exactly what stage_bald uploaded as mask_video_url, so the red line is VACE's real edge.
    if "gen_token_px" not in islands:
        gen_mask = dilate_mask_seq(masks, kernel_size=gen_dilate_size)
    else:
        gen_mask = gen_mask_seq(masks, gen_dilate_size, token_px=islands["gen_token_px"],
                                max_hole_frac=islands.get("gen_fill_hole_frac", 0.1))
        if "gen_island_min_frames" in islands:
            masks, gen_mask = settle_islands(masks, gen_mask, gt, token_px=islands["gen_token_px"],
                                             min_frames=int(islands["gen_island_min_frames"]))
    lines_box, lines_scale, lines_size = lines_layout(gen_mask)
    painted = gen_dilate_size // 2
    logger.info("[budget] --gen-dilate-size %d -> VACE repainted %dpx out and its own seam sits at that "
                "edge, so the composite must reach alpha 0 before %dpx.",
                gen_dilate_size, painted, painted)
    logger.info("[still] diagnosing frame %d (of %d)\n", fi, t)

    temporal = _temporal_combos(
        _floats(args.color_temporal) if args.color_match == "membrane" else [0.0],
        _floats(args.color_temporal_band),
    )
    combos = [
        (d, c, f, s, b)
        for d, c, f in itertools.product(_ints(args.dilate), _ints(args.core), _ints(args.feather))
        for s, b in temporal
    ]
    logger.info("[colour] match=%s sigma=%s\n", args.color_match, args.color_sigma or "auto")
    logger.info(
        "[columns]\n"
        "  solid   px past the raw silhouette where the composite is still PURE teacher\n"
        "  reach   px past the raw silhouette where alpha reaches 0 (must be <= %dpx budget)\n"
        "  leak%%   share of the hair the teacher removed that still shows as GT hair\n"
        "          (residual strands); drive it to ~0 by raising solid\n"
        "  ring    MEAN max_RGB |composite - GT| over the 0<alpha<1 band where there was no\n"
        "          hair, in 8-bit levels: the visible seam; colour match lowers it, feather\n"
        "          only spreads it\n"
        "  jitter  MEAN |L(t+1) - 2L(t) + L(t-1)| of the blurred luma over alpha > 0, in 8-bit\n"
        "          levels: brightness flicker of the composite where the teacher shows. Motion\n"
        "          leaves a floor, so compare rows, not absolute values\n"
        "  vace    the same number for bald_raw.mp4 over the same pixels; jitter well above it\n"
        "          is flicker the colour match adds\n"
        "  tag     d<dilate>_c<core>_f<feather>_t<temporal sigma>[_b<band>]; t0 = per-frame fit\n",
        painted,
    )
    logger.info("%-26s %7s %7s %7s %6s %7s %6s  %s",
                "combo", "solid", "reach", "leak%", "ring", "jitter", "vace", "outputs")
    rows = []
    vace_jitter = {}
    pad = letterbox_mask(gt)
    for dilate, core, feather, t_sigma, t_band in combos:
        alpha = edit_alpha(masks, dilate_size=dilate, core_grow_px=core, feather_px=feather)
        # Same hold-out paste_back_video applies internally, so leak/ring and the overlays
        # describe the composite that was actually written.
        alpha = np.where(pad, np.float32(0.0), alpha)
        comp = paste_back_video(
            gt, teacher, masks, dilate_size=dilate, core_grow_px=core, feather_px=feather,
            color_match=args.color_match, color_sigma=args.color_sigma,
            color_temporal_sigma=t_sigma, color_temporal_band_px=t_band,
        )
        reach_px = edit_alpha_reach(dilate, core, feather)
        solid_px = edit_alpha_solid(dilate, core, feather)
        gt_hair_leak_frac = hair_leak(gt, teacher, alpha, masks, painted)
        seam_ring_mean_abs = band_ring(gt, comp, alpha, masks)
        comp_jitter = lowfreq_jitter(comp, alpha)
        if (dilate, core, feather) not in vace_jitter:
            vace_jitter[(dilate, core, feather)] = lowfreq_jitter(teacher, alpha)
        tag = f"d{dilate}_c{core}_f{feather}_t{t_sigma:g}" + (f"_b{t_band:g}" if t_sigma > 0 else "")

        sheet = contact_sheet(gt[fi], teacher[fi], comp[fi], alpha[fi], masks[fi], gen_mask[fi])
        png = out_dir / f"bald_{tag}.png"
        cv2.imwrite(str(png), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        outs = png.name
        if not args.no_video:
            mp4 = out_dir / f"bald_{tag}.mp4"
            if write_video_rgb(comp, mp4, args.fps):
                outs += f" + {mp4.name}"
            if not args.no_lines:
                legend = [
                    (f"red: VACE mask edge {painted}px", _C_VACE),
                    (f"magenta: alpha 0, reach {reach_px}px", _C_REACH),
                    (f"cyan: alpha 1, solid {solid_px}px", _C_SOLID),
                    (f"flicker: white = {_FLICKER_FULL}+ levels more change than GT",
                     (200, 200, 200)),
                    ((f"membrane smoothed over {t_sigma:g} frames, band {t_band:g}px"
                      if t_sigma > 0 else f"colour match {args.color_match}, per frame"),
                     (200, 200, 200)),
                ]
                lines_mp4 = out_dir / f"bald_{tag}_lines.mp4"
                frames = lines_frames(gt, teacher, comp, alpha, gen_mask,
                                      lines_box, lines_scale, legend)
                if write_video_stream(frames, lines_mp4, args.fps, lines_size):
                    outs += f" + {lines_mp4.name}"

        flag = f"  (reach > {painted}px: drags VACE's seam in)" if reach_px > painted else ""
        logger.info("%-26s %6dp %6dp %6.1f%% %6.2f %7.3f %6.3f  %s%s",
                    tag, solid_px, reach_px, 100.0 * gt_hair_leak_frac, seam_ring_mean_abs,
                    comp_jitter, vace_jitter[(dilate, core, feather)], outs, flag)
        rows.append((tag, reach_px, gt_hair_leak_frac, seam_ring_mean_abs))

    # Rank what actually fits: the band has to end before VACE's own seam, then low leak, then a
    # quiet ring.
    ranked = sorted(rows, key=lambda r: (r[1] > painted, round(r[2], 3), round(r[3], 2)))
    best = ranked[0]
    logger.info("\n[done] %d combos -> %s", len(rows), out_dir)
    logger.info("[hint] best fit: %s (leak %.1f%%, ring %.2f, reach %d/%d)%s",
                best[0], 100.0 * best[2], best[3], best[1], painted,
                "" if best[1] <= painted else " -- NOTHING fits the budget; regenerate "
                "bald_raw.mp4 with a larger --gen-dilate-size")
    logger.info(
        "[hint] set blend_dilate_size / bald_video_core_grow_px / bald_video_feather_px / "
        "bald_video_color_temporal_sigma / bald_video_color_temporal_band_px in demo.py Config "
        "(or use the matching demo CLI flags)."
    )
    logger.info(
        "[hint] data/Build still runs the per-frame membrane (t0); demo.py uses t2 b0."
    ) # TODO FIXME


if __name__ == "__main__":
    main()
