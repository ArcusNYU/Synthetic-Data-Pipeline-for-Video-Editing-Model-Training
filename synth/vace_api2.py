"""WAN2.2-VACE-Fun-A14B inpainting over the fal.ai queue -- the transfer video (OOD step F).

Difference from vace_api.py:

    the control video    bald.mp4, not the source clip. The donor style has to be drawn onto a
                         bare head; feeding the original hair would leave whatever falls outside
                         the box still wearing it.
    mask semantics       a bounding box around where the new hair can land, minus the face. There
                         is no silhouette to trace -- the target style is not in the source -- so
                         the box is derived from the face, which both videos share.
    the first frame      editframe.png, held for a few frames that are then discarded;
                         see TransferMixin.generate.
    the last frame       NOTE: raising transfer_slots to "auto" would give a second edited
                         keyframe that could be sent as last_frame; worth an A/B if the style
                         drifts towards the end.

This is a MASK teacher, not an RGB one -- the output is re-parsed with Sapiens2 and only the
hair mask survives -- so colour and texture error here is absorbed downstream. Geometry is not:
the face must not move or deform, which is what the face hole in the mask is for.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent
for _p in (str(PROJECT_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.cv import largest_component, mask_bbox                       # noqa: E402
from vace_api import VaceApiInpainter, duration_frame_count             # noqa: E402

logger = logging.getLogger("ood.vace2")

TRANSFER_VIDEO_PROMPT = """
A photorealistic video of a person with a natural, realistic hairstyle
matching the hair length, colour and texture shown in the reference image.
The hair grows from a realistic hairline, frames the face and sits seamlessly
against the skin with soft, natural edges. The hairstyle moves naturally with
the head, keeping a stable, consistent silhouette across every frame and
viewing angle. Highlights, shadows and colour of the hair match the existing
scene lighting. Crisp, high-detail, temporally stable, seamless blend at the
hairline and temples.
"""

NEGATIVE_PROMPT = """
bald, shaved head, hat, cap, hood, headscarf, wig cap, floating hair,
detached hair, hair not attached to scalp, hairline seam, halo artifact,
blurry, flicker, ghosting, warping, morphing, temporal jitter, distorted face,
changed identity, second head, extra person, watermark, text, cartoon, cgi
"""


# ============================================================
#                     The anchor-box mask
# ============================================================
def _grow_to(lo: int, hi: int, minimum: int) -> Tuple[int, int]:
    """Widen a span about its centre until it spans at least `minimum`."""
    short = int(minimum) - (hi - lo)
    if short <= 0:
        return lo, hi
    return lo - short // 2, hi + (short - short // 2)


def _median_smooth(boxes: np.ndarray, k: int) -> np.ndarray:
    """Temporal median of each box edge over a window of k -> [T,4] int32.

    A bbox is decided by the four EXTREME pixels of a mask, so it is far twitchier than the mask
    itself: one pixel the parser flickers on moves a whole edge. Majority-voting the mask
    upstream removes isolated pixels, but a few survive as a frame or two of jitter, and VACE
    turns a jittering mask edge into a flickering output.

    A median rather than a mean: it drops a one-frame spike outright instead of spreading a
    third of it onto each neighbour, and it does not lag behind a head that is genuinely moving.
    """
    b = np.asarray(boxes, dtype=np.int32)
    if int(k) <= 1 or b.shape[0] < 3:
        return b
    r = max(1, int(k) // 2)
    idx = np.clip(np.arange(b.shape[0])[:, None] + np.arange(-r, r + 1)[None, :], 0, b.shape[0] - 1)
    return np.median(b[idx], axis=1).astype(np.int32)


def anchor_boxes(
    face: np.ndarray,          # [T,H,W] {0,1}, Sapiens2 face on the clip
    edited_hair: np.ndarray,   # [H,W]   {0,1}, Sapiens2 hair on the edited keyframe
    anchor_idx: int = 0,       # which clip frame the offset is read against
    safety_px: int = 8,        # flat margin on every side, on top of grow_frac
    grow_frac: float = 0.20,   # extra margin as a share of the box's own size
    box_smooth_k: int = 5,     # temporal median window on the box edges; 1 disables
    content_top: int = 0,      # first picture row, i.e. the height of the top letterbox bar
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Track a hairstyle-sized VACE box from the source face sequence.

    The anchor frame supplies offsets between source face and edited hair; those fixed offsets
    follow the smoothed face box through the clip. `grow_frac` adds scale-relative slack and
    `safety_px` adds fixed per-side slack. Both push VACE's OUTER mask seam away from the expected
    hairstyle so the final hair-mask blend can overwrite it with bald-video pixels.

    The box never shrinks below the anchor hair size, because profile face boxes narrow more
    sharply than the hairstyle. If the anchor frame's box reaches the top of the picture, every
    frame's box is held there: a head that bows drags its face box down, the offset from the face
    then stops short of the crown, and the hair left above the box would never be redrawn.

    Each face box comes from the largest face island only. Sapiens2 also labels bare skin
    elsewhere -- a gesturing hand, a forearm -- as Face_Neck, and those islands come and go,
    dragging every edge of the box with them (and, on the anchor frame, the offsets too).
    """
    m = (np.asarray(face) > 0)
    T, H, W = m.shape

    # safe padding:
    # Hold the previous box through frames the parser drops, so one bad frame cannot collapse
    # the mask to nothing and hand VACE a frame it must leave alone.
    boxes: list = []
    last = None
    for t in range(T):
        bb = mask_bbox(largest_component(m[t]))
        if bb is None:
            bb = last
        else:
            last = bb
        boxes.append(bb)

    seed = next((b for b in boxes if b is not None), None)
    if seed is None:
        raise ValueError("Sapiens2 found no face anywhere in the clip")
    dropped = sum(b is None for b in boxes)
    if dropped:
        logger.warning("[vace2] Sapiens2 found no face on %d frame(s); held the nearest box", dropped)
    # Smoothed here, on the FACE box, rather than on the finished one: this is where the jitter
    # comes from, and every step after it is monotone per side, so a steady input stays steady.
    boxes = _median_smooth(np.asarray([b if b is not None else seed for b in boxes]), box_smooth_k)

    hair = mask_bbox(np.asarray(edited_hair) > 0)
    if hair is None:
        raise ValueError("Sapiens2 found no hair in the edited keyframe")
    # Read against the CLIP's face box, not the edited keyframe's own. The offsets are applied
    # to clip face boxes, so they have to be measured against one -- and a fringe over the
    # forehead shrinks the edited keyframe's face box, which would inflate the offset.
    ref = boxes[anchor_idx]
    offset = (ref[0] - hair[0], hair[1] - ref[1], ref[2] - hair[2], hair[3] - ref[3])
    min_h, min_w = hair[1] - hair[0], hair[3] - hair[2]
    logger.info(
        "[vace2] frame %d: face box %s, edited hair box %s -> offsets t%d b%d l%d r%d, "
        "floor %dx%d, +%.0f%% +%dpx", anchor_idx, ref, hair, *offset, min_w, min_h,
        100 * grow_frac, safety_px,
    )

    out = np.empty((T, 4), dtype=np.int32)
    for t, (y0, y1, x0, x1) in enumerate(boxes):
        y0, y1 = y0 - offset[0], y1 + offset[1]
        x0, x1 = x0 - offset[2], x1 + offset[3]
        # max(0, ...): a style shorter than the face gives a negative offset on that side, and a
        # box that has closed past itself would otherwise get a negative margin. The floor below
        # reopens it either way.
        gy = int(round(grow_frac * max(0, y1 - y0))) + safety_px
        gx = int(round(grow_frac * max(0, x1 - x0))) + safety_px
        y0, y1 = _grow_to(y0 - gy, y1 + gy, min_h)
        x0, x1 = _grow_to(x0 - gx, x1 + gx, min_w)
        out[t] = (max(0, y0), min(H, y1), max(0, x0), min(W, x1))

    top_pinned = bool(out[anchor_idx, 0] <= content_top)
    if top_pinned:
        lowest = int(out[:, 0].max())
        out[:, 0] = content_top
        logger.info(
            "[vace2] frame %d's box reaches the top of the picture (row %d); every frame's box "
            "now starts there (the lowest had started at row %d)", anchor_idx, content_top, lowest,
        )
    return out, {
        # tblr = top, bottom, left, right -- the order every per-side quantity in this module
        # uses, matching the (y0, y1, x0, x1) that mask_bbox returns.
        "offset_tblr": np.asarray(offset, dtype=np.int32),
        "floor_hw": np.asarray((min_h, min_w), dtype=np.int32),
        "top_pinned": top_pinned,
    }


# following steps of "anchor_boxes" function.
def build_anchor_masks(
    face: np.ndarray,          # [T,H,W] {0,1}, Sapiens2 face on the clip
    edited_hair: np.ndarray,   # [H,W]   {0,1}, Sapiens2 hair on the edited keyframe
    anchor_idx: int = 0,
    safety_px: int = 8,
    grow_frac: float = 0.20,
    box_smooth_k: int = 5,
    face_shrink_px: int = 15,
    content_top: int = 0,
) -> Dict[str, np.ndarray]:
    """Build white=regenerate masks as `anchor box - protected face hole`.

    The face is eroded before subtraction. This leaves an editable ring for bangs and moves the
    INNER VACE seam farther onto the face, where the final hair-mask blend should restore the bald video. 
    Potential: Larger `face_shrink_px` therefore buys seam/fringe room but increases the face area VACE may redraw.

    Returns masks, boxes, and the anchor geometry recorded in the manifest.
    """
    # NOTE: 关于NOTE提到的冲撞问题 其实很好解决 face的优先级低于edited hair的优先级
    # 所以这个mask实际上是一个 anchorbbox(全白-表明生成) - shrink face paste back(全黑) + (face与edited hair的交集 - 解决例如刘海的生成问题)
    # 但是由于目前无法得到整个视频的交集区域 所以暂时无法实现
    keep = (np.asarray(face) > 0).astype(np.uint8)
    T, H, W = keep.shape
    boxes, params = anchor_boxes(
        keep, edited_hair, anchor_idx, safety_px, grow_frac, box_smooth_k, content_top,
    )

    masks = np.zeros((T, H, W), dtype=np.uint8)
    for t in range(T):
        y0, y1, x0, x1 = boxes[t]
        masks[t, y0:y1, x0:x1] = 1

    if int(face_shrink_px) > 0:
        k = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * int(face_shrink_px) + 1,) * 2,
        )
        keep = np.stack([cv2.erode(f, k) for f in keep])
    masks[keep > 0] = 0

    logger.info(
        "[vace2] anchor mask covers %.2f%% of the frame, face hole %.2f%% (shrunk %dpx)",
        100 * masks.mean(), 100 * keep.mean(), face_shrink_px,
    )
    return {"masks": masks, "boxes": boxes, **params}


# ============================================================
#                          The client
# ============================================================
def lead_in_frames(num_frames: int, target: int, fps: float = 24) -> int:
    """How many copies of frame 0 to prepend -> >= `target`, keeping the total at 4n+1.

    The latent temporal stride is 4, so the endpoint expects 4n+1 frames and conforms anything else.
    Totals it would miscount are skipped as well (vace_api.duration_frame_count). This is why the
    default is 8: at 24fps, 145 + 4 = 149 frames come back as 148, while 145 + 8 = 153 are exact.
    """
    def check_duration(total: int) -> bool:
        return (total - 1) % 4 == 0 and duration_frame_count(total, fps) == total

    lead = max(0, int(target))
    while lead and not check_duration(int(num_frames) + lead):
        lead += 1
    return lead


class TransferMixin:
    """What turns a bald-video inpainter into the transfer one, for VaceApiTransfer below and for
    vace.VaceLocalTransfer, so the two backends cannot drift apart.

    Only the parts that differ are overridden.
    """

    CTRL_NAME = "ctrl_transfer.mp4"
    MASK_NAME = "masks_transfer.mp4"

    def generate(self, frames, masks, work_dir, fps: int = 24, *args, lead_in: int = 8, **kwargs):
        """As VaceApiInpainter.generate, with the transfer prompt and no tail frame.

        `masks` here is the anchor-box sequence from build_anchor_masks, not a hair silhouette.

        The endpoint overwrites output frame 0 with `first_frame`. That keyframe is already
        composited over bald frame 0, but a pinned still can still differ from VACE's temporal
        continuation. Lead-in copies move this service-side discontinuity onto frames discarded
        from the returned clip.
        """
        kwargs.setdefault("prompt", TRANSFER_VIDEO_PROMPT)
        kwargs.setdefault("negative_prompt", NEGATIVE_PROMPT)
        if kwargs.get("last_frame") is not None:
            raise ValueError(
                "the transfer video is pinned at the head only; there is no edited tail "
                "keyframe unless transfer_slots is raised past 'anchor'"
            )
        frames, masks = np.asarray(frames), np.asarray(masks)
        lead = lead_in_frames(len(frames), lead_in, fps)
        if lead:
            logger.info(
                "[vace2] holding frame 0 for %d extra frame(s) (%d -> %d) so the pinned "
                "keyframe's discontinuity lands outside the clip",
                lead, len(frames), len(frames) + lead,
            )
            frames = np.concatenate([np.repeat(frames[:1], lead, axis=0), frames])
            masks = np.concatenate([np.repeat(masks[:1], lead, axis=0), masks])

        result = super().generate(frames, masks, work_dir, fps, *args, **kwargs)
        if result is None or not lead:
            return result
        return replace(result, frames=result.frames[lead:])


class VaceApiTransfer(TransferMixin, VaceApiInpainter):
    """The step-F twin of VaceApiInpainter: same endpoint, transfer defaults (TransferMixin)."""
