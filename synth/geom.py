"""Geometry and compositing primitives for the OOD pipeline.

Composite flow:

    source + generated + binary hair mask
        -> edit_alpha(mask)                     spatial routing for generating alpha map
        -> match_color(source, generated)       low-frequency seam correction
        -> alpha * generated + (1-alpha)*source

**Mask geometry:**

    kernel_size = dilate_size + 2*core_grow_px
    boundary   ~= dilate_size//2 + core_grow_px

`dilate_size` and `core_grow_px` therefore grow one ellipse; they are not two dilation passes.
`feather_px` is separate: it controls a smoothstep ramp over an L2 distance field.

**Inward / Outward feather:**
Inward feather is the production DEFAULT. Its ramp is inside `boundary`, and alpha is clipped
to zero outside the mask boundary, preserving source pixels exactly.
Outward feather puts the ramp outside the mask boundary, expands the edited support,
and can mix upstream re-encoding drift into clean pixels.

**Membrane algorithm:**
The membrane is a colour-correction field. It measures same-coordinate source/generated
log-colour differences where alpha==0 and harmonically extends that field into alpha>0.
The final alpha blend alone decides which image contributes pixels.

Membrane algorithm logical chain:
measure the difference at alpha==0 -> calculate log-domain (color gain values) ->
obtain low-frequency color correction field by solving membrane laplacian equation ->
-> extend to alpha>0 -> final alpha blend decides which image contributes pixels.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ============================================================
# 1. Rotation algebra
# ============================================================
def rotmat_to_quat(rot: np.ndarray) -> np.ndarray:
    """[T,3,3] rotation matrices -> [T,4] unit quaternions ordered (w, x, y, z).

    Shepperd's method: the component with the largest magnitude is solved first so the
    square root never divides by ~0 (naive trace-only formulas blow up near 180 deg).

    The sign is normalized to w >= 0. That does NOT remove the double cover (q and -q are
    the same rotation, and w=0 rotations stay ambiguous), it only makes the stored track
    visually continuous; every consumer must still compare quaternions through |q_i . q_j|
    -- see quat_geodesic_matrix.
    """
    R = np.asarray(rot, dtype=np.float64)
    if R.ndim == 2:
        R = R[None]
    if R.ndim != 3 or R.shape[-2:] != (3, 3):
        raise ValueError(f"rotmat_to_quat expects [T,3,3], got {R.shape}")

    T = R.shape[0]
    q = np.zeros((T, 4), dtype=np.float64)
    m00, m01, m02 = R[:, 0, 0], R[:, 0, 1], R[:, 0, 2]
    m10, m11, m12 = R[:, 1, 0], R[:, 1, 1], R[:, 1, 2]
    m20, m21, m22 = R[:, 2, 0], R[:, 2, 1], R[:, 2, 2]
    trace = m00 + m11 + m22

    b0 = trace > 0.0                                    # w is the largest component
    b1 = (~b0) & (m00 >= m11) & (m00 >= m22)            # x is the largest
    b2 = (~b0) & (~b1) & (m11 >= m22)                   # y is the largest
    b3 = ~(b0 | b1 | b2)                                # z is the largest

    if b0.any():
        s = np.sqrt(trace[b0] + 1.0) * 2.0
        q[b0, 0] = 0.25 * s
        q[b0, 1] = (m21[b0] - m12[b0]) / s
        q[b0, 2] = (m02[b0] - m20[b0]) / s
        q[b0, 3] = (m10[b0] - m01[b0]) / s
    if b1.any():
        s = np.sqrt(1.0 + m00[b1] - m11[b1] - m22[b1]) * 2.0
        q[b1, 0] = (m21[b1] - m12[b1]) / s
        q[b1, 1] = 0.25 * s
        q[b1, 2] = (m01[b1] + m10[b1]) / s
        q[b1, 3] = (m02[b1] + m20[b1]) / s
    if b2.any():
        s = np.sqrt(1.0 + m11[b2] - m00[b2] - m22[b2]) * 2.0
        q[b2, 0] = (m02[b2] - m20[b2]) / s
        q[b2, 1] = (m01[b2] + m10[b2]) / s
        q[b2, 2] = 0.25 * s
        q[b2, 3] = (m12[b2] + m21[b2]) / s
    if b3.any():
        s = np.sqrt(1.0 + m22[b3] - m00[b3] - m11[b3]) * 2.0
        q[b3, 0] = (m10[b3] - m01[b3]) / s
        q[b3, 1] = (m02[b3] + m20[b3]) / s
        q[b3, 2] = (m12[b3] + m21[b3]) / s
        q[b3, 3] = 0.25 * s

    norm = np.linalg.norm(q, axis=1, keepdims=True)
    q = q / np.maximum(norm, 1e-12)
    q[q[:, 0] < 0.0] *= -1.0
    return q.astype(np.float32)


def quat_geodesic_matrix(quat: np.ndarray) -> np.ndarray:
    """[T,4] unit quaternions -> [T,T] pairwise geodesic angle in radians, range [0, pi].

        theta_ij = 2 * arccos( clip( |<q_i, q_j>|, 0, 1 ) )

    The absolute value is mandatory: SO(3) is double-covered by the unit quaternions, so
    q and -q denote the same head pose and the raw dot product would report a spurious
    180 deg difference between two identical poses.
    """
    q = np.asarray(quat, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    # np.linalg.norm(): calculate the norm of the matrix q
    cos = np.abs(q @ q.T)
    return 2.0 * np.arccos(np.clip(cos, 0.0, 1.0))


# ============================================================
# 2. Keyframe search
# ============================================================
def pose_distance_matrix(
    quat: np.ndarray,                   # [T,4] head-pose quaternions (geometry.npz)
    center_norm: np.ndarray,            # [T,2] face bbox center, normalized by (W, H)
    scale_norm: np.ndarray,             # [T]   sqrt(face bbox area / frame area)
    w_rot: float = 0.70,
    w_center: float = 0.15,
    w_scale: float = 0.15,
    eps: float = 1e-6,
) -> np.ndarray:
    """Pairwise appearance distance between the frames of one clip -> [T,T] float32.

        D(i,j) = w_rot    * theta_ij / pi
               + w_center * ||c_i - c_j||_2 / sqrt(2)
               + w_scale  * clip(|log s_i - log s_j|, 0, 1)

    Each term is normalized to [0,1] before weighting.
    """
    q = np.asarray(quat, dtype=np.float64)
    c = np.asarray(center_norm, dtype=np.float64)
    s = np.asarray(scale_norm, dtype=np.float64)
    T = q.shape[0]
    if c.shape != (T, 2) or s.shape != (T,):
        raise ValueError(
            f"shape mismatch: quat {q.shape}, center_norm {c.shape}, scale_norm {s.shape}"
        )

    d_rot = quat_geodesic_matrix(q) / np.pi

    diff = c[:, None, :] - c[None, :, :]
    d_center = np.linalg.norm(diff, axis=-1) / np.sqrt(2.0)

    log_s = np.log(np.maximum(s, eps))
    d_scale = np.clip(np.abs(log_s[:, None] - log_s[None, :]), 0.0, 1.0)

    dist = w_rot * d_rot + w_center * d_center + w_scale * d_scale
    np.fill_diagonal(dist, 0.0)
    return dist.astype(np.float32)


def select_keyframes(
    dist: np.ndarray,                   # [T,T] from pose_distance_matrix
    anchor: int,                        # keyframe0 (best_first_frame), always kept
    n_keyframes: int = 9,
    valid: Optional[np.ndarray] = None, # [T] bool/uint8; frames without a pose detection
    min_gap: int = 5,
) -> List[int]:
    """Approximate k-center (farthest-point) sampling seeded by `anchor`.

    Greedy loop: repeatedly take the frame whose MINIMUM distance to the already-selected
    set is maximal (argmax of min-distance) -- the classic 2-approximation of k-center,
    -> "spread the keyframes as far apart as possible in pose space".

    Constraints per pick:
        * `valid[i]` must be true;
        * |i - j| >= min_gap for every already-selected j.

    Dynamic fallback: when the gap constraint leaves no candidate at all (short clip, few
    valid frames), min_gap is relaxed by 1 and the search continues instead of aborting.
    If even min_gap == 1 is exhausted the function returns FEWER than n_keyframes -- the
    caller decides whether that clip is still usable.

    Returns the picked indices in SELECTION order (most distinctive first), `anchor`
    excluded -- caller writes them out as keyframe1..keyframeN.
    """
    dist = np.asarray(dist, dtype=np.float64)
    T = int(dist.shape[0])
    anchor = int(anchor)
    if not (0 <= anchor < T):
        raise ValueError(f"anchor {anchor} out of range for T={T}")

    available = (
        np.ones(T, dtype=bool) if valid is None else (np.asarray(valid).reshape(-1) > 0)
    ).copy()
    available[anchor] = False

    selected: List[int] = [anchor] # selected set for computing min-distance
    picked: List[int] = []         # for final output
    gap = max(1, int(min_gap))

    while len(picked) < int(n_keyframes):
        cand = available.copy()
        for j in selected:
            cand[max(0, j - gap + 1): min(T, j + gap)] = False # excluding(masking) the neighboring frames
        if not cand.any():
            if gap <= 1:
                break                            # pool exhausted -> return short
            gap -= 1  # NOTE: fallback to relax the gap constraint
            logger.warning(
                "[keyframe] no candidate left at min_gap=%d; relaxing to %d (%d/%d picked)",
                gap + 1, gap, len(picked), n_keyframes,
            )
            continue
        cover = dist[:, selected].min(axis=1)    # distance to the selected set
        cover = np.where(cand, cover, -np.inf)   # mask the already selected frames
        nxt = int(np.argmax(cover))
        picked.append(nxt)
        selected.append(nxt)
        available[nxt] = False

    if len(picked) < int(n_keyframes):
        n_valid = T if valid is None else int((np.asarray(valid) > 0).sum())
        logger.warning(
            "[keyframe] only %d/%d keyframes found (T=%d, valid=%d)",
            len(picked), n_keyframes, T, n_valid,
        )
    return picked


def landmark_face_track(
    bbox_xyxy: np.ndarray,              # [T,4] face bbox in pixels (x0, y0, x1, y1)
    valid: np.ndarray,                  # [T] bool/uint8
    height: int,
    width: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Face bbox track generated from MediaPipe -> (center_norm [T,2] float32, scale_norm [T] float32).

    NOTE: MediaPipe also provides the face landmark track (bbox_xyxy).
    center_norm = tight-box center (cx / W, cy / H), scale_norm = sqrt(box_w * box_h / (W * H)),
    the feature space pose_distance_matrix expects. Invalid frames get (0,0) / 0.
    """
    bb = np.asarray(bbox_xyxy, dtype=np.float64).reshape(-1, 4)
    valid_frames = np.asarray(valid).reshape(-1) > 0
    T = bb.shape[0]
    center = np.zeros((T, 2), dtype=np.float32)
    scale = np.zeros(T, dtype=np.float32)
    area = float(height * width)
    for t in range(T):
        if not valid_frames[t]:
            continue
        x0, y0, x1, y1 = bb[t]
        bw, bh = max(x1 - x0, 0.0), max(y1 - y0, 0.0)
        center[t, 0] = ((x0 + x1) * 0.5) / float(width)
        center[t, 1] = ((y0 + y1) * 0.5) / float(height)
        scale[t] = float(np.sqrt((bw * bh) / area)) if area > 0 else 0.0
    return center, scale


def pick_frontal_index(
    euler_deg: np.ndarray,              # [T,3] (pitch, yaw, roll) degrees
    valid: Optional[np.ndarray] = None, # [T] bool/uint8
    candidates: Optional[Sequence[int]] = None,
) -> int:
    """Index of the most front-facing frame, i.e. argmin hypot(yaw, pitch).

    Wan-Animate builds the replacement identity from a single reference image, and a
    profile reference makes it hallucinate the occluded half of the head. So the edited
    keyframe handed to it must be the most frontal one of the selected set -- `candidates`
    restricts the search to those keyframe indices. Roll is ignored: an in-plane tilt does
    not hide any part of the face.
    """
    e = np.asarray(euler_deg, dtype=np.float64).reshape(-1, 3)
    pool = list(range(e.shape[0])) if candidates is None else [int(i) for i in candidates]
    if valid is not None:
        ok = np.asarray(valid).reshape(-1) > 0
        pool = [i for i in pool if ok[i]] or pool     # "or pool" = fallback: keep the pool non-empty
    if not pool:
        raise ValueError("pick_frontal_index: empty candidate pool")
    frontality = [float(np.hypot(e[i, 1], e[i, 0])) for i in pool]
    # np.hypot(): calculate the hypotenuse of the euler angle -> frontality score
    return int(pool[int(np.argmin(frontality))])


# ============================================================
# 3. Mask ops
# ============================================================
# ------ 3.1 Mask Dilation -----
def dilate_mask_seq(masks: np.ndarray, kernel_size: int, iterations: int = 1) -> np.ndarray:
    """Per-frame dilation of a [T,H,W] binary mask with an ELLIPSE kernel -> uint8 {0,1}.

    The stored hair mask is a tight parser silhouette. Video inpainters need slack: without
    it the model has no room to reconstruct the scalp/background right at the hair
    boundary and leaves a halo of leftover strands. kernel_size <= 1 is a no-op.
    """
    if kernel_size is None or int(kernel_size) <= 1:
        return (np.asarray(masks) > 0).astype(np.uint8)
    k = int(kernel_size)
    if k % 2 == 0:
        k += 1    # cv2 structuring elements are centered
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = (np.asarray(masks) > 0).astype(np.uint8)
    if m.ndim == 2:
        return cv2.dilate(m, kernel, iterations=max(1, int(iterations)))
    out = np.empty_like(m)
    for t in range(m.shape[0]):
        out[t] = cv2.dilate(m[t], kernel, iterations=max(1, int(iterations)))
    return out


def _fill_holes(mask: np.ndarray, max_area: float) -> Tuple[np.ndarray, int, int]:
    """[H,W] {0,1} mask with enclosed background up to `max_area` px filled.

    A hole is background the frame border cannot reach, 4-connected (the dual of 8-connected
    islands). Returns (filled mask, pixels filled, holes left open for being too large).
    """
    n, lab, stats, _ = cv2.connectedComponentsWithStats((mask == 0).astype(np.uint8), connectivity=4)
    if n <= 2:
        return mask, 0, 0
    hole = np.ones(n, dtype=bool)
    hole[0] = False     # label 0 is the mask itself
    hole[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = False
    fill = hole & (stats[:, cv2.CC_STAT_AREA] <= max_area)
    if not fill.any():
        return mask, 0, int(hole.sum())
    return mask | fill[lab].astype(np.uint8), int(stats[fill, cv2.CC_STAT_AREA].sum()), int((hole & ~fill).sum())


def drop_hair_specks(masks: np.ndarray, frac: float = 1e-3) -> np.ndarray:
    """Per frame, clear the 8-connected hair islands smaller than `frac` of that frame's largest.

    Next to a large head such a speck is a parser false positive (an eyelash, an eye corner) or a
    stray strand; handed to VACE it becomes a grey patch on the face that comes back as a white
    blob. Only the size relative to the head tells it from the strands behind a small head's ear,
    which are no larger in pixels (instance40's eye specks are 0.02% of its hair, instance43's
    strands 0.3-2%).
    """
    m = (np.asarray(masks) > 0).astype(np.uint8)
    single = m.ndim == 2
    if single:
        m = m[None]
    dropped = frames = 0
    for t in range(m.shape[0]):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m[t], connectivity=8)
        if n <= 2:
            continue
        area = stats[:, cv2.CC_STAT_AREA]
        speck = area < float(frac) * area[1:].max()
        speck[0] = False
        if speck.any():
            m[t][speck[lab]] = 0
            dropped += int(speck.sum())
            frames += 1
    logger.info("[gen mask] dropped %d hair specks under %.2f%% of the largest island in %d frames",
                dropped, 100 * float(frac), frames)
    return m[0] if single else m


def gen_mask_seq(
    masks: np.ndarray, kernel_size: int, token_px: float = 16.0, max_hole_frac: float = 0.1,
) -> np.ndarray:
    """VACE's generation mask from a [T,H,W] hair mask -> uint8 {0,1}.

    Per frame: the whole mask is dilated by `kernel_size`; any island of the result but the
    largest that still covers less than one token (`token_px`^2, a 16px DiT token in clip pixels)
    is grown until it does; then the holes it encloses are filled. VACE was trained on contiguous
    masks: grey narrower than a token -- an island, or a strip a fragment adds to the main region --
    reads as picture to keep and comes back as a grey-lifted blob or streak that blinks with it,
    and holes that small fail the same way. A hole stays open when it exceeds `max_hole_frac` of its
    frame's mask: a face ringed by hair and beard is a hole too. `token_px=0` grows nothing.
    """
    m = (np.asarray(masks) > 0).astype(np.uint8)
    single = m.ndim == 2
    if single:
        m = m[None]
    H, W = m.shape[1:3]
    token_area = float(token_px) ** 2
    max_kernel = 2 * int(math.ceil(float(token_px))) + 1
    out = np.empty_like(m)
    grown = grown_kernel = hole_frames = hole_px = open_holes = 0
    for t in range(m.shape[0]):
        g = dilate_mask_seq(m[t], kernel_size)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(g, connectivity=8)
        if n > 2:
            main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            for i in range(1, n):
                x, y, w, h, area = (int(v) for v in stats[i])
                if i == main or area >= token_area:
                    continue
                pad = max_kernel // 2 + 1
                y0, y1, x0, x1 = max(0, y - pad), min(H, y + h + pad), max(0, x - pad), min(W, x + w + pad)
                piece = (lab[y0:y1, x0:x1] == i).astype(np.uint8)
                k, spread = 1, piece
                while spread.sum() < token_area and k < max_kernel:
                    k += 2
                    spread = dilate_mask_seq(piece, k)
                g[y0:y1, x0:x1] |= spread
                grown += 1
                grown_kernel = max(grown_kernel, k)
        out[t], filled, kept = _fill_holes(g, max_hole_frac * int(g.sum()))
        hole_frames += filled > 0
        hole_px += filled
        open_holes += kept
    logger.info(
        "[gen mask] kernel %d; %d islands under one token (%.1fpx square) grown to one (further kernel "
        "up to %d); filled %dpx of holes in %d frames; %d holes over %.0f%% of the mask left open",
        int(kernel_size), grown, float(token_px), grown_kernel, hole_px, hole_frames, open_holes,
        100 * max_hole_frac,
    )
    return out[0] if single else out


def _track_islands(
    comps: np.ndarray, hair: np.ndarray, video: np.ndarray, link_px: int = 4, link_gap: int = 4,
) -> Tuple[List[Dict], List[List[int]], List[Optional[np.ndarray]]]:
    """Every 8-connected component of `comps` but each frame's largest, linked across frames when
    within `link_px` px of one another and absent for at most `link_gap` frames.

    -> (islands, tracks, mains). An island is a dict: t, box (its crop), region (in the crop),
    hair (`hair` pixels in the region), area (of hair), rel (area over the hair of the frame's
    largest component), contrast (RGB distance between the mean of its hair and of the non-hair,
    non-letterbox pixels within 7px of it; inf without enough of either). A track is a list of
    island indices; mains[t] is frame t's largest component, None if the frame is empty.
    """
    T, H, W = comps.shape
    bars = letterbox_mask(video)
    ring_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    link_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * link_px + 1, 2 * link_px + 1))
    margin = max(link_px, 8)
    islands: List[Dict] = []
    parent: List[int] = []

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    recent: List[Tuple[int, np.ndarray, Dict[int, int]]] = []
    mains: List[Optional[np.ndarray]] = []
    for t in range(T):
        n, lab, st, _ = cv2.connectedComponentsWithStats(comps[t], connectivity=8)
        ids: Dict[int, int] = {}
        main = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else 0
        mains.append(lab == main if main else None)
        if n > 2:
            main_hair = max(1, int(((lab == main) & (hair[t] > 0)).sum()))
            for i in range(1, n):
                if i == main:
                    continue
                x, y, w, h, _ = (int(s) for s in st[i])
                box = (max(0, x - margin), max(0, y - margin), min(W, x + w + margin), min(H, y + h + margin))
                x0, y0, x1, y1 = box
                region = lab[y0:y1, x0:x1] == i
                pix = region & (hair[t, y0:y1, x0:x1] > 0)
                ring = (cv2.dilate(pix.astype(np.uint8), ring_k) > 0) & (hair[t, y0:y1, x0:x1] == 0) & ~bars[y0:y1, x0:x1]
                crop = video[t, y0:y1, x0:x1].astype(np.float32)
                contrast = (float(np.linalg.norm(crop[pix].mean(0) - crop[ring].mean(0)))
                            if pix.any() and ring.sum() >= 5 else float("inf"))
                k = len(islands)
                islands.append(dict(t=t, box=box, region=region, hair=pix, area=int(pix.sum()),
                                    rel=float(pix.sum()) / main_hair, contrast=contrast))
                parent.append(k)
                ids[i] = k
                near = cv2.dilate(region.astype(np.uint8), link_k) > 0
                for _, lab_p, ids_p in recent:
                    for lp in np.unique(lab_p[y0:y1, x0:x1][near]):
                        if int(lp) in ids_p:
                            a, b = find(k), find(ids_p[int(lp)])
                            parent[max(a, b)] = min(a, b)
        recent = [r for r in recent if r[0] >= t - link_gap] + [(t, lab, ids)]
    tracks: Dict[int, List[int]] = {}
    for k in range(len(islands)):
        tracks.setdefault(find(k), []).append(k)
    return islands, list(tracks.values()), mains


def drop_faint_fragments(masks: np.ndarray, video: np.ndarray, min_contrast: float = 15.0) -> np.ndarray:
    """Clear the hair fragments -- every 8-connected island but each frame's largest -- whose hair
    is within `min_contrast` (RGB distance of the means) of the pixels around it, judged per track
    over time and whatever their size.

    Runs before dilating. Such a leak is one nobody sees (dark hair on a black stage), and that is
    where the parser is unsure: its fragments come and go, and dilated into the main region each
    adds a bulge that flickers in VACE's input -- the streaks and white blobs of instance34. Size
    does not protect a faint fragment: a lock that splits off for some frames shows no more than it
    contrasts.
    """
    m = (np.asarray(masks) > 0).astype(np.uint8)
    islands, tracks, _ = _track_islands(m, m, np.asarray(video))
    dropped = px = 0
    for members in tracks:
        if float(np.median([islands[k]["contrast"] for k in members])) >= min_contrast:
            continue
        dropped += 1
        for k in members:
            x0, y0, x1, y1 = islands[k]["box"]
            m[islands[k]["t"], y0:y1, x0:x1][islands[k]["hair"]] = 0
            px += islands[k]["area"]
    logger.info("[gen mask] dropped %d of %d fragment tracks within contrast %.0f of their surroundings (%d hair px-frames)",
                dropped, len(tracks), float(min_contrast), px)
    return m


def settle_islands(
    masks: np.ndarray, gen: np.ndarray, video: np.ndarray, token_px: float = 16.0,
    min_frames: int = 8, keep_tokens: float = 4.0, keep_frac: float = 0.05,
    link_px: int = 4, link_gap: int = 4, pad: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Decide, per track over time, the islands of `gen` that VACE would fill apart from the main one.

    `gen` is `gen_mask_seq(masks, ...)`; an island is any 8-connected component of it but the
    largest, so fragments the dilation merged into the main region are not islands. Islands are
    linked across frames (within `link_px` px, absent for at most `link_gap` frames). A track whose
    hair stays under `keep_tokens` tokens and under `keep_frac` of the main region's hair is dropped
    -- from `gen` and from `masks`, so the hair stays -- when its spot is masked for under
    `min_frames` frames, counting the frames next to the track in which the main region covers it
    (the parser is unsure, and VACE reads the mask once per 4 frames, so a short-lived island is
    grey picture to keep: white blobs). A strand that splits off the main region for a few frames
    thus stays, since dropping it would show that hair in those frames only; so do islands with
    more hair (a lock behind a hand). Kept tracks are held through the frames they miss and `pad`
    frames past either end, in both masks, so neither VACE's island nor the composited hair blinks.
    -> (hair mask for the composite, generation mask)
    """
    m = (np.asarray(masks) > 0).astype(np.uint8)
    g = (np.asarray(gen) > 0).astype(np.uint8)
    T = g.shape[0]
    keep_area = float(keep_tokens) * float(token_px) ** 2
    link_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * link_px + 1, 2 * link_px + 1))
    islands, tracks, mains = _track_islands(g, m, np.asarray(video), link_px, link_gap)

    def covered(k: int, step: int) -> int:
        """Frames past island k, going `step`, in which the main region covers its spot."""
        x0, y0, x1, y1 = islands[k]["box"]
        near = cv2.dilate(islands[k]["region"].astype(np.uint8), link_k) > 0
        count, t = 0, islands[k]["t"] + step
        while 0 <= t < T and count < min_frames and mains[t] is not None and mains[t][y0:y1, x0:x1][near].any():
            count += 1
            t += step
        return count

    short = kept = held = 0
    for members in tracks:
        frames = sorted({islands[k]["t"] for k in members})
        small = (max(islands[k]["area"] for k in members) < keep_area
                 and max(islands[k]["rel"] for k in members) < keep_frac)
        first = max((k for k in members if islands[k]["t"] == frames[0]), key=lambda k: islands[k]["area"])
        last = max((k for k in members if islands[k]["t"] == frames[-1]), key=lambda k: islands[k]["area"])
        if small and len(frames) + covered(first, -1) + covered(last, 1) < min_frames:
            short += 1
            for k in members:
                x0, y0, x1, y1 = islands[k]["box"]
                g[islands[k]["t"], y0:y1, x0:x1][islands[k]["region"]] = 0
                m[islands[k]["t"], y0:y1, x0:x1][islands[k]["hair"]] = 0
            continue
        kept += 1
        at = {}
        for k in members:
            at.setdefault(islands[k]["t"], []).append(k)
        for t in range(max(0, frames[0] - pad), min(T, frames[-1] + pad + 1)):
            if t in at:
                continue
            held += 1
            for k in at[min(frames, key=lambda f: abs(f - t))]:
                x0, y0, x1, y1 = islands[k]["box"]
                g[t, y0:y1, x0:x1][islands[k]["region"]] = 1
                m[t, y0:y1, x0:x1][islands[k]["hair"]] = 1
    logger.info(
        "[gen mask] %d island tracks apart from the main region: dropped %d masked under %d frames "
        "(only those with hair under %.0f tokens and %.0f%% of the main region's); kept %d, held "
        "through %d missing frames", len(tracks), short, int(min_frames), float(keep_tokens),
        100 * keep_frac, kept, held,
    )
    return m, g


# ------ 3.2 Alpha Map -----
def soft_alpha(masks: np.ndarray, sigma: float = 2.5, grow_px: int = 3) -> np.ndarray:
    """[T,H,W] binary mask -> [T,H,W] float32 alpha in [0,1] with a feathered boundary.

    grow_px dilates first, then a Gaussian of `sigma` blurs the edge. Growing before
    blurring matters: blurring the raw binary mask pulls alpha below 1 just INSIDE the
    silhouette, which would blend ground-truth hair back over the generated scalp. After
    the dilation the transition band sits OUTSIDE the original boundary, so the whole hair
    region keeps alpha == 1 and only the surrounding pixels ramp down.

    Defaults are tuned for 960x544 (transition band ~6px, sigma 2.5).
    """
    m = (np.asarray(masks) > 0).astype(np.uint8)
    single = m.ndim == 2
    if single:
        m = m[None]
    if int(grow_px) > 0:
        m = dilate_mask_seq(m, kernel_size=2 * int(grow_px) + 1)
    out = np.empty(m.shape, dtype=np.float32)
    for t in range(m.shape[0]):
        blurred = cv2.GaussianBlur(m[t].astype(np.float32), (0, 0), sigmaX=float(sigma))
        out[t] = np.clip(blurred, 0.0, 1.0)
    return out[0] if single else out


def edit_alpha(
    hair_mask: np.ndarray,              # [H,W] or [T,H,W], binary hair silhouette
    dilate_size: int = 9,               # slack the core starts from
    core_grow_px: int = 9,              # extra radius where the edit still wins outright
    feather_px: int = 4,                # width of the 1 -> 0 ramp
    feather_inside: bool = True,        # draw that ramp inward from the boundary, not outward
) -> np.ndarray:
    """Build the generated-image alpha map from a binary hair mask.

    `dilate_size` and `core_grow_px` form one ellipse kernel:
    `kernel_size = dilate_size + 2*core_grow_px`.
    The first contributes roughly half its value to radius; the second contributes its value directly.

    Inward (`feather_inside=True`):
        alpha=0 at the core boundary, rises to 1 over `feather_px` toward the interior, and is
        forced to 0 outside. This preserves all source pixels outside the mask boundary.

    Outward (`feather_inside=False`):
        alpha=1 throughout the core, falls to 0 over `feather_px` outside it, and therefore
        spends background fidelity to preserve the whole generated core.

    The ramp is smoothstep. For inward feather: KEEP
    `edit_alpha_solid(dilate_size, core_grow_px, feather_px) > 0` when parser-missed source hair
    must not be mixed back. If it reaches zero, `(1-alpha)*source` CAN form a dark hairline ring.
    """
    m = (np.asarray(hair_mask) > 0).astype(np.uint8)
    single = m.ndim == 2
    if single:
        m = m[None]
    core = np.asarray(
        dilate_mask_seq(m, kernel_size=int(dilate_size) + 2 * max(0, int(core_grow_px)))
    ).reshape(m.shape).astype(np.float32)
    if int(feather_px) <= 0:
        return core[0] if single else core

    sigma = max(0.8, float(feather_px) / 8.0)
    out = np.empty(core.shape, dtype=np.float32)
    # Per frame, with no temporal coupling: the ramp is a fixed function of the silhouette, so
    # it is only as steady as the masks are. Smooth those upstream if they jitter.
    for t in range(core.shape[0]):
        if feather_inside:
            # Distance measured INSIDE the core, so alpha leaves 0 at the boundary and reaches 1
            # `feather_px` further in.
            dist = cv2.distanceTransform(core[t].astype(np.uint8), cv2.DIST_L2, 5)
            r = np.clip(dist / float(feather_px), 0.0, 1.0)
        else:
            dist = cv2.distanceTransform((core[t] == 0).astype(np.uint8), cv2.DIST_L2, 5)
            r = np.clip(1.0 - dist / float(feather_px), 0.0, 1.0)
        alpha = (r * r * (3.0 - 2.0 * r)).astype(np.float32)
        # GaussianBlur: smooth the transition step and the distance transform's quantisation.
        alpha = cv2.GaussianBlur(alpha, (0, 0), sigma)
        if feather_inside:
            # The blur spills past the boundary; clip it back so the boundary stays hard and
            # `reach` stays where `edit_alpha_reach` says it is.
            alpha = np.clip(alpha, 0.0, 1.0) * core[t]
        else:
            # Restoring the core matters here: the blur would otherwise pull alpha below 1 just
            # inside it and let source pixels back in.
            alpha = np.clip(np.maximum(alpha, core[t]), 0.0, 1.0)
        # The blur leaves a tail below one 8-bit step, which changes no pixel but does shrink
        # the region `match_color` is allowed to measure the offset on. Snap it away.
        alpha[alpha < 1.0 / 512.0] = 0.0
        out[t] = alpha
    return out[0] if single else out


def edit_alpha_reach(
    dilate_size: int, core_grow_px: int, feather_px: int, feather_inside: bool = True,
) -> int:
    """Conservative maximum alpha support past the raw silhouette, in pixels.

    Inward: `dilate_size//2 + core_grow_px + 1`.
    Outward also pays for the ramp and (plus) its Gaussian tail:
    `+ feather_px + ceil(3*sigma)`, where `sigma=max(0.8, feather_px/8)`.
    """
    reach = int(dilate_size) // 2 + max(0, int(core_grow_px)) + 1
    if int(feather_px) > 0 and not feather_inside:
        reach += int(feather_px) + int(math.ceil(3.0 * max(0.8, float(feather_px) / 8.0)))
    return reach


def edit_alpha_solid(dilate_size: int, core_grow_px: int, feather_px: int) -> int:
    """Estimated radius past the raw silhouette that remains effectively pure foreground.

    Inward feather spends its width inside the dilated core. The extra pixel is a conservative
    allowance for distance-transform quantisation and the alpha blur. A value of zero means the
    ramp reaches the raw silhouette, so parser-missed foreground detail can be mixed away.
    """
    feather_cost = int(feather_px) + 1 if int(feather_px) > 0 else 0
    return max(0, int(dilate_size) // 2 + max(0, int(core_grow_px)) - feather_cost)


# ------ 3.3 Color Match (through Membrane) -----
# Mebrane algorithm logical chain:
# [match_color] -> obtain[_membrane_field] -> [_solve_membrane] -> implement[_lowfreq_residual] -> corrected images
def match_color(
    src: np.ndarray,                    # [H,W,3] uint8, the reference exposure
    edited: np.ndarray,                 # [H,W,3] uint8, to be corrected onto it
    agree: np.ndarray,                  # [H,W] bool, same-coordinate scene in both images
    mode: str = "membrane",             # "none" | "global" | "lowfreq" | "membrane"
    sigma: float = 96.0,
    max_shift: float = 30.0,
    stats: Optional[Dict[str, float]] = None,   # filled with {"clamp_frac": ...} if given
) -> np.ndarray:
    """Correct generated exposure/colour before blending.

    `agree` is the alpha==0 source side, where both inputs should depict the same scene at the same coordinates.
    Mode options:
    [global] fits one gain+bias per channel; [lowfreq] extrapolates a blurred residual field;
    [membrane] harmonically extends a log-domain gain and exactly meets its boundary.

    NOTE: This removes a cross-boundary offset, not an intrinsically over-bright generated scalp.

    WARNING: if the `agree` boundary intersects hair, shadow, or translucent strands, their real
    content difference is treated as colour error and propagated inward. A high `clamp_frac`
    indicates this failure; move the alpha boundary clear of the silhouette.
    """
    a = np.asarray(src, dtype=np.float32)
    b = np.asarray(edited, dtype=np.float32)
    w = np.asarray(agree) > 0
    if mode == "none":
        return np.asarray(edited)
    if w.sum() < 64:
        logger.warning("[color] only %d agreeing pixels; skipping colour match", int(w.sum()))
        return np.asarray(edited)

    if mode == "membrane":
        # Multiplicative, i.e. additive in log: shading is illumination TIMES albedo, so a gain
        # rescales the whole tone without flattening the texture a bias would crush.
        d = np.log(a + _LOG_TOE) - np.log(b + _LOG_TOE)
        # d = log(a + ϵ) - log(b + ϵ) = log[(a+ϵ) / (b+ϵ)]
        # if a > b, then d > 0, then f > 0, then b * exp(f) > b, then the result is brighter
        # if a < b, then d < 0, then f < 0, then b * exp(f) < b, then the result is darker
        lim = _max_log(max_shift)
        f = _membrane_field(d, w)
        hole = ~w
        hot = float((np.abs(f) >= lim * 0.999)[hole].mean()) if hole.any() else 0.0
        if stats is not None:
            stats["clamp_frac"] = hot
        if hot > 0.10:
            # A membrane has no interior extrema, so it cannot leave the range of its own
            # boundary. Saturating means the boundary itself was out of range, i.e. `agree` is
            # holding something that is not a colour measurement. Cheap to log, and in a batch
            # run it is the only sign anything went wrong.
            logger.warning(
                "[color] %.0f%% of the corrected region hit the +-%.0f/255 clamp; `agree` is "
                "carrying differences that are not a colour offset", 100 * hot, max_shift,
            )
        return np.clip(np.rint(b * np.exp(np.clip(f, -lim, lim))), 0, 255).astype(np.uint8)

    out = np.empty_like(b)
    for c in range(b.shape[-1]):
        x, y = b[..., c][w], a[..., c][w]
        mx, my = float(x.mean()), float(y.mean())
        var = float(((x - mx) ** 2).sum())
        gain = float(((x - mx) * (y - my)).sum() / var) if var > 1e-6 else 1.0
        gain = float(np.clip(gain, 0.5, 2.0))       # a wild fit means the premise broke
        out[..., c] = b[..., c] * gain + (my - gain * mx)

    if mode == "lowfreq":
        out += _lowfreq_residual(a - out, w, float(sigma), float(max_shift))
    elif mode != "global":
        raise ValueError(
            f"mode must be 'none', 'global', 'lowfreq' or 'membrane', got {mode!r}"
        )
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# Offset inside the log, in 8-bit levels. A pure ratio is unusable near black: two frames of the
# same black region differing by codec noise alone, say 0 against 4, read as log(1/5) = -1.6,
# which is eight times the largest correction this module will ever apply. The offset puts a
# linear toe under the curve so a small ABSOLUTE difference stays a small correction. Sized so
# codec noise at level 0 lands inside the clamp: d ~ delta/_LOG_TOE for small delta, and
# 5 / 24 = 0.21 = _max_log(30). Above ~level 24 the behaviour is the intended pure gain, and
# below it the model is additive anyway -- shading does not stay multiplicative into the toe.
_LOG_TOE = 24.0

def _max_log(max_shift: float) -> float:
    """`max_shift` is stated in 8-bit levels; as a gain that is its effect at mid grey."""
    return float(abs(np.log((128.0 + float(max_shift)) / 128.0)))


def _membrane_field(
    diff: np.ndarray,                   # [H,W,C] the measured difference (garbage where ~known)
    known: np.ndarray,                  # [H,W] bool, where `diff` is real
    scale: float = 0.125,               # solve on 1/8 resolution grids
    iters: int = 96,
) -> np.ndarray:
    """Harmonically extend a measured correction field into an unknown region.

    Solves `laplacian(f)=0` ∇^2 f = 0 in `~known` with `f=diff` on the boundary. The field therefore
    meets the measured source/generated difference without a step and has no interior extrema.
    `diff` outside `known` is discarded before downsampling because it compares different
    content. The `scale`=1/8 solve is sufficient for this deliberately low-frequency field.
    """
    k = np.asarray(known)
    if not k.any(): # no known boundary pixels -> return all zeros
        return np.zeros_like(np.asarray(diff, dtype=np.float32))
    return _upsample_field(_membrane_coarse(diff, k, scale, iters), k.shape)


def _membrane_coarse(
    diff: np.ndarray, known: np.ndarray, scale: float = 0.125, iters: int = 96,
) -> np.ndarray:
    """The grid solve behind `_membrane_field`, left at `scale` resolution -> [h,w,C] float32."""
    d = np.asarray(diff, dtype=np.float32)
    if d.ndim == 2:
        d = d[..., None]

    # Mask before resampling: outside `known` the difference is meaningless (hair against
    # scalp), so averaging it in would poison the boundary condition.
    kf = np.asarray(known).astype(np.float32)
    ds = cv2.resize(d * kf[..., None], None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ks = cv2.resize(kf, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if ds.ndim == 2:
        ds = ds[..., None]
    small = np.where(ks[..., None] > 1e-3, ds / np.maximum(ks[..., None], 1e-6), 0.0)
    # Jacobi/Gauss-Seidel iterations of _solve_membrane
    # -> solve the Laplace equation ∇^2 f = 0 inside the hole with f = diff on its boundary.
    f = _solve_membrane(small.astype(np.float32), ks > 0.5, iters)
    return f[..., None] if f.ndim == 2 else f


def _upsample_field(f: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """Grid field [h,w,C] -> [H,W,C] at the image resolution, bilinear."""
    h, w = shape[:2]
    up = cv2.resize(f, (w, h), interpolation=cv2.INTER_LINEAR)
    return up[..., None] if up.ndim == 2 else up


def _solve_membrane(d: np.ndarray, known: np.ndarray, iters: int) -> np.ndarray:
    """Coarse-to-fine Jacobi for grad^2 f = 0, f|known = d|known -> same shape as `d`."""
    if min(d.shape[:2]) > 8:
        half = cv2.resize(d * known[..., None].astype(np.float32), None, fx=0.5, fy=0.5,
                          interpolation=cv2.INTER_AREA)
        hk = cv2.resize(known.astype(np.float32), None, fx=0.5, fy=0.5,
                        interpolation=cv2.INTER_AREA)
        if half.ndim == 2:
            half = half[..., None]
        seed = np.where(hk[..., None] > 1e-3, half / np.maximum(hk[..., None], 1e-6), 0.0)
        coarse = _solve_membrane(seed.astype(np.float32), hk > 0.5, iters)
        f = cv2.resize(coarse, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_LINEAR)
        if f.ndim == 2:
            f = f[..., None]
    else:
        f = np.zeros_like(d)

    m = known[..., None]
    f = np.where(m, d, f)
    for _ in range(int(iters)):
        f = np.where(m, d, _neighbour_mean(f))
    return f


def _neighbour_mean(f: np.ndarray) -> np.ndarray:
    """4-neighbour average with replicated borders (one Jacobi sweep of the Laplacian)."""
    p = cv2.copyMakeBorder(f, 1, 1, 1, 1, cv2.BORDER_REPLICATE)
    return (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) * 0.25


def _lowfreq_residual(
    residual: np.ndarray, weight: np.ndarray, sigma: float, max_shift: float,
) -> np.ndarray:
    """Smooth `residual` where `weight` holds and extrapolate it everywhere else.

    Normalised convolution: blur(residual * w) / blur(w). The division is what turns a blur
    into an extrapolation -- inside the hole the numerator only accumulates real samples from
    the surrounding ring and the denominator normalises by how many arrived, so the field
    continues smoothly inwards instead of decaying to zero and re-creating an edge.
    """
    w = (np.asarray(weight) > 0).astype(np.float32)
    r = np.asarray(residual, dtype=np.float32) * w[..., None]
    h, wid = w.shape

    # The field is low-frequency by construction, so estimate it small: a sigma of ~100px
    # would otherwise mean a 600-tap kernel over the full frame.
    scale = 0.25 if sigma * 0.25 >= 1.0 else 1.0
    if scale < 1.0:
        r = cv2.resize(r, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        w = cv2.resize(w, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    num = cv2.GaussianBlur(r, (0, 0), sigma * scale)
    den = cv2.GaussianBlur(w, (0, 0), sigma * scale)[..., None]
    field = np.where(den > 1e-3, num / np.maximum(den, 1e-6), 0.0).astype(np.float32)

    if scale < 1.0:
        field = cv2.resize(field, (wid, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(field, -float(max_shift), float(max_shift))


# ------ 3.4 Letterbox Mask -----
def letterbox_mask(
    video: np.ndarray, thresh: int = 6, max_frac: float = 0.15, pair_max_frac: float = 0.45,
) -> np.ndarray:
    """Detect constant dark edge padding -> [H,W] bool.

    Letterbox bars are excluded from both alpha compositing and colour matching: generated codecs
    shift near-black values enough to poison the log-colour estimate, while the source bars should
    remain exact. Detection: see `letterbox_bounds`.
    """
    v = np.asarray(video)
    h, w = (v.shape[0], v.shape[1]) if v.ndim == 3 else (v.shape[1], v.shape[2])
    top, bottom, left, right = letterbox_bounds(v, thresh=thresh, max_frac=max_frac, pair_max_frac=pair_max_frac,)
    pad = np.zeros((h, w), dtype=bool)
    for sl in (np.s_[:top], np.s_[h - bottom:] if bottom else np.s_[0:0]):
        pad[sl] = True
    for sl in (np.s_[:, :left], np.s_[:, w - right:] if right else np.s_[:, 0:0]):
        pad[sl] = True
    if pad.any():
        logger.info(
            "[pad] letterbox bars: top=%d bottom=%d left=%d right=%d px, held out of the "
            "colour match and of the composite", top, bottom, left, right,
        )
    return pad


def letterbox_bounds(
    video: np.ndarray, thresh: int = 6, max_frac: float = 0.15, pair_max_frac: float = 0.45,
    edge_thresh: int = 24, edge_px: int = 2,
) -> Tuple[int, int, int, int]:
    """Return detected letterbox widths as `(top, bottom, left, right)`.

    Image editors often treat black bars as scene content and rescale the subject into them.
    Callers crop to these bounds before editing, then paste the result back into the untouched
    canvas so keyframe and video coordinates remain aligned. Detection matches `letterbox_mask`.

    A bar is flat black: the full row/column stays at or below `thresh` in every frame (bars measure
    0-4 across the samples). The codec smears the picture into its last 1-2 rows, so a bar found
    that way also takes up to `edge_px` more rows at or below `edge_thresh`. One threshold of 24
    for the whole bar took dark scenery for bars: a black curtain at 5-14 (instance48) lost 48 px
    off the top, down to the hair, and 200/280 px off the sides.
    """
    v = np.asarray(video)
    if v.ndim == 3 and v.shape[-1] == 3:        # a single frame
        v = v[None]
    h, w = v.shape[1], v.shape[2]
    rows = v.transpose(1, 0, 2, 3).reshape(h, -1).max(axis=1)
    cols = v.transpose(2, 0, 1, 3).reshape(w, -1).max(axis=1)

    def inward(profile):
        n = len(profile)
        k = int(np.argmax(profile > thresh)) if (profile > thresh).any() else n
        if 0 < k < n:
            stop = min(n, k + edge_px)
            while k < stop and profile[k] <= edge_thresh:
                k += 1
        return k

    def run(profile):
        n = len(profile)
        lead, tail = inward(profile), inward(profile[::-1])
        pair = min(lead, tail, int(pair_max_frac * n))
        # fit_pad's two bars differ by 1 px on an odd pad, and the codec can blur one edge more.
        limit = pair + max(2, int(max_frac * (n - 2 * pair)))
        return min(lead, limit), min(tail, limit)

    top, bottom = run(rows)
    left, right = run(cols)
    return top, bottom, left, right


# ------ 3.5 Alpha Blend -----
def alpha_blend(alpha: np.ndarray, fg: np.ndarray, bg: np.ndarray) -> np.ndarray:
    """out = alpha * fg + (1 - alpha) * bg, for [T,H,W] alpha and [T,H,W,3] uint8 videos.

    V_bald = M_soft (*) V_teacher + (1 - M_soft) (*) V_gt. The generated video
    is only trusted inside the (feathered) hair mask; everywhere else the ground-truth
    pixels are pasted back, because the self-supervised objective demands a 100% faithful
    background and video editors hallucinate freely outside the edit region.
    """
    a = np.asarray(alpha, dtype=np.float32)
    if a.ndim == 3:
        a = a[..., None]
    out = a * np.asarray(fg, dtype=np.float32) + (1.0 - a) * np.asarray(bg, dtype=np.float32)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ============================================================
# 4. Keyframe Blending
# ============================================================
# PASTE CHAIN **CORE**:
# paste_back_edit: [edit_alpha] -> [match_color] -> [alpha_blend]
def paste_back_edit(
    src: np.ndarray,                    # [H,W,3] uint8, the original keyframe
    edited: np.ndarray,                 # [H,W,3] uint8, the maskless edit
    hair_mask: np.ndarray,              # [H,W]
    dilate_size: int = 15,
    core_grow_px: int = 9,
    feather_px: int = 16,
    feather_inside: bool = True,
    color_match: str = "membrane",
    color_sigma: Optional[float] = None,
) -> np.ndarray:
    """Colour-match a maskless edit, then composite it over its source:

    `edit_alpha` chooses where generated pixels may survive:
    alpha -> 0 -> source pixels are preserved exactly.
    alpha -> 1 -> generated pixels are mixed back.
    `match_color` removes the smooth offset at that boundary;
    `alpha_blend` restores the source elsewhere.
    NOTICE: Matching must happen first,  because blending would destroy the
    clean source/generated comparison used to measure the offset.
    """
    a = np.asarray(src)
    b = np.asarray(edited)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: src {a.shape} vs edited {b.shape}")

    alpha = edit_alpha(hair_mask, dilate_size, core_grow_px, feather_px, feather_inside)
    alpha, agree = _composite_regions(alpha, a)
    if color_sigma is None:
        # A fraction of the head, not of the frame. The field is fitted on `agree`, which holds
        # both the lower face and the background, and only the face carries the editor's error
        # when it regrades the person but not the scene. Too broad a sigma averages the two, so
        # the correction reaching the forehead is diluted by a background that was already
        # right: on a synthetic regrade 0.5 * extent left 11.8/255 of offset in the core
        # against 7.8 for 0.2. That is the offset, not how visible it is -- the eye follows the
        # gradient across the ramp, so `feather_px` is the knob for a seam that shows, and this
        # one only lowers what the ramp has to hide.
        color_sigma = float(np.clip(0.2 * _mask_extent(hair_mask), 16.0, 240.0))
    b = match_color(a, b, agree, mode=color_match, sigma=color_sigma)
    return alpha_blend(alpha[None], b[None], a[None])[0]


def _composite_regions(alpha: np.ndarray, video: np.ndarray):
    """-> (alpha with the letterbox zeroed, the region the colour match may measure on).

    The bars have to be kept out of both jobs, and they are NOT the same exclusion. The composite
    must not write there, so alpha goes to 0. But `agree` cannot just be `alpha <= 0` after that,
    or zeroing the bars would hand them to the colour match as measurements -- exactly backwards.
    """
    pad = letterbox_mask(video)
    if not pad.any():
        return alpha, alpha <= 0.0
    out = np.where(pad, np.float32(0.0), alpha)
    return out, (out <= 0.0) & ~pad


def _mask_extent(mask: np.ndarray) -> float:
    """Longer side of the mask's bounding box, in pixels (0 for an empty mask)."""
    ys, xs = np.nonzero(np.asarray(mask) > 0)
    if ys.size == 0:
        return 0.0
    return float(max(ys.max() - ys.min(), xs.max() - xs.min()) + 1)


# Metric for Keyframe Blending:
def outside_mask_drift(
    before: np.ndarray,                 # [H,W,3] uint8, the source keyframe
    after: np.ndarray,                  # [H,W,3] uint8, the edited keyframe
    mask: np.ndarray,                   # [H,W] the region the edit was allowed to touch
    dilate_size: int = 15,
    threshold: int = 12,
    exclude: Optional[np.ndarray] = None,   # [H,W] further pixels to ignore
) -> Dict[str, float]:
    """Quality gate for MASKLESS editors: how much changed where nothing should have.

    For each scored pixel, diff is the maximum absolute RGB-channel change. [mean_abs] averages
    that value; [changed_frac] is the share above [threshold].

    Pass the alpha map from `edit_alpha` as `exclude` to skip a composite's transition band as
    well. The unexcluded metric is `drift`; the excluded metric is `beyond`, which should be
    near zero because alpha==0 is intended to preserve the source exactly.
    """
    a = np.asarray(before, dtype=np.int16)
    b = np.asarray(after, dtype=np.int16)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    keep = dilate_mask_seq(np.asarray(mask), kernel_size=int(dilate_size)) == 0
    if exclude is not None:
        keep &= ~(np.asarray(exclude).reshape(keep.shape) > 0)
    if not keep.any():
        return {"mean_abs": 0.0, "changed_frac": 0.0, "n_pixels": 0.0}
    diff = np.abs(a - b).max(axis=-1)[keep]
    return {
        "mean_abs": float(diff.mean()),
        "changed_frac": float((diff > int(threshold)).mean()),
        "n_pixels": float(keep.sum()),
    }


def edit_misalignment(
    before: np.ndarray,                 # [H,W,3] uint8, the source keyframe
    after: np.ndarray,                  # [H,W,3] uint8, the editor's raw result
    keep: np.ndarray,                   # [H,W] pixels the edit should have left where they were
    region: Optional[Tuple[int, int, int, int]] = None,    # (y0, y1, x0, x1) the shift is read over
    min_inliers: int = 20,
) -> Optional[Dict[str, float]]:
    """Quality gate for MASKLESS editors: did the picture move?

    outside_mask_drift cannot see this. It scores the composite, which is the source wherever
    alpha is 0, so an edit redrawn 20px off still reads as clean -- while its hair, pasted onto
    the source, no longer sits on the head. Here SIFT matches between the two images on `keep`
    are fitted with one RANSAC affine, i.e. the frame-wide resample or re-framing the editor did:
        sx, sy      scale along x / y; unequal means the frame was stretched
        shift_px    the farthest that affine moves a corner of `region` (the new hair's box), so
                    the hair-to-head misalignment the composite inherits
        inliers     matches the affine explains (of `matches`)
    None when fewer than `min_inliers` matches hold up: too little unedited picture to judge.
    """
    g1 = cv2.cvtColor(np.ascontiguousarray(before, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(np.ascontiguousarray(after, dtype=np.uint8), cv2.COLOR_RGB2GRAY)
    if g1.shape != g2.shape:
        raise ValueError(f"shape mismatch: {g1.shape} vs {g2.shape}")
    m = (np.asarray(keep).reshape(g1.shape) > 0).astype(np.uint8) * 255
    sift = cv2.SIFT_create(4000)
    k1, d1 = sift.detectAndCompute(g1, m)
    k2, d2 = sift.detectAndCompute(g2, m)
    if d1 is None or d2 is None or len(k2) < 2:
        return None
    pairs = cv2.BFMatcher().knnMatch(d1, d2, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < min_inliers:
        return None
    src = np.float32([k1[g.queryIdx].pt for g in good])
    dst = np.float32([k2[g.trainIdx].pt for g in good])
    M, inliers = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None or int(inliers.sum()) < min_inliers:
        return None

    H, W = g1.shape
    y0, y1, x0, x1 = region if region is not None else (0, H, 0, W)
    corners = np.array(
        [[x0, y0, 1], [x1 - 1, y0, 1], [x0, y1 - 1, 1], [x1 - 1, y1 - 1, 1]], dtype=np.float64,
    )
    shift = np.linalg.norm(corners @ M.T - corners[:, :2], axis=1).max()
    return {
        "sx": round(float(np.hypot(M[0, 0], M[1, 0])), 4),
        "sy": round(float(np.hypot(M[0, 1], M[1, 1])), 4),
        "shift_px": round(float(shift), 2),
        "inliers": int(inliers.sum()),
        "matches": len(good),
    }


# ============================================================
# 4. Video compositing
# ============================================================
def paste_back_video(
    gt: np.ndarray,                     # [T,H,W,3] uint8, V_gt
    teacher: np.ndarray,                # [T,H,W,3] uint8, the generated video
    hair_mask: np.ndarray,              # [T,H,W], the raw parser silhouette
    dilate_size: int = 1,
    core_grow_px: int = 3,
    feather_px: int = 7,
    feather_inside: bool = True,
    color_match: str = "membrane",
    color_sigma: Optional[float] = None,
    stats: Optional[Dict[str, float]] = None,
    color_temporal_sigma: float = 0.0,
    color_temporal_band_px: float = 12.0,
) -> np.ndarray:
    """Video equivalent of `paste_back_edit`.

    Colour correction is fitted per frame where alpha==0, then the generated video is retained
    only under alpha. A wider feather cannot remove a colour step; it only spreads that error
    across more pixels and restores less source content.

    `color_temporal_sigma` > 0 (membrane only) also low-passes the field in time; see
    `_membrane_video`. 0 keeps the independent per-frame fit.
    """
    a = np.asarray(gt)
    b = np.asarray(teacher)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: gt {a.shape} vs teacher {b.shape}")

    alpha = edit_alpha(hair_mask, dilate_size, core_grow_px, feather_px, feather_inside)
    # Where alpha is 0 the composite is pure GT, so `agree` is both "the two videos agree here"
    # and "this is the line the teacher has to meet" -- with `feather_inside` those coincide
    # exactly on the dilated silhouette. Minus the letterbox, which is neither.
    alpha, agree = _composite_regions(alpha, a)
    if color_match == "membrane" and float(color_temporal_sigma) > 0:
        b = _membrane_video(a, b, agree, float(color_temporal_sigma),
                            float(color_temporal_band_px), stats=stats)
    elif color_match != "none":
        if color_sigma is None:
            # One sigma for the whole clip, measured on the union silhouette, so the correction
            # field does not breathe as the head moves.
            union = np.any(np.asarray(hair_mask) > 0, axis=0)
            color_sigma = float(np.clip(0.2 * _mask_extent(union), 16.0, 240.0))
        matched = np.empty_like(b)
        clamp = []
        for t in range(b.shape[0]):
            per_frame: Dict[str, float] = {}
            matched[t] = match_color(
                a[t], b[t], agree[t], mode=color_match, sigma=float(color_sigma),
                stats=per_frame,
            )
            clamp.append(per_frame.get("clamp_frac", 0.0))
        b = matched
        if stats is not None and clamp:
            # Worst frame as well as the mean: one bad frame is a visible flash, and a mean over
            # 145 frames hides it. Both go in the manifest so a batch run can be triaged offline.
            stats["clamp_frac"] = float(np.mean(clamp))
            stats["clamp_frac_max"] = float(np.max(clamp))
    return alpha_blend(alpha, b, a)


def _membrane_video(
    src: np.ndarray,                    # [T,H,W,3] uint8, the reference exposure
    edited: np.ndarray,                 # [T,H,W,3] uint8, to be corrected onto it
    agree: np.ndarray,                  # [T,H,W] bool, alpha==0 minus the letterbox
    temporal_sigma: float,              # frames
    band_px: float,                     # handover distance inward from the blend boundary
    max_shift: float = 30.0,
    stats: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Membrane colour match for a clip whose field is steady in time -> [T,H,W,3] uint8.

    A per-frame fit takes its boundary values from the ring just outside the blend, and whatever
    changes there between frames is carried harmonically into the whole interior: the boundary
    sliding across the 1/8 solve grid flips cells between measured and solved, codec noise and
    real content at the ring shift the measurement. None of that is a change in exposure, yet a
    patch of the scalp brightens and darkens with it while the teacher itself holds steady.

    So every frame's grid field is also Gaussian low-passed in time (`temporal_sigma` frames,
    over frames that had a fit, ends held), and the two are handed over by distance from the
    blend boundary: the per-frame field on the boundary itself, where the composite has to meet
    the source in that very frame, the time-smoothed one from `band_px` inward. band_px=0 smooths
    the boundary too. The grid is low-frequency, so a few frames of head motion at fixed
    coordinates barely move it.
    """
    a = np.asarray(src)
    b = np.asarray(edited)
    n = b.shape[0]
    lim = _max_log(max_shift)

    grids: List[Optional[np.ndarray]] = []
    for t in range(n):
        w = np.asarray(agree[t]) > 0
        if w.sum() < 64:
            grids.append(None)
            continue
        d = np.log(a[t].astype(np.float32) + _LOG_TOE) - np.log(b[t].astype(np.float32) + _LOG_TOE)
        grids.append(_membrane_coarse(d, w))
    valid = np.array([g is not None for g in grids], dtype=np.float32)
    if not valid.any():
        logger.warning("[color] no frame has enough agreeing pixels; skipping colour match")
        return b
    zero = np.zeros_like(next(g for g in grids if g is not None))
    grid = np.stack([zero if g is None else g for g in grids], axis=0)
    smooth = _temporal_lowpass(grid, valid, float(temporal_sigma))

    out = np.empty_like(b)
    clamp: List[float] = []
    for t in range(n):
        w = np.asarray(agree[t]) > 0
        field = _upsample_field(smooth[t], w.shape)
        if grids[t] is not None and band_px > 0:
            dist = cv2.distanceTransform((~w).astype(np.uint8), cv2.DIST_L2, 5)
            r = np.clip(dist / float(band_px), 0.0, 1.0)
            per_frame = (1.0 - r * r * (3.0 - 2.0 * r))[..., None]
            field += per_frame * (_upsample_field(grids[t], w.shape) - field)
        hole = ~w
        hot = float((np.abs(field) >= lim * 0.999)[hole].mean()) if hole.any() else 0.0
        clamp.append(hot)
        if hot > 0.10:
            logger.warning(
                "[color] frame %d: %.0f%% of the corrected region hit the +-%.0f/255 clamp; "
                "`agree` is carrying differences that are not a colour offset",
                t, 100 * hot, max_shift,
            )
        out[t] = np.clip(
            np.rint(b[t].astype(np.float32) * np.exp(np.clip(field, -lim, lim))), 0, 255,
        ).astype(np.uint8)

    if stats is not None:
        stats["clamp_frac"] = float(np.mean(clamp))
        stats["clamp_frac_max"] = float(np.max(clamp))
    return out


def _temporal_lowpass(x: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian low-pass of [T,...] along time, over frames with valid=1 only, ends held."""
    r = max(1, int(math.ceil(3.0 * sigma)))
    offsets = np.arange(-r, r + 1)
    kernel = np.exp(-0.5 * (offsets / float(sigma)) ** 2).astype(np.float32)
    n = x.shape[0]
    num = np.zeros_like(x, dtype=np.float32)
    den = np.zeros(n, dtype=np.float32)
    for k, off in zip(kernel, offsets):
        idx = np.clip(np.arange(n) + off, 0, n - 1)
        wt = k * valid[idx]
        num += wt.reshape((n,) + (1,) * (x.ndim - 1)) * x[idx]
        den += wt
    den = np.maximum(den, 1e-6).reshape((n,) + (1,) * (x.ndim - 1))
    return num / den


def gray_masked_video(video: np.ndarray, mask: np.ndarray, gray: int = 127) -> np.ndarray:
    """Paint the mask region of a [T,H,W,3] uint8 video with neutral gray -> uint8.

    127 is the same "this area is unknown" fill the training sampler uses for src_video
    (data/base.py maps it to 0.0 in [-1,1] space), so the OOD source videos are drawn from
    exactly the same distribution as the self-supervised ones.
    """
    m = (np.asarray(mask) > 0)[..., None]
    v = np.asarray(video)
    return np.where(m, np.full_like(v, int(gray)), v).astype(np.uint8)


def compose_transfer(
    bald: np.ndarray,                   # [T,H,W,3] uint8, V_bald (step e output)
    teacher: np.ndarray,                # [T,H,W,3] uint8, the step f teacher (transfer_raw)
    hair_mask: np.ndarray,              # [T,H,W] uint8, M_raw  (the GT hair mask)
    edit_mask: np.ndarray,              # [T,H,W] uint8, M_edit (Sapiens2 on the teacher)
    input_mask: Optional[np.ndarray] = None,  # [T,H,W], M_edit grown into the model-input mask
    gray: int = 127,
    dilate_size: int = 9,
    core_grow_px: int = 0,
    feather_px: int = 3,
    feather_inside: bool = True,
    color_match: str = "membrane",
    color_sigma: Optional[float] = None,
    stats: Optional[Dict[str, float]] = None,
) -> Dict[str, np.ndarray]:
    """Build the transfer training pair.

        V_transfer        = A (*) V_teacher + (1 - A) (*) V_bald,  A = edit_alpha(M_edit)
        V_masked_transfer = M_in (*) gray127 + (1 - M_in) (*) V_transfer
        delta_remove      = M_raw AND (1 - M_edit)        -- reported, not composited

    M_edit controls the only final boundary: outside it the whole bald video is used, avoiding
    a second cut between bald video and GT. `masked_transfer` is made from the finished transfer
    video so input and target remain identical outside the grey. Its grey covers M_in, the
    model-input mask (`input_mask`, M_edit when not given), so it is the source video the loader
    builds from that mask. `delta_remove` records where the original style covered content that
    the new style exposes; it is the OOD inpainting region.

    Returns {"delta_remove" [T,H,W] uint8, "transfer" [T,H,W,3] uint8,
             "masked_transfer" [T,H,W,3] uint8}.
    """
    m_raw = (np.asarray(hair_mask) > 0)
    m_edit = (np.asarray(edit_mask) > 0)
    if m_raw.shape != m_edit.shape:
        raise ValueError(f"mask shape mismatch: M_raw {m_raw.shape} vs M_edit {m_edit.shape}")
    v_bald = np.asarray(bald)
    if v_bald.shape[:3] != m_edit.shape:
        raise ValueError(f"video shape {v_bald.shape[:3]} does not match M_edit {m_edit.shape}")

    transfer = paste_back_video(
        v_bald, np.asarray(teacher), m_edit,
        dilate_size=dilate_size, core_grow_px=core_grow_px, feather_px=feather_px,
        feather_inside=feather_inside, color_match=color_match, color_sigma=color_sigma,
        stats=stats,
    )
    return {
        "delta_remove": (m_raw & (~m_edit)).astype(np.uint8),
        "transfer": transfer,
        "masked_transfer": gray_masked_video(
            transfer, m_edit if input_mask is None else input_mask, gray=gray,
        ),
    }


def transfer_fidelity(
    gt: np.ndarray,                     # [T,H,W,3] uint8, the source clip
    transfer: np.ndarray,               # [T,H,W,3] uint8, transfer.mp4
    hair_mask: np.ndarray,              # [T,H,W], M_raw  (the GT silhouette)
    edit_mask: np.ndarray,              # [T,H,W], M_edit (the generated silhouette)
    dilate_size: int = 5,
    threshold: int = 12,
) -> Dict[str, float]:
    """End-to-end transfer fidelity where neither original nor edited hairstyle reaches.

    Scores the transfer video against GT outside a metric-only dilation of `M_raw | M_edit`, so
    it includes accumulated bald/transfer/codec drift but excludes legitimate soft-edge mixing.

    Returns {"coverage" (share of frame scored), "mean_abs" (0-255), "changed_frac",
             "psnr" (dB over the scored region), "n_pixels"}.
    """
    a = np.asarray(gt, dtype=np.int16)
    b = np.asarray(transfer, dtype=np.int16)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: gt {a.shape} vs transfer {b.shape}")
    union = (np.asarray(hair_mask) > 0) | (np.asarray(edit_mask) > 0)
    keep = dilate_mask_seq(union.astype(np.uint8), kernel_size=int(dilate_size)) == 0
    if not keep.any():
        return {"coverage": 0.0, "mean_abs": 0.0, "changed_frac": 0.0,
                "psnr": float("inf"), "n_pixels": 0.0}

    diff = (a - b)[keep]                            # [N,3]
    worst = np.abs(diff).max(axis=-1)
    mse = float((diff.astype(np.float64) ** 2).mean())
    return {
        "coverage": float(keep.mean()),
        "mean_abs": float(worst.mean()),
        "changed_frac": float((worst > int(threshold)).mean()),
        "psnr": float("inf") if mse <= 0 else float(10.0 * np.log10(255.0 ** 2 / mse)),
        "n_pixels": float(worst.size),
    }
