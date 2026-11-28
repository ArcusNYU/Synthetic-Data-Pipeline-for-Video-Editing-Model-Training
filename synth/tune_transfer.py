#!/usr/bin/env python3
"""Tune the transfer.mp4 composite offline, against an already-generated transfer_raw.mp4.

stage_transfer builds transfer.mp4 in one call:

    transfer = paste_back_video(bald, teacher, m_edit, dilate_size=blend_dilate_size,
                                core_grow_px=transfer_video_core_grow_px,
                                feather_px=transfer_video_feather_px,
                                color_match=transfer_video_color_match)

This drives that exact call (imported from geom, not re-implemented) over a sweep of the knobs,
so a combo that looks right here goes into Config / --blend-dilate-size /
--transfer-video-core-grow / --transfer-video-feather. It needs:

    transfer/transfer_raw.mp4  the VACE transfer teacher           (fg of the blend)
    bald/bald.mp4              the bald video                      (bg of the blend)
    transfer/transfer.npz      mask_raw = M_edit, Sapiens2's hair mask on the teacher (drives edit_alpha)
    <clip>.mp4                 the source clip                     (only for the fidelity metric)
    masks.npz                  M_raw, the source hair mask         (only for the fidelity metric)

This is NOT the bald composite with different filenames, and the difference decides the knobs.
There the mask was the thing being REMOVED, so the job was to bury strands the parser missed and
the enemy was pasting hair back. Here the mask is the thing being KEPT, and the two failure modes
both live just OUTSIDE it:

    the fuzz      a hairline is a few px of vellus hair over skin, and a binary parse cuts
                  through the middle of it. Everything the parse dropped is replaced by the bald
                  video's clean skin, and an outline that sharp is what makes the result read as
                  a cut-out. `fuzz%` measures it.
    the tone      the colour match fits its field where the two videos are supposed to agree,
                  i.e. immediately outside the band. Put that line ON the hairline and what it
                  measures is the hair's own shadow and its half-transparent strands, not an
                  exposure offset -- and a membrane propagates that faithfully into the whole
                  interior, so the hair changes colour. `tone` and `clamp%` measure it.

Both are fixed by the same move -- push the band out until its outer edge is on plain skin -- so
unlike tune_bald there is no tension to balance: raise the band until fuzz%, tone and clamp% all
settle, then use the smallest feather that hides what is left. Unlike bald generation there is
no single radial `reach` budget: transfer VACE has an outer box seam and an inner face-hole seam,
so both must be checked against M_edit in the preview.

There are only TWO knobs here, despite there being three flags. `edit_alpha` dilates by
`dilate_size + 2*core_grow_px`, one kernel, so `--blend-dilate-size 17 --c 0` and
`--blend-dilate-size 1 --c 8` are the same band. --blend-dilate-size defaults to 15, the
locked base dilation every demo.py blend shares, so the band is swept with --c. The core also
pays for step 2: with the ramp drawn inward,
every px of feather is taken off the solid radius, so the core is how you pay for a feather
without undoing step 1. --hold-solid does that arithmetic.

Five readouts:
    solid    radius the composite is PURE teacher out to. Inward feather costs feather+1 px;
             feather=0 costs nothing. This is what has to clear the fuzz layer.
    reach    where alpha hits 0, and so where the colour match takes its measurement. Not a
             budget here, but pushing it out is what quiets `tone`.
    fuzz%    share of the hair the teacher drew outside M_edit that comes out as bald anyway.
             The cut-out look. Falls with solid. A curve to be read for its knee, not a target:
             see fuzz_dropped for what it cannot tell you.
    tone     mean signed luma the colour match added to the hair interior, in 8-bit levels.
             Near 0 is right. Large positive is the "why did the hair get brighter" failure.
    clamp%   share of the corrected region that saturated the +-30/255 clamp, i.e. how much of
             `agree` was not a colour measurement at all. Should be a few percent at most.

Only numpy + opencv are needed (no torch): `pip install numpy opencv-python`.

Examples
--------
    python tune_transfer.py -i 0              # d15_c0_f0 on synth/samples/instance0
    python tune_transfer.py -i 0 --no-video --c 0,3,6,9 --f 0
    python tune_transfer.py -i 0 --c 4 --f 0,3,6,9
    python tune_transfer.py -i 0 --frame 40   # diagnose a specific frame
"""

from __future__ import annotations

import argparse
import itertools
import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from geom import (                                                           # noqa: E402
    dilate_mask_seq, edit_alpha, edit_alpha_reach, edit_alpha_solid,
    letterbox_mask, paste_back_video, transfer_fidelity,
)
# The preview I/O is shared with the bald tuner rather than duplicated; it is the same ffmpeg
# pipe and the same auto-detect rule for "which mp4 is the source clip".
from tune_bald import (                                                      # noqa: E402
    _bbox, _find_clip, _ints, _row, _contours, add_root_args, load_masks, read_video_rgb,
    resolve_root, write_video_rgb,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("tune_transfer")


# ============================================================
# Metrics
# ============================================================
def fuzz_dropped(
    bald: np.ndarray, transfer: np.ndarray, alpha: np.ndarray, m_edit: np.ndarray,
    band_px: int = 12, change_thr: int = 16, covered_thr: float = 0.5,
) -> float:
    """Share of the hair drawn OUTSIDE M_edit that the composite throws away -> 0-1.

    Where the teacher differs from the bald video just past the silhouette, it drew something --
    and past the silhouette the only thing it can be drawing is the soft edge of the hair, the
    strands and half-covered skin the parse could not commit to. Where alpha is low there, the
    bald video's clean skin wins instead and that fuzz is gone from the sample.

    The mirror image of tune_bald's `hair_leak`: same geometry, opposite verdict. There a low
    alpha over changed pixels was the fix (source pasted back over removed hair); here it is the
    fault (fuzz discarded). 0 means the band kept all of it.

    Read it as a curve, not as a target. `band_px` is a fixed measuring ring, so a band whose
    solid radius reaches past it scores 0 by construction rather than by merit -- the driver
    flags those rows. Nor is everything inside the ring fuzz: VACE re-renders the whole head, so
    some of what it "drew" out there is just its own drift. The number that means something is
    where the curve stops falling steeply.
    """
    m = np.asarray(m_edit) > 0
    band = (dilate_mask_seq(m.astype(np.uint8), kernel_size=2 * int(band_px) + 1) > 0) & ~m
    drawn = np.abs(bald.astype(np.int16) - transfer.astype(np.int16)).max(-1) > int(change_thr)
    drawn &= band
    total = int(drawn.sum())
    if total == 0:
        return 0.0
    return float((drawn & (np.asarray(alpha) < float(covered_thr))).sum()) / float(total)


def tone_shift(
    comp: np.ndarray, transfer: np.ndarray, alpha: np.ndarray, m_edit: np.ndarray,
) -> float:
    """Mean signed luma the colour match added to the hair interior -> 8-bit levels.

    Inside the mask, where alpha is 1, the composite IS the colour-matched teacher, so the
    difference from the raw teacher is precisely what match_color did. It is supposed to be a
    small correction removing VACE's re-encode drift. A big positive number means the field was
    fitted on the hairline -- bright scalp against dark hair -- and the membrane carried that
    into the interior, which is the hair visibly changing colour.
    """
    core = (np.asarray(alpha) >= 0.999) & (np.asarray(m_edit) > 0)
    if not core.any():
        return 0.0
    luma = np.array([0.299, 0.587, 0.114], np.float32)
    a = (np.asarray(comp, np.float32) @ luma)[core]
    b = (np.asarray(transfer, np.float32) @ luma)[core]
    return float((a - b).mean())


def clamp_frac(stats: Dict[str, float]) -> float:
    return float(stats.get("clamp_frac", 0.0))


# ============================================================
# Diagnostics
# ============================================================
def contact_sheet(
    bald: np.ndarray, transfer: np.ndarray, comp: np.ndarray, alpha: np.ndarray,
    m_edit: np.ndarray, dilate: int, core: int, zoom_h: int = 300,
) -> np.ndarray:
    """One still per combo: full-frame row over a zoomed-hairline row.

    Contours: yellow is Sapiens2's silhouette (where the parse thinks the hair ends), cyan is the
    alpha==1 core (where the teacher wins outright, so the fuzz between yellow and cyan is what
    survives), magenta is the outer edge of the ramp. The cut-out look is cyan sitting ON yellow;
    the fix is cyan a few px outside it.
    """
    heat = cv2.applyColorMap((np.clip(alpha, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)

    core_mask = dilate_mask_seq(
        m_edit[None], kernel_size=int(dilate) + 2 * max(0, int(core)),
    )[0]
    over = comp.copy()
    cv2.drawContours(over, _contours(m_edit), -1, (255, 255, 0), 1)              # silhouette
    cv2.drawContours(over, _contours(core_mask), -1, (0, 255, 255), 1)           # alpha==1 core
    cv2.drawContours(over, _contours(alpha > 1.0 / 512.0), -1, (255, 0, 255), 1)  # ramp edge

    full = _row([("bald (bg)", bald), ("teacher (fg)", transfer), ("transfer", comp),
                 ("contours", over), ("alpha", heat)])

    x0, y0, x1, y1 = _bbox(m_edit, pad=24, shape=m_edit.shape)
    scale = zoom_h / max(1, y1 - y0)

    def _crop(img):
        c = img[y0:y1, x0:x1]
        return cv2.resize(c, (max(1, int((x1 - x0) * scale)), zoom_h),
                          interpolation=cv2.INTER_NEAREST)

    zoom = _row([("bald zoom", _crop(bald)), ("transfer zoom", _crop(comp)),
                 ("contours zoom", _crop(over))])

    width = max(full.shape[1], zoom.shape[1])

    def _pad(row):
        if row.shape[1] == width:
            return row
        return np.concatenate(
            [row, np.zeros((row.shape[0], width - row.shape[1], 3), np.uint8)], axis=1,
        )

    return np.concatenate([_pad(full), _pad(zoom)], axis=0)


# ============================================================
# Driver
# ============================================================
_EPILOGUE = """
recommended testing order
-------------------------
  --blend-dilate-size stays at its default 15 (the locked base); every step tunes core (--c) and
  feather (--f). Add -i N to pick synth/samples/instanceN.
  0. SANITY: is the colour match helping or hurting on this clip?
       python tune_transfer.py --no-video --c 0 --f 0 --color-match none
       python tune_transfer.py --no-video --c 0 --f 0 --color-match membrane
     compare `tone` and `clamp%`. A large tone with membrane on the bare base band is the failure
     this script exists for: the field is being fitted on the hairline. Step 1 fixes it.
  1. CLEAR THE HAIRLINE: feather 0, grow the band until fuzz%, tone and clamp% settle.
       python tune_transfer.py --no-video --c 0,3,6,9,12 --f 0
     the three columns are one story told three ways, so stop where they stop falling -- not at
     the first row that looks acceptable. tone is the strictest of them: clamp% bottoms out
     early (the measurement stopped saturating) while tone keeps dropping (it is still partly
     hairline, not exposure). Raise --fuzz-band when the driver says solid has outgrown it.
  2. SOFTEN: add a feather WITHOUT giving back the radius step 1 just bought.
       python tune_transfer.py --hold-solid 8 --f 0,3,6,9
     --hold-solid derives the core that keeps `solid` where you put it, so these rows differ
     only in ramp width. It pushes `reach` out as a side effect, which quiets tone further.
     Take the smallest feather that looks right.
  3. FINALISE: eyeball the mp4 + contours of the finalists (cyan should sit a few px outside
     yellow, never on it), then set transfer_video_core_grow_px / transfer_video_feather_px in
     demo.py Config. The tag on each output is the trio, in order.

`fidelity` is the manifest metric, not a knob: transfer.mp4 against the SOURCE clip outside both
hair masks. It should barely move across a sweep -- that is what says a wider band is free. If it
starts climbing, the band has grown far enough to touch pixels neither hairstyle covers.
"""


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, epilog=_EPILOGUE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_root_args(p)
    p.add_argument("--clip", default=None, help="source clip mp4 (default: auto-detect)")
    p.add_argument("--bald", default=None, help="bald video (default: <root>/bald/bald.mp4)")
    p.add_argument("--transfer", default=None,
                   help="transfer teacher (default: <root>/transfer/transfer_raw.mp4)")
    p.add_argument("--transfer-masks", default=None,
                   help="M_edit npz (default: <root>/transfer/transfer.npz, its mask_raw)")
    p.add_argument("--masks", default=None, help="M_raw npz (default: <root>/masks.npz)")
    p.add_argument("--out", default=None, help="output dir (default: <root>/tune_transfer)")
    p.add_argument(
        "--blend-dilate-size",
        dest="dilate",
        default="15",
        help="shared blend_dilate_size sweep (default 15, the locked base)",
    )
    p.add_argument("--c", dest="core", default="0",
                   help="core: transfer_video_core_grow_px, comma list (default 0)")
    p.add_argument("--f", dest="feather", default="0",
                   help="feather: transfer_video_feather_px, comma list (default 0)")
    p.add_argument("--hold-solid", type=int, default=None,
                   help="target solid radius in px; derives --c per feather so solid stays "
                        "put (overrides --c). Use for the feather sweep -- see step 2")
    p.add_argument("--fuzz-band", type=int, default=12,
                   help="px ring outside M_edit that fuzz%% is measured over (default 12); "
                        "raise it when solid outgrows it, and re-run the whole sweep")
    p.add_argument("--color-match", choices=["none", "global", "lowfreq", "membrane"],
                   default="membrane", help="match the transfer to bald.mp4 first (default membrane)")
    p.add_argument("--color-sigma", type=float, default=None,
                   help="px; locality of the colour field (default: from head size)")
    p.add_argument("--fidelity-dilate", type=int, default=5,
                   help="slack around M_raw|M_edit before scoring against the source (default 5)")
    p.add_argument("--frame", type=int, default=-1, help="frame for the still (default: most hair)")
    p.add_argument("--fps", type=float, default=24.0, help="preview fps (default 24)")
    p.add_argument("--no-video", action="store_true", help="write only the PNG stills")
    args = p.parse_args()

    root = resolve_root(args)
    clip = _find_clip(root, args.clip)
    bald_path = Path(args.bald) if args.bald else root / "bald" / "bald.mp4"
    tr_path = Path(args.transfer) if args.transfer else root / "transfer" / "transfer_raw.mp4"
    edit_path = (
        Path(args.transfer_masks) if args.transfer_masks else root / "transfer" / "transfer.npz"
    )
    raw_path = Path(args.masks) if args.masks else root / "masks.npz"
    out_dir = Path(args.out) if args.out else root / "tune_transfer"
    out_dir.mkdir(parents=True, exist_ok=True)

    for path, what in ((bald_path, "bald video"), (tr_path, "transfer teacher"),
                       (edit_path, "M_edit")):
        if not path.exists():
            raise SystemExit(f"{what} not found: {path}  (run --stages transfer first)")

    logger.info("[load] source   = %s", clip.name)
    logger.info("[load] bald     = %s", bald_path.name)
    logger.info("[load] transfer = %s", tr_path.name)
    logger.info("[load] M_edit   = %s", edit_path.name)
    gt = read_video_rgb(clip)
    bald = read_video_rgb(bald_path)
    transfer = read_video_rgb(tr_path)
    t = min(gt.shape[0], bald.shape[0], transfer.shape[0])
    gt, bald, transfer = gt[:t], bald[:t], transfer[:t]
    if bald.shape[1:3] != transfer.shape[1:3]:
        raise SystemExit(f"bald {bald.shape[1:3]} and transfer {transfer.shape[1:3]} differ")

    # mask_raw: the silhouette the stage blends with; "mask" is that grown by input_dilate_px.
    m_edit = load_masks(edit_path, t, 1, True, keys=("mask_raw", "mask"))
    m_raw = load_masks(raw_path, t, 1, True) if raw_path.exists() else np.zeros_like(m_edit)
    if not raw_path.exists():
        logger.warning("[load] %s missing; `fidelity` will over-report where the GT hair was",
                       raw_path.name)
    if m_edit.shape[1:3] != bald.shape[1:3]:
        raise SystemExit(f"M_edit {m_edit.shape[1:3]} and bald {bald.shape[1:3]} differ in size")

    fi = int(np.argmax(m_edit.reshape(t, -1).sum(1))) if args.frame < 0 else int(args.frame)
    logger.info("[still] diagnosing frame %d (of %d)", fi, t)
    logger.info("[colour] match=%s sigma=%s\n", args.color_match, args.color_sigma or "auto")
    logger.info(
        "[columns]\n"
        "  solid   px past M_edit where the composite is still PURE transfer teacher\n"
        "  reach   px past M_edit where alpha reaches 0 (= where the colour match measures)\n"
        "  fuzz%%   share of the hair the teacher drew within %dpx outside M_edit that the\n"
        "          composite replaces with bald skin (cut-out look); '!' = solid >= ring\n"
        "  tone    MEAN signed luma the colour match added inside the hair core, 8-bit\n"
        "          levels; near 0 is right, large + means the hair got brighter\n"
        "  clamp%%  share of the colour-matched region that hit the +-30/255 clamp\n"
        "  fidel   MEAN max_RGB |transfer - source clip| outside dilated M_raw | M_edit, 8-bit\n"
        "          levels: end-to-end background drift; should stay flat across the sweep\n",
        args.fuzz_band,
    )
    logger.info("%-20s %6s %6s %8s %7s %7s %7s  %s",
                "combo(dil/core/fth)", "solid", "reach", "fuzz%", "tone", "clamp%", "fidel",
                "outputs")

    if args.hold_solid is None:
        combos = list(itertools.product(_ints(args.dilate), _ints(args.core), _ints(args.feather)))
    else:
        # For feather>0, solid=dilate//2+core-(feather+1), so core is arithmetic.
        # Worth automating: with feather_inside the ramp is paid for out of solid, so a plain
        # feather sweep silently dismantles the thing the previous step just established.
        combos = [
            (d, max(0, int(args.hold_solid) - d // 2 + f + (1 if f > 0 else 0)), f)
            for d, f in itertools.product(_ints(args.dilate), _ints(args.feather))
        ]
        logger.info("[hold] solid pinned at %dpx; core derived per feather\n", args.hold_solid)

    pad = letterbox_mask(bald)
    rows = []
    for dilate, core, feather in combos:
        stats: Dict[str, float] = {}
        comp = paste_back_video(
            bald, transfer, m_edit, dilate_size=dilate, core_grow_px=core, feather_px=feather,
            color_match=args.color_match, color_sigma=args.color_sigma, stats=stats,
        )
        # Same letterbox hold-out paste_back_video applies internally, so the overlays and the
        # metrics describe the composite that was actually written.
        alpha = np.where(pad, np.float32(0.0),
                         edit_alpha(m_edit, dilate, core, feather))

        reach_px = edit_alpha_reach(dilate, core, feather)
        solid_px = edit_alpha_solid(dilate, core, feather)
        fuzz_dropped_frac = fuzz_dropped(bald, transfer, alpha, m_edit, band_px=args.fuzz_band)
        hair_tone_shift = tone_shift(comp, transfer, alpha, m_edit)
        color_clamp_frac = clamp_frac(stats)
        fidelity_vs_source = transfer_fidelity(
            gt, comp, m_raw, m_edit, dilate_size=args.fidelity_dilate,
        )
        tag = f"d{dilate}_c{core}_f{feather}"

        sheet = contact_sheet(bald[fi], transfer[fi], comp[fi], alpha[fi], m_edit[fi],
                              dilate, core)
        png = out_dir / f"transfer_{tag}.png"
        cv2.imwrite(str(png), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
        outs = png.name
        if not args.no_video:
            mp4 = out_dir / f"transfer_{tag}.mp4"
            if write_video_rgb(comp, mp4, args.fps):
                outs += f" + {mp4.name}"

        saturated = solid_px >= int(args.fuzz_band)
        logger.info("%-20s %5dp %5dp %6.1f%%%s %+7.2f %6.1f%% %6.2f  %s",
                    tag, solid_px, reach_px, 100.0 * fuzz_dropped_frac,
                    "!" if saturated else " ", hair_tone_shift,
                    100.0 * color_clamp_frac, fidelity_vs_source["mean_abs"], outs)
        if saturated:
            logger.warning("  ! solid %dp has outgrown the %dp fuzz ring, so fuzz%% is floored "
                           "by the metric, not by the band -- re-run with --fuzz-band %d",
                           solid_px, args.fuzz_band, 2 * solid_px)
        rows.append((tag, fuzz_dropped_frac, abs(hair_tone_shift), color_clamp_frac,
                     fidelity_vs_source))

    # Rank on the two things this composite can get wrong, fuzz first: a cut-out edge is
    # structural and no colour correction repairs it, while a tone shift is a knob away.
    ranked = sorted(rows, key=lambda r: (round(r[1], 3), round(r[3], 3), round(r[2], 2)))
    best = ranked[0]
    logger.info("\n[done] %d combos -> %s", len(rows), out_dir)
    logger.info("[hint] best: %s (fuzz %.1f%%, |tone| %.2f, clamp %.1f%%)",
                best[0], 100.0 * best[1], best[2], 100.0 * best[3])
    logger.info("[hint] fidelity for that combo: mean_abs %.2f/255, %.2f%% changed, "
                "PSNR %.1fdB over %.1f%% of the frame -- this is the manifest number",
                best[4]["mean_abs"], 100 * best[4]["changed_frac"], best[4]["psnr"],
                100 * best[4]["coverage"])
    logger.info(
        "[hint] set blend_dilate_size / transfer_video_core_grow_px / "
        "transfer_video_feather_px in demo.py Config (or use the matching demo CLI flags)."
    )


if __name__ == "__main__":
    main()
