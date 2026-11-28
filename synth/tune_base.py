# -*- coding: utf-8 -*-
"""Offline blend tuner for bald keyframes produced by the `base` stage.

`demo.py --stages base` saves both the raw GPT Image result and its composite in bald/:
    baldframe{idx}_raw.png
    baldframe{idx}.png          idx = 0 and T-1

This script re-composites both ends from the saved raw images, without another API call (the
sources are decoded from the clip, as base does), and writes source/raw/tuned comparisons plus
the pipeline's drift metrics. Paste-back
resets every alpha==0 pixel to the source, so `comp_untouched` is 0 by construction, and only
`raw_untouched` shows whether the editor regraded or shifted the frame.

The blend flags take comma lists and every combination is run, writing
`<label>_d*_c*_f*_tuned.png` and `tune_base_compare_d*_c*_f*.png` per combo. --c / --f (core /
feather) default to param.py; --blend-dilate-size defaults to 15.

Examples:
    python synth/tune_base.py -i 0
    python synth/tune_base.py -i 0 --c 15 --f 18
    python synth/tune_base.py -i 0 --c 5,10,15,20 --f 5,10,15,20
    python synth/tune_base.py --root /path/to/clip
"""
import argparse
import itertools
import logging
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageDraw

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent
for _p in (str(PROJECT_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from demo import Config, _raw_path, load_clip  # noqa: E402
from geom import (  # noqa: E402
    edit_alpha, edit_alpha_reach, edit_alpha_solid, outside_mask_drift, paste_back_edit,
)
from tune_bald import _ints, add_root_args, resolve_root  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("ood.tune_base")

# Must match outside_mask_drift's default `threshold`.
_CHANGED_THR = 12

_GEOMETRY_LEGEND = """\
  solid            px past the hair mask where the composite is still PURE edit
                   (= dilate//2 + core - (feather + 1)); 0 means the ramp reaches the mask itself
  reach            px past the hair mask where alpha reaches 0 (= dilate//2 + core + 1)"""

_METRIC_LEGEND = f"""\
{_GEOMETRY_LEGEND}
[tune-base] metrics are "<mean>/255 (<pct>% >{_CHANGED_THR})" over the scored pixels:
  <mean>/255     MEAN of max_RGB |a - b| per pixel, in 8-bit levels (an average, not a maximum)
  <pct>% >{_CHANGED_THR}     share of scored pixels whose max_RGB |a - b| exceeds {_CHANGED_THR} levels (of 255)
  comp_past_base   composite vs source, outside the RAW hair mask dilated by --blend-dilate-size.
                   Still contains the outer core + inward ramp (alpha > 0), so it grows with
                   core/feather; averaged over the whole frame, so a bad ring is diluted here.
  comp_untouched   composite vs source, additionally excluding alpha > 0. Paste-back copies the
                   source there, so it is 0 by construction; nonzero = composite logic is broken.
  raw_untouched    raw GPT Image vs source on the same pixels as comp_untouched: how much the
                   editor regraded / shifted the scene. Discarded by paste-back, never shipped."""


def log_geometry(prefix: str, tag: str, dilate: int, core: int, feather: int, risk: str) -> None:
    """Log one combo's solid / reach radii; warn when the inward ramp reaches the mask."""
    solid_px = edit_alpha_solid(dilate, core, feather)
    reach_px = edit_alpha_reach(dilate, core, feather, feather_inside=True)
    if solid_px > 0:
        logger.info("[%s] %s: solid %dpx, reach %dpx", prefix, tag, solid_px, reach_px)
    else:
        logger.warning("[%s] %s: solid 0px, reach %dpx -- feather + 1 = %d >= dilate//2 + core "
                       "= %d, so %s", prefix, tag, reach_px, feather + 1, dilate // 2 + core, risk)


def _annotate(image: np.ndarray, text: str) -> np.ndarray:
    canvas = Image.fromarray(np.ascontiguousarray(image)).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, 8 * len(text) + 6, 16], fill=(0, 0, 0))
    draw.text((3, 2), text, fill=(255, 255, 255))
    return np.asarray(canvas)


def _stack(tiles: List[np.ndarray], axis: int, pad: int = 4, bg: int = 32) -> np.ndarray:
    """Stack RGB tiles with a constant gutter, padding the orthogonal dimension."""
    orth = 0 if axis == 1 else 1
    extent = max(tile.shape[orth] for tile in tiles)
    padded = []
    for tile in tiles:
        if tile.shape[orth] < extent:
            widths = [(0, 0), (0, 0), (0, 0)]
            widths[orth] = (0, extent - tile.shape[orth])
            tile = np.pad(tile, widths, constant_values=bg)
        padded.append(tile)
        shape = list(tile.shape)
        shape[axis] = pad
        padded.append(np.full(shape, bg, dtype=np.uint8))
    return np.concatenate(padded[:-1], axis=axis)


def main() -> None:
    cfg = Config()
    parser = argparse.ArgumentParser("Bald-keyframe blend tuner (offline, no API)")
    add_root_args(parser)
    parser.add_argument("--clip-id", default=None)
    parser.add_argument("--out", default=None, help="default: <root>/tune_base")
    parser.add_argument("--blend-dilate-size", default="15",
                        help="kernel size, or comma list to sweep (default 15)")
    parser.add_argument("--c", dest="core_grow_px", default=str(cfg.bald_keyframe_core_grow_px),
                        help="core: px, or comma list to sweep (default: param.py)")
    parser.add_argument("--f", dest="feather_px", default=str(cfg.bald_keyframe_feather_px),
                        help="feather: px, or comma list to sweep (default: param.py)")
    parser.add_argument(
        "--color-match",
        choices=["none", "global", "lowfreq", "membrane"],
        default=cfg.bald_keyframe_color_match,
    )
    parser.add_argument("--color-sigma", type=float, default=cfg.bald_keyframe_color_sigma)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    root = resolve_root(args)
    clip = load_clip(root, cfg, clip_id=args.clip_id)
    out_dir = Path(args.out).expanduser().resolve() if args.out else clip.root / "tune_base"
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = clip.read_frames()
    masks = clip.read_masks()
    loaded: List[Tuple[str, int, np.ndarray, np.ndarray, np.ndarray]] = []
    for idx in (0, clip.num_frames - 1):
        raw_path = _raw_path(clip.baldframe(idx))
        if not raw_path.exists():
            logger.warning(
                "[tune-base] bald/%s is missing; run demo.py --stages base", raw_path.name,
            )
            continue
        raw = np.asarray(Image.open(raw_path).convert("RGB"))
        loaded.append((clip.baldframe(idx).stem, idx, frames[idx], raw, masks[idx]))
    if not loaded:
        raise SystemExit("[tune-base] no raw edits were available")

    combos = list(itertools.product(
        _ints(args.blend_dilate_size), _ints(args.core_grow_px), _ints(args.feather_px),
    ))
    logger.info(_METRIC_LEGEND)
    logger.info("[tune-base] %d combo(s) of dilate/core/feather, colour match %s\n",
                len(combos), args.color_match)

    comparison = None
    for dilate, core, feather in combos:
        tag = f"d{dilate}_c{core}_f{feather}"
        log_geometry("tune-base", tag, dilate, core, feather,
                     "hair the parser missed is blended back over the bald scalp")
        rows: List[np.ndarray] = []
        for label, idx, source, raw, hair_mask in loaded:
            composed = paste_back_edit(
                source,
                raw,
                hair_mask,
                dilate_size=dilate,
                core_grow_px=core,
                feather_px=feather,
                feather_inside=True,
                color_match=args.color_match,
                color_sigma=args.color_sigma,
            )
            alpha = edit_alpha(hair_mask, dilate, core, feather, feather_inside=True)

            comp_past_base = outside_mask_drift(
                source, composed, hair_mask, dilate_size=dilate, threshold=_CHANGED_THR,
            )
            comp_untouched = outside_mask_drift(
                source, composed, hair_mask, dilate_size=dilate, threshold=_CHANGED_THR,
                exclude=alpha > 0,
            )
            raw_untouched = outside_mask_drift(
                source, raw, hair_mask, dilate_size=dilate, threshold=_CHANGED_THR,
                exclude=alpha > 0,
            )
            logger.info(
                "[tune-base] %s %s f%d: comp_past_base %.2f/255 (%.1f%% >%d) | "
                "comp_untouched %.2f/255 (%.1f%% >%d) | raw_untouched %.2f/255 (%.1f%% >%d)",
                tag, label, idx,
                comp_past_base["mean_abs"], 100 * comp_past_base["changed_frac"], _CHANGED_THR,
                comp_untouched["mean_abs"], 100 * comp_untouched["changed_frac"], _CHANGED_THR,
                raw_untouched["mean_abs"], 100 * raw_untouched["changed_frac"], _CHANGED_THR,
            )

            Image.fromarray(composed).save(out_dir / f"{label}_{tag}_tuned.png")
            rows.append(_stack([
                _annotate(source, f"{label} source (f{idx})"),
                _annotate(raw, "raw GPT Image"),
                _annotate(composed, f"tuned base {tag}"),
            ], axis=1))

        comparison = _stack(rows, axis=0)
        comparison_path = out_dir / f"tune_base_compare_{tag}.png"
        Image.fromarray(comparison).save(comparison_path)
        logger.info("[tune-base] %s comparison -> %s", tag, comparison_path)

    if args.show and len(combos) == 1:
        try:
            import matplotlib.pyplot as plt

            plt.imshow(comparison)
            plt.axis("off")
            plt.tight_layout()
            plt.show()
        except Exception as exc:
            logger.info("[tune-base] --show unavailable (%s)", type(exc).__name__)


if __name__ == "__main__":
    main()
