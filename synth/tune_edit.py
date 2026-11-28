# -*- coding: utf-8 -*-
"""Offline blend tuner for donor-hairstyle keyframes produced by the `edit` stage.

bald/baldframe0.png is the source, transfer/editframe_raw.png is the Seedream result, and
transfer/editframe_mask.npz is its Sapiens2 hair mask. A missing mask is parsed once from the
saved raw image, so tuning never repeats a paid image-edit request.

The blend flags take comma lists and every combination is run, writing
`<label>_d*_c*_f*_tuned.png` and `tune_edit_compare_d*_c*_f*.png` per combo. --c / --f (core /
feather) default to param.py; --blend-dilate-size defaults to 15.

Examples:
    python synth/tune_edit.py -i 0
    python synth/tune_edit.py -i 0 --f 18 --color-match membrane
    python synth/tune_edit.py -i 0 --c 10,15,20 --f 5,10,15
    python synth/tune_edit.py --root /path/to/clip
"""
import argparse
import itertools
import logging
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent
for _p in (str(PROJECT_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from demo import Config, _raw_path, load_clip  # noqa: E402
from geom import edit_alpha, outside_mask_drift, paste_back_edit  # noqa: E402
from tune_bald import _ints, add_root_args, resolve_root  # noqa: E402
from tune_base import (  # noqa: E402
    _CHANGED_THR, _GEOMETRY_LEGEND, _annotate, _stack, log_geometry,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("ood.tune_edit")

_METRIC_LEGEND = f"""\
{_GEOMETRY_LEGEND}
[tune-edit] metrics are "<mean>/255 (<pct>% >{_CHANGED_THR})" over the scored pixels:
  <mean>/255     MEAN of max_RGB |a - b| per pixel, in 8-bit levels (an average, not a maximum)
  <pct>% >{_CHANGED_THR}     share of scored pixels whose max_RGB |a - b| exceeds {_CHANGED_THR} levels (of 255)
  comp_past_base   composite vs bald source, outside the Sapiens2 NEW-hair mask dilated by
                   --blend-dilate-size. Still contains the outer core + inward ramp (alpha > 0),
                   so it grows with core/feather; averaged over the whole frame.
  comp_untouched   composite vs bald source, additionally excluding alpha > 0. Paste-back copies
                   the source there, so it is 0 by construction; nonzero = composite logic is broken."""

def _load_mask(mask_path: Path, raw: np.ndarray, cfg: Config) -> np.ndarray:
    """Load the cached edit mask; parse and cache it when it is missing."""
    if mask_path.exists():
        with np.load(mask_path) as data:
            return np.asarray(data["mask"], dtype=np.uint8)

    from utils.parse import SapiensParser

    logger.info("[tune-edit] parsing the missing edited-hair mask %s", mask_path.name)
    parser = SapiensParser(cfg.seg_weight, device=cfg.device, batch_size=cfg.seg_batch)
    parsed = parser.parse_video(raw[None])
    mask = SapiensParser.morphological_close(
        SapiensParser.select(parsed, list(cfg.hair_label_ids)),
        cfg.closing_kernel_size,
        cfg.closing_iterations,
    )[0].astype(np.uint8)
    del parser
    np.savez_compressed(mask_path, mask=mask)
    return mask


def main() -> None:
    cfg = Config()
    parser = argparse.ArgumentParser("Edited-keyframe blend tuner (offline, no image API)")
    add_root_args(parser)
    parser.add_argument("--clip-id", default=None)
    parser.add_argument("--out", default=None, help="default: <root>/tune_edit")
    parser.add_argument("--blend-dilate-size", default="15",
                        help="kernel size, or comma list to sweep (default 15)")
    parser.add_argument("--c", dest="core_grow_px", default=str(cfg.edited_keyframe_core_grow_px),
                        help="core: px, or comma list to sweep (default: param.py)")
    parser.add_argument("--f", dest="feather_px", default=str(cfg.edited_keyframe_feather_px),
                        help="feather: px, or comma list to sweep (default: param.py)")
    parser.add_argument(
        "--color-match",
        choices=["none", "global", "lowfreq", "membrane"],
        default=cfg.edited_keyframe_color_match,
    )
    parser.add_argument("--color-sigma", type=float, default=cfg.edited_keyframe_color_sigma)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    root = resolve_root(args)
    clip = load_clip(root, cfg, clip_id=args.clip_id)
    out_dir = Path(args.out).expanduser().resolve() if args.out else clip.root / "tune_edit"
    out_dir.mkdir(parents=True, exist_ok=True)

    source_path = clip.baldframe(0)
    raw_path = _raw_path(clip.editframe)
    mask_path = clip.editframe.with_name(f"{clip.editframe.stem}_mask.npz")
    if not source_path.exists() or not raw_path.exists():
        raise SystemExit(
            f"[tune-edit] need bald/{source_path.name} and transfer/{raw_path.name}; "
            "run demo.py --stages base,edit first"
        )
    raw = np.asarray(Image.open(raw_path).convert("RGB"))
    loaded: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = [(
        clip.editframe.stem,
        np.asarray(Image.open(source_path).convert("RGB")),
        raw,
        _load_mask(mask_path, raw, cfg),
    )]

    combos = list(itertools.product(
        _ints(args.blend_dilate_size), _ints(args.core_grow_px), _ints(args.feather_px),
    ))
    logger.info(_METRIC_LEGEND)
    logger.info("[tune-edit] %d combo(s) of dilate/core/feather, colour match %s\n",
                len(combos), args.color_match)

    comparison = None
    for dilate, core, feather in combos:
        tag = f"d{dilate}_c{core}_f{feather}"
        log_geometry("tune-edit", tag, dilate, core, feather,
                     "the new hair's soft edge past the parse is faded into the bald skin")
        rows: List[np.ndarray] = []
        for label, source, raw, hair_mask in loaded:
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
            logger.info(
                "[tune-edit] %s %s: comp_past_base %.2f/255 (%.1f%% >%d) | "
                "comp_untouched %.2f/255 (%.1f%% >%d)",
                tag, label,
                comp_past_base["mean_abs"], 100 * comp_past_base["changed_frac"], _CHANGED_THR,
                comp_untouched["mean_abs"], 100 * comp_untouched["changed_frac"], _CHANGED_THR,
            )

            Image.fromarray(composed).save(out_dir / f"{label}_{tag}_tuned.png")
            mask_rgb = np.repeat((hair_mask > 0)[..., None].astype(np.uint8) * 255, 3, axis=2)
            rows.append(_stack([
                _annotate(source, "bald source"),
                _annotate(raw, "raw Seedream"),
                _annotate(mask_rgb, "Sapiens2 hair"),
                _annotate(composed, f"tuned edit {tag}"),
            ], axis=1))

        comparison = _stack(rows, axis=0)
        comparison_path = out_dir / f"tune_edit_compare_{tag}.png"
        Image.fromarray(comparison).save(comparison_path)
        logger.info("[tune-edit] %s comparison -> %s", tag, comparison_path)

    if args.show and len(combos) == 1:
        try:
            import matplotlib.pyplot as plt

            plt.imshow(comparison)
            plt.axis("off")
            plt.tight_layout()
            plt.show()
        except Exception as exc:
            logger.info("[tune-edit] --show unavailable (%s)", type(exc).__name__)


if __name__ == "__main__":
    main()
