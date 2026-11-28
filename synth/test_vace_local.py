#!/usr/bin/env python3
"""Bald video of one synth/samples/instance* clip on the local Wan2.2-VACE-Fun-A14B (synth/vace.py), timed.

Sends exactly what stage_bald sends -- the generation mask built from masks.npz the same way,
baldframe0.png / baldframe{T-1}.png as the pinned ends, BALD_VIDEO_PROMPT, the clip's own seed,
30 steps, cfg 5, shift 5, UniPC, at fal's 928x544 through the same scaling and encode as the
uploads -- but generates on 2 local GPUs instead of fal.ai (what `demo.py --local` does).
The fal run is left alone: everything goes to <instance>/bald_local/, and manifest.json is not touched.
    ctrl_bald.mp4, masks_bald.mp4   the control videos at the clip's size, as stage_bald keeps them
    bald_raw.mp4                    the VACE result
    bald.mp4                        composited over the source with stage_bald's blend
    compare.mp4                     source / bald_raw / bald, top to bottom
    vs_fal.mp4                      fal's bald/bald_raw.mp4 over this bald_raw.mp4 (if the fal one exists)
    timing.json                     the timer below

Timer sections:
    prepare    read the clip and masks.npz, dilate
    load       start the 2-GPU worker and wait for its ~80 GB of weights (~0 if a worker is already up)
    generate   VaceLocalInpainter.generate: control videos, text/VAE encode, denoise, decode, read back
    compose    paste-back over the source, mp4s
plus the worker's own report: seconds on the clip, s/step (from step 2 on), peak GB per GPU.

Needs base to have run (bald/baldframe0.png + baldframe{T-1}.png). Server only: 2 GPUs of 80 GB,
VideoX-Fun and its multi-GPU packages -- see synth/vace.py for the setup.

Examples (from synth/):
    python test_vace_local.py --i 0                     # the 2 GPUs with the least memory in use
    python test_vace_local.py --i 0 --gpus 3,5
    python test_vace_local.py --i 0 --gpus 3,5 --steps 2    # smoke test of the whole chain
The worker this script starts is stopped when it exits, so every run pays the weight load. To time
several clips against loaded weights, keep one up in another shell; this script then uses it:
    CUDA_VISIBLE_DEVICES=3,5 torchrun --standalone --nproc_per_node=2 vace.py serve \\
        --weights /ssd_data/highspeed/users/Arcus/VACE
    python vace.py stop
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

_CUDA_VISIBLE = os.environ.get("CUDA_VISIBLE_DEVICES")     # read before demo.py pins it to "0"

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import demo                                                                  # noqa: E402
import vace                                                                  # noqa: E402
from geom import (                                                           # noqa: E402
    drop_faint_fragments, drop_hair_specks, edit_alpha_reach, gen_mask_seq, paste_back_video, settle_islands,
)
from utils.io import read_json, write_json_atomic, write_mp4                # noqa: E402
from vace_api import BALD_VIDEO_PROMPT, NEGATIVE_PROMPT, fit_scale           # noqa: E402

# The worker inherits this process's environment, and demo.py's single-GPU default would leave it
# one visible GPU.
if _CUDA_VISIBLE is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)

logger = logging.getLogger("ood.vace.test")

NUM_GPUS = 2
DEFAULT_WEIGHTS = demo.HG_ROOT / "VACE"       # /ssd_data/highspeed/users/Arcus/VACE


def _gen_dilate(cfg: demo.Config) -> int:
    """stage_bald's generation-mask kernel: param.py's gen_dilate_size, else 2 x the composite reach + 1."""
    if cfg.gen_dilate_size is None:
        reach = edit_alpha_reach(cfg.blend_dilate_size, cfg.bald_video_core_grow_px, cfg.bald_video_feather_px)
        return 2 * int(reach) + 1
    k = max(1, int(cfg.gen_dilate_size))
    return k + 1 if k % 2 == 0 else k


def _bring_up(inpainter: vace.VaceLocalInpainter, timeout: float) -> Tuple[bool, Dict]:
    """Start the worker, or attach to a live one on the same queue, and wait until its weights are in.

    generate() would start it by itself, but then the weight load would be timed as part of the clip.
    -> (started here, the worker's heartbeat)
    """
    spec = inpainter._spec
    handle = vace._handle(spec)
    handle.ensure()
    started = handle.proc is not None
    t0 = last = time.perf_counter()
    while True:
        live = vace._live_workers(spec.queue)
        up = [w for w in live if w.get("status") in ("ready", "busy")]
        if up:
            w = up[0]
            if w.get("dry_run"):
                raise SystemExit(f"the worker on {spec.queue} runs --dry-run; `python vace.py stop` it first")
            if not started and Path(str(w.get("weights"))).resolve() != spec.weights:
                logger.warning("[load] the live worker serves %s, not %s", w.get("weights"), spec.weights)
            if w.get("status") == "busy":
                logger.warning("[load] the live worker is busy on %s; this clip queues behind it", w.get("job"))
            return started, w
        if started and handle.proc.poll() is not None:
            raise RuntimeError(
                f"the VACE worker exited with code {handle.proc.returncode} while loading\n"
                f"--- last lines of {handle.log_path} ---\n{handle._tail()}"
            )
        if not started and not live:
            raise RuntimeError(f"the worker on {spec.queue} stopped responding")
        now = time.perf_counter()
        if now - t0 > timeout:
            raise TimeoutError(f"the worker was not ready after {timeout / 60:.0f} min; log: {handle.log_path}")
        if now - last >= 60.0:
            last = now
            logger.info("[load] loading weights, %.0f min so far", (now - t0) / 60.0)
        time.sleep(2.0)


def main() -> None:
    p = argparse.ArgumentParser(
        description="Timed local-VACE bald video for one instance (2 GPUs); see the module docstring.",
    )
    p.add_argument("--i", "-i", "--instance", dest="instance", default=None,
                   help="synth/samples/instance* folder, e.g. 0 or instance0; optional when only one exists")
    p.add_argument("--gpus", default=None,
                   help="the 2 GPUs, e.g. 3,5 (nvidia-smi numbering); default $VACE_GPUS, else "
                        "$CUDA_VISIBLE_DEVICES, else the 2 with the least memory in use")
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS),
                   help=f"Wan2.2-VACE-Fun-A14B folder (default {DEFAULT_WEIGHTS})")
    p.add_argument("--videox-root", default=None,
                   help="VideoX-Fun checkout (default $VIDEOX_FUN_ROOT, else <project>/VideoX-Fun)")
    p.add_argument("--steps", type=int, default=None,
                   help="denoising steps (default Config.vace_steps = 30, as on fal); 2 for a smoke test")
    p.add_argument("--offload-vace-hints", action="store_true",
                   help="keep VACE's hint tensors in host RAM (for OOM; same numbers, slower)")
    p.add_argument("--seed", type=int, default=None,
                   help="default: the clip's own seed, as stage_bald; others give more samples to set fal's against")
    p.add_argument("--out", default=None, help="output folder (default <instance>/bald_local)")
    p.add_argument("--load-timeout", type=float, default=60.0, help="minutes to wait for the weights (default 60)")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(stream=sys.stdout)],
    )
    if args.gpus is not None and len([g for g in args.gpus.split(",") if g.strip()]) != NUM_GPUS:
        raise SystemExit(f"--gpus {args.gpus}: give exactly {NUM_GPUS} GPU ids, e.g. 3,5")

    cfg = demo.Config()
    root = demo._resolve_instance(args.instance).resolve()
    clip = demo.load_clip(root, cfg)
    out_dir = Path(args.out).resolve() if args.out else root / "bald_local"
    out_dir.mkdir(parents=True, exist_ok=True)
    first, last = clip.baldframe(0), clip.baldframe(clip.num_frames - 1)
    for kf in (first, last):
        if not kf.exists():
            raise SystemExit(f"{kf} missing; run `demo.py -i {root.name} --stages base` first")
    steps = int(args.steps or cfg.vace_steps)
    seed = clip.seed_base if args.seed is None else int(args.seed)

    inpainter = vace.VaceLocalInpainter(
        num_inference_steps=steps,
        guidance_scale=cfg.vace_guidance,
        shift=cfg.vace_shift,
        work_size=cfg.vace_work_size,
        pix_fmt=cfg.vace_pix_fmt,
        weights_dir=Path(args.weights),
        videox_root=Path(args.videox_root) if args.videox_root else None,
        gpus=args.gpus,
        num_gpus=NUM_GPUS,
        offload_vace_hints=True if args.offload_vace_hints else None,
    )
    spec = inpainter._spec
    if not vace._live_workers(spec.queue):
        # The worker would find the same gaps, but only after torchrun is up.
        vace._check_worker_env(spec.weights, spec.videox_root, NUM_GPUS)
    logger.info("clip_id=%s  root=%s  out=%s  weights=%s", clip.clip_id, root, out_dir, spec.weights)

    clock = demo.StageClock("bald_local")
    clock.section("prepare")
    frames = clip.read_frames()
    masks = drop_hair_specks(clip.read_masks(), cfg.gen_speck_frac)
    masks = drop_faint_fragments(masks, frames, cfg.gen_fragment_min_contrast)
    gen_dilate = _gen_dilate(cfg)
    if cfg.gen_token_px is not None:
        token_px = float(cfg.gen_token_px)
    else:
        clip_size = (frames.shape[2], frames.shape[1])
        work_w, work_h = cfg.vace_work_size or clip_size
        token_px = 16.0 / (fit_scale(frames, work_w, work_h) if (work_w, work_h) != clip_size else 1.0)
    dilated = gen_mask_seq(masks, gen_dilate, token_px=token_px, max_hole_frac=cfg.gen_fill_hole_frac)
    masks, dilated = settle_islands(masks, dilated, frames, token_px=token_px, min_frames=cfg.gen_island_min_frames)
    T, H, W = frames.shape[:3]
    fal = (read_json(clip.manifest, default={}) or {}).get("bald_video") or {}
    if fal.get("gen_dilate_size") not in (None, gen_dilate):
        logger.warning(
            "[bald_local] fal's bald_raw.mp4 was made with gen_dilate_size %s, this run uses %d (param.py); "
            "vs_fal.mp4 then compares two different masks", fal["gen_dilate_size"], gen_dilate,
        )
    if fal and "gen_fragment_min_contrast" not in fal:
        logger.warning("[bald_local] fal's bald_raw.mp4 predates the current generation mask; "
                       "vs_fal.mp4 compares two different masks")
    logger.info("[bald_local] %d frames %dx%d, gen_dilate_size %d, %d steps, seed %d",
                T, W, H, gen_dilate, steps, seed)

    clock.section("load")
    started, worker = _bring_up(inpainter, timeout=args.load_timeout * 60.0)
    logger.info("[bald_local] worker %s on GPUs %s", "started" if started else "attached", worker.get("gpus"))

    clock.section("generate")
    result = inpainter.generate(
        frames, dilated, work_dir=out_dir, fps=clip.fps,
        first_frame=first, last_frame=last,
        prompt=BALD_VIDEO_PROMPT, negative_prompt=NEGATIVE_PROMPT,
        seed=seed,
    )
    meta = inpainter.last_meta
    teacher = result.frames

    clock.section("compose")
    write_mp4(teacher, out_dir / "bald_raw.mp4", fps=clip.fps)
    bald = paste_back_video(
        frames, teacher, masks,
        dilate_size=cfg.blend_dilate_size,
        core_grow_px=cfg.bald_video_core_grow_px,
        feather_px=cfg.bald_video_feather_px,
        feather_inside=True,
        color_match=cfg.bald_video_color_match,
        color_sigma=cfg.bald_video_color_sigma,
        color_temporal_sigma=cfg.bald_video_color_temporal_sigma,
        color_temporal_band_px=cfg.bald_video_color_temporal_band_px,
    )
    write_mp4(bald, out_dir / "bald.mp4", fps=clip.fps)
    demo._write_grid([[frames], [teacher], [bald]], out_dir / "compare.mp4", clip.fps)
    fal_raw = clip.bald_dir / "bald_raw.mp4"
    vs_fal = False
    if fal_raw.exists():
        fal_frames = clip.read_frames(fal_raw)
        if fal_frames.shape == teacher.shape:
            demo._write_grid([[fal_frames], [teacher]], out_dir / "vs_fal.mp4", clip.fps)
            vs_fal = True
        else:
            logger.warning("[bald_local] %s is %s, this run %s; no vs_fal.mp4", fal_raw, fal_frames.shape, teacher.shape)
    clock.finish()

    sections = dict(clock.sections)
    total = sum(sections.values())
    worker_s = float(meta.get("seconds") or 0.0)
    per_step: Optional[float] = meta.get("sec_per_step")
    peaks = [float(g) for g in meta.get("peak_gb", [])]
    write_json_atomic({
        "instance": root.name,
        "clip_id": clip.clip_id,
        "frames": T, "width": W, "height": H,
        "work_size": result.work_size, "work_scale": result.work_scale,
        "steps": steps, "gen_dilate_size": gen_dilate,
        "gen_token_px": round(token_px, 2), "gen_fill_hole_frac": float(cfg.gen_fill_hole_frac),
        "gen_speck_frac": float(cfg.gen_speck_frac), "gen_fragment_min_contrast": float(cfg.gen_fragment_min_contrast),
        "gen_island_min_frames": int(cfg.gen_island_min_frames), "seed": result.seed,
        "worker": "started" if started else "attached",
        "gpus": worker.get("gpus"),
        "weights": str(spec.weights),
        "sections_s": {k: round(v, 1) for k, v in sections.items()},
        "total_s": round(total, 1),
        "worker_clip_s": round(worker_s, 1),
        "sec_per_step": None if per_step is None else round(float(per_step), 2),
        "peak_gb_per_gpu": [round(g, 1) for g in peaks],
        "request_id": result.request_id,
        "input_checks": result.checks,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }, out_dir / "timing.json")

    logger.info("[timer] prepare  %8.1fs", sections.get("prepare", 0.0))
    logger.info("[timer] load     %8.1fs   (%s)", sections.get("load", 0.0),
                "weights loaded by this run" if started else "worker was already up")
    logger.info("[timer] generate %8.1fs   (worker %.1fs on the clip, %s s/step x %d steps, peak %s GB per GPU)",
                sections.get("generate", 0.0), worker_s,
                f"{per_step:.1f}" if per_step else "?", steps, "/".join(f"{g:.0f}" for g in peaks) or "?")
    logger.info("[timer] compose  %8.1fs", sections.get("compose", 0.0))
    logger.info("[timer] total    %8.1fs = %.1f min; with the weights already loaded: %.1f min",
                total, total / 60.0, (total - sections.get("load", 0.0)) / 60.0)
    logger.info("[bald_local] wrote bald_raw.mp4 + bald.mp4 + compare.mp4%s + timing.json in %s",
                " + vs_fal.mp4" if vs_fal else "", out_dir)


if __name__ == "__main__":
    main()
