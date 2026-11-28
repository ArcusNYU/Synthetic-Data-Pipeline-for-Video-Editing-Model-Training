"""WAN2.2-VACE-Fun-A14B inpainting over the fal.ai queue -- the bald video (OOD step E).

Upstream: https://fal.ai/models/fal-ai/wan-22-vace-fun-a14b/inpainting/api

VACE is conditioned on a CONTROL video, not on a video plus a mask: every pixel it is meant to
invent is flattened to mid grey first, and the mask video only marks where. The two therefore
have to agree exactly, which is why both are built here from one (frames, masks) pair rather
than assembled by the caller:

    ctrl.mp4    the clip with the hair region flattened to grey 127   [uploaded as video_url]
    masks.mp4   the dilated hair masks, white = regenerate            [uploaded as mask_video_url]

Both are encoded losslessly (crf 0), full range, and WITHOUT chroma subsampling. 
WARNING: Measured on a 127 plateau, a default crf-18 yuv420p encode comes back off by 16 inside the plateau 
and 31 at its edge -- a level the model no longer reads as "regenerate here", with a soft dirty boundary 
around it -- while these settings round-trip exactly. See write_mp4 for the numbers and `check`, which
re-measures them per run rather than assuming.
NOTE: if the endpoint ever rejects yuv444p (High 4:4:4 Predictive), `pix_fmt="yuv420p"` is the
fallback, and it costs the accuracy above.

Geometry: the endpoint renders at its own frame size, not the upload's -- at 580p a 960x576 clip
comes back 928x544. Left to itself it scales the upload to cover that frame and centre-crops the
overflow with its own rounding, and resizing the result back per axis then stretched the teacher
vertically by about 2%. So `generate` does that step itself: ctrl, mask and pinned stills go up
already at `work_size`, scaled once about the centre (cropping letterbox bars only, never
picture; see `fit_scale`), the endpoint has nothing left to resize, and the returned frames come
back through the exact inverse. The ctrl / mask videos kept next to the outputs stay at the clip's
own size, for the manual audit and the combo videos.
"""

# NOTE: `generate` blocks on one clip at a time (submit -> poll -> download, all inside
# fal_client.subscribe). The batching/async plan that keeps the worker warm across clips lives as
# a TODO on stage_bald in demo.py, where the clip loop that would drive it is.

from __future__ import annotations

import io
import logging
import os
import shutil
import sys
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
from PIL import Image

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent
for _p in (str(PROJECT_ROOT), str(_HERE)):         # sibling modules + utils stay importable
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.io import read_rgb_video, write_mp4                          # noqa: E402

logger = logging.getLogger("ood.vace")

MODEL = "fal-ai/wan-22-vace-fun-a14b/inpainting"

# VACE's convention for "this region is yours to fill". Mid grey specifically: it is the
# neutral point of the latent space the model was trained to treat as absent content, so it
# biases neither bright nor dark and leaves no ghost of the hair it replaced.
GRAY = 127

# NOTE: bald video prompt先锁定为当前版本 不进行改动
# 2026.11 唯一改动: "soft shading following the curve of the skull" 换成整块头皮同一肤色、与额头/鬓角过渡无色差边界;
# NEGATIVE_PROMPT 末尾加了 "washed-out scalp, patchy skin tone" 两项; 其余逐字未动
BALD_VIDEO_PROMPT = """
A realistic video of a person with a completely bald head. Smooth bare scalp with
natural skin texture and pores, skin tone matching the face and neck, one even tone
across the whole scalp blending into the forehead and temples with no visible color
boundary, highlights consistent with the existing light
direction. A clean crisp contour where the scalp meets the background, and the
background around and behind the head is unobstructed and continuous. The scalp
looks identical in every frame, stable and flicker-free.
"""

NEGATIVE_PROMPT = """
hair, scalp hair, hairstyle, hairline, receding hairline, bangs, fringe, hair strands,
flyaway hair, stubble, buzz cut, shaved sides, wig, toupee, hat, cap, headband, headwear,
letterboxing, borders, black bars, overexposed, blurred details, subtitles, style, artwork,
painting, picture, overall gray, worst quality, low quality, JPEG compression residue,
ugly, incomplete, deformed, disfigured, poorly drawn faces, washed-out scalp, patchy skin tone
"""


def duration_frame_count(num_frames: int, fps: float) -> int:
    """The frame count the endpoint reads off an upload: int(duration * fps), duration to 6 decimals.

    Measured: a 197-frame upload at 24fps (8.208333s -> 196.99999) came back with 196 frames.
    At 24fps every count that leaves 2 when divided by 3 loses a frame this way; 145 does not.
    """
    return int(round(int(num_frames) / float(fps), 6) * float(fps))


def fit_scale(frames: np.ndarray, width: int, height: int) -> float:
    """Clip canvas -> working frame scale, uniform about the centre.

    As large as still fills the working frame, so the teacher loses as little resolution as it
    can, but capped so that whatever falls outside it is letterbox bar and never picture: a
    960x576 canvas with 18px bars goes to 928x544 at 0.967, losing ~7 bar rows top and bottom;
    one without bars at 0.944, with black columns padded in left and right. The crop is
    symmetric about the centre, so the thinner bar of each pair is the one that limits it.
    """
    from geom import letterbox_bounds

    H, W = frames.shape[1:3]
    top, bottom, left, right = letterbox_bounds(frames)
    return min(
        max(width / W, height / H),
        height / (H - 2 * min(top, bottom)),
        width / (W - 2 * min(left, right)),
    )


def centre_scale(
    frames: np.ndarray, scale: float, height: int, width: int, replicate: bool = False,
) -> np.ndarray:
    """[T,h,w(,3)] -> [T,height,width(,3)]: one uniform scale, centre onto centre.

    Where the scaled frames do not reach, the result is black, or with `replicate` repeats their
    outermost row / column.
    """
    import cv2

    src = np.asarray(frames)
    h, w = src.shape[1:3]
    m = np.float32([
        [scale, 0, (width - 1) / 2 - scale * (w - 1) / 2],
        [0, scale, (height - 1) / 2 - scale * (h - 1) / 2],
    ])
    border = cv2.BORDER_REPLICATE if replicate else cv2.BORDER_CONSTANT
    return np.stack([
        cv2.warpAffine(f, m, (width, height), flags=cv2.INTER_CUBIC, borderMode=border)
        for f in src
    ])


def _scale_still(path: Path, scale: float, width: int, height: int, canvas: Tuple[int, int],
                 out: Path) -> Path:
    """A pinned still -> `out`, through the same centre scale as the video it is pinned into."""
    still = np.asarray(Image.open(path).convert("RGB"))
    if still.shape[1::-1] != canvas:
        raise ValueError(
            f"{Path(path).name} is {still.shape[1]}x{still.shape[0]}, not the clip's "
            f"{canvas[0]}x{canvas[1]}; a pinned frame has to share the video's pixel grid"
        )
    Image.fromarray(centre_scale(still[None], scale, height, width)[0]).save(out)
    return out


@dataclass
class VaceResult:
    """One generation: the frames, plus everything needed to reproduce or debug it."""
    frames: np.ndarray                          # [T,H,W,3] uint8 RGB, source resolution
    request_id: Optional[str] = None
    seed: Optional[int] = None                  # the seed the service reports using
    video_url: Optional[str] = None
    inputs: Dict[str, str] = field(default_factory=dict)    # local path of every upload
    checks: Dict[str, float] = field(default_factory=dict)  # see VaceApiInpainter.check
    frames_type: str = "video"                  # "zip" (exact frames) | "video" (re-decoded)
    conformed: bool = False                     # True if the endpoint resized what it was sent
    work_size: Optional[Tuple[int, int]] = None # (W, H) the uploads were scaled to
    work_scale: float = 1.0                     # clip canvas -> work_size, about the centre
    returned_size: Optional[Tuple[int, int]] = None  # (W, H) the endpoint rendered at
    fps: Optional[float] = None                 # the returned video's own rate, for the fps check
    # TODO: 在后期检测发现fps=24回授稳定之后 去除该项


class VaceApiInpainter:
    """WAN2.2-VACE-Fun inpainting over fal.ai: one request per clip.

    Mirrors FluxApiEditor / SeedreamApiEditor -- construct once, call `generate`, read
    `last_request_id` for the manifest.
    """

    CTRL_NAME = "ctrl_bald.mp4"
    MASK_NAME = "masks_bald.mp4"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = MODEL,
        num_inference_steps: int = 30,
        guidance_scale: float = 5.0,
        shift: float = 5.0,
        sampler: str = "unipc",                 # unipc | dpm++ | euler
        # regular over none: upstream calls the speed-up "very slightly affect output".
        acceleration: str = "regular",          # none | low | regular
        video_quality: str = "maximum",         # low | medium | high | maximum
        video_write_mode: str = "balanced",     # fast | balanced | small
        # Pinned rather than "auto", which picks the tier from the upload's size. The two go
        # together: work_size is the frame this tier renders a 960x576 clip at, and sending it
        # that frame leaves the endpoint nothing to resize. None uploads the clip as it is.
        resolution: str = "580p",
        work_size: Optional[Tuple[int, int]] = (928, 544),
        aspect_ratio: str = "auto",
        return_frames_zip: bool = True,         # exact frames
        pix_fmt: str = "yuv444p",               # on control videos only; see the module docstring
        download_timeout: float = 300.0,
        client_timeout: float = 3600.0,         # a 145-frame A14B job is minutes, not seconds
        dry_run: bool = False,                  # generate() writes the control videos and stops
    ):
        self.dry_run = bool(dry_run)
        self._fal = self._client = None
        if not self.dry_run:
            key = api_key or os.environ.get("FAL_API_KEY") or os.environ.get("FAL_KEY")
            if not key:
                raise ValueError(
                    "no fal.ai API key: pass api_key=... or set FAL_API_KEY (OOD/api.env) / FAL_KEY"
                )
            import fal_client                   # imported here so the module stays importable

            # fal_client's module-level helpers read $FAL_KEY; an explicit client keeps the key
            # out of the environment of everything else running in this process.
            self._fal = fal_client
            self._client = fal_client.SyncClient(key=key, default_timeout=client_timeout)
        self.model = model
        self.num_inference_steps = int(num_inference_steps)
        self.guidance_scale = float(guidance_scale)
        self.shift = float(shift)
        self.sampler = sampler
        self.acceleration = acceleration
        self.video_quality = video_quality
        self.video_write_mode = video_write_mode
        self.resolution = resolution
        self.work_size = tuple(work_size) if work_size else None
        self.aspect_ratio = aspect_ratio
        self.return_frames_zip = bool(return_frames_zip)
        self.pix_fmt = pix_fmt
        self.download_timeout = float(download_timeout)
        self.client_timeout = float(client_timeout)
        self.last_request_id: Optional[str] = None

    # ---- input construction ----
    @staticmethod
    def build_control(
        frames: np.ndarray,                     # [T,H,W,3] uint8 RGB
        masks: np.ndarray,                      # [T,H,W], nonzero = regenerate
    ) -> Tuple[np.ndarray, np.ndarray]:
        """(frames, masks) -> (ctrl, mask_video), both uint8 [T,H,W,3].

        ctrl flattens the masked region to GRAY; mask_video is the same mask as white-on-black
        RGB, because the endpoint takes a video and not an array. The two have to agree pixel for
        pixel, which is the whole reason they are built together here rather than by the caller.
        NOTE: Operations related to the anchor and tail frames are handled by the caller.
        """
        frames = np.ascontiguousarray(frames, dtype=np.uint8)
        m = (np.asarray(masks) > 0)
        if m.shape != frames.shape[:3]:
            raise ValueError(f"mask shape {m.shape} != frames {frames.shape[:3]}")

        ctrl = np.where(m[..., None], np.uint8(GRAY), frames)
        mask_video = np.repeat((m * np.uint8(255))[..., None], 3, axis=-1)
        return ctrl, mask_video

    def write_inputs(
        self,
        work_dir: Path,
        frames: np.ndarray,
        masks: np.ndarray,
        fps: int,
    ) -> Dict[str, Path]:
        """Write ctrl.mp4 + masks.mp4 and return {name: path}. Both get uploaded, both are kept."""
        work_dir = Path(work_dir)
        ctrl, mask_video = self.build_control(frames, masks)
        paths = {"ctrl": work_dir / self.CTRL_NAME, "mask": work_dir / self.MASK_NAME}
        for key, arr in (("ctrl", ctrl), ("mask", mask_video)):
            write_mp4(arr, paths[key], fps=fps, crf=0, full_range=True, pix_fmt=self.pix_fmt)
        return paths

    # TODO: 在测试阶段检查稳定之后注释该函数以及对应的返回项 或者仅注释返回项 因为其实一旦超过范围则会触发告警
    @staticmethod
    def check(
        ctrl_path: Path,
        mask_path: Path,
        masks: np.ndarray,
        num_frames: int,
        gray_tol: int = 2,
    ) -> Dict[str, float]:
        """Decode the two uploads back and measure what the round trip did to them.

        Two numbers, each catching a different silent failure a lossy encode would introduce:
          gray_drift    worst |value - 127| inside the masked region. Nonzero means the encode
                        moved the level the model reads as "regenerate here", and a drifted level
                        is a weaker instruction.
          mask_soft     share of mask pixels that came back neither black nor white. Anything
                        much above 0 means the edge went soft, i.e. the mask no longer says
                        exactly where the boundary is.
        Re-measured per run rather than trusted once, so every clip's manifest in a batch carries
        proof its control signal survived the encode.
        """
        ctrl_back = read_rgb_video(ctrl_path, num_frames)
        mask_back = read_rgb_video(mask_path, num_frames)
        m = (np.asarray(masks) > 0)
        inside = ctrl_back[m] if m.any() else np.empty((0, 3), np.uint8)
        gray = mask_back[..., 0]
        soft = ((gray > 8) & (gray < 247))

        out = {
            "gray_drift": float(np.abs(inside.astype(np.int16) - GRAY).max()) if inside.size else 0.0,
            "mask_soft": float(soft.mean()),
        }
        log = logger.warning if (
            out["gray_drift"] > gray_tol or out["mask_soft"] > 0.01
        ) else logger.info
        log(
            "[vace] uploads decode back to: grey %d+-%.0f inside the mask, %.3f%% of mask "
            "pixels neither 0 nor 255",
            GRAY, out["gray_drift"], 100 * out["mask_soft"],
        )
        return out

    # ---- the call ----
    def generate(
        self,
        frames: np.ndarray,                     # [T,H,W,3] uint8 RGB, the source clip
        masks: np.ndarray,                      # [T,H,W], already dilated by the caller
        work_dir: Path,
        fps: int = 24,
        first_frame: Optional[Path] = None,     # baldframe0.png, sent as first_frame_url
        last_frame: Optional[Path] = None,      # baldframe{T-1}.png, sent as last_frame_url
        ref_images: Optional[List[Path]] = None,# optional: frontal_keyframe.png
        prompt: str = BALD_VIDEO_PROMPT,
        negative_prompt: str = NEGATIVE_PROMPT,
        seed: Optional[int] = None,
        with_logs: bool = True,
    ) -> Optional[VaceResult]:
        """One clip -> one bald video, returned as [T,H,W,3] uint8 at the source resolution.

        The bald stills are handed over as first_frame / last_frame; the endpoint pins those
        frames from them, so they are not painted into the control video here. Everything pixel-
        aligned goes up at `work_size` (see the module docstring); ref_images are references, not
        frames, and go up as they are.

        A dry run returns None once the control videos are written; nothing is uploaded.
        """
        frames = np.asarray(frames)
        T, H, W = frames.shape[:3]
        counted = duration_frame_count(T, fps)
        if counted != T:
            raise ValueError(
                f"{T} frames at {fps}fps would come back as {counted}: the endpoint counts frames "
                f"from the rounded duration (see duration_frame_count); add or drop a frame first"
            )

        paths = self.write_inputs(work_dir, frames, masks, fps=fps)
        if self.dry_run:
            logger.info(
                "[vace] dry run: wrote %s + %s (%d frames) in %s; VACE not called",
                paths["ctrl"].name, paths["mask"].name, T, Path(work_dir).name,
            )
            return None
        work_w, work_h = self.work_size or (W, H)
        scale = fit_scale(frames, work_w, work_h) if (work_w, work_h) != (W, H) else 1.0
        stills = {"first_frame_url": first_frame, "last_frame_url": last_frame}
        stills = {key: Path(p) for key, p in stills.items() if p is not None}
        scratch = Path(tempfile.mkdtemp(prefix="vace_"))
        try:
            if (work_w, work_h) != (W, H):
                logger.info(
                    "[vace] sending %dx%d: the %dx%d clip scaled by %.4f about the centre",
                    work_w, work_h, W, H, scale,
                )
                sent_masks = centre_scale(
                    (np.asarray(masks) > 0).astype(np.float32), scale, work_h, work_w,
                ) >= 0.5
                sent = self.write_inputs(
                    scratch, centre_scale(frames, scale, work_h, work_w), sent_masks, fps=fps,
                )
                stills = {
                    key: _scale_still(p, scale, work_w, work_h, (W, H), scratch / f"{key}.png")
                    for key, p in stills.items()
                }
            else:
                sent, sent_masks = paths, masks
            checks = self.check(sent["ctrl"], sent["mask"], sent_masks, T) # TODO: to be removed after testing

            uploads = {"video_url": sent["ctrl"], "mask_video_url": sent["mask"], **stills}
            logger.info("[vace] uploading %d inputs", len(uploads) + len(ref_images or []))
            args: Dict[str, object] = {
                key: self._client.upload_file(path) for key, path in uploads.items()
            }
            if ref_images:
                args["ref_image_urls"] = [self._client.upload_file(Path(p)) for p in ref_images]
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

        # mask_image_url is deliberately absent: it is the salient-tracking fallback for callers
        # without a mask sequence, and the endpoint ignores it once mask_video_url is set.
        args.update({
            "prompt": prompt.strip(),
            "negative_prompt": negative_prompt.strip(),
            # The clip's own length and rate, so the result stays frame-aligned with the source.
            # num_frames / frames_per_second are the values these two fall back to.
            "match_input_num_frames": True,
            "num_frames": T,
            "match_input_frames_per_second": True,# 24fps
            "frames_per_second": int(fps),        # 24
            "resolution": self.resolution,        # 580p
            "aspect_ratio": self.aspect_ratio,    # auto
            "num_inference_steps": self.num_inference_steps,
            "guidance_scale": self.guidance_scale,
            "sampler": self.sampler,
            "shift": self.shift,
            "enable_safety_checker": False,
            "enable_prompt_expansion": False,    # the prompt is frozen; expansion would unfreeze it
            "preprocess": False,                 # the control video IS our preprocessing
            "acceleration": self.acceleration,   # regular
            "video_quality": self.video_quality, # maximum
            "video_write_mode": self.video_write_mode, # balanced
            # Every temporal trick off: interpolated or downsampled frames would break the
            # 1:1 correspondence with the source that the composite depends on.
            "num_interpolated_frames": 0,
            "temporal_downsample_factor": 0,
            "enable_auto_downsample": False,
            "sync_mode": False,
            "return_frames_zip": self.return_frames_zip,
        })
        if seed is not None: # seed is generated from clip id
            args["seed"] = int(seed)

        def on_enqueue(request_id: str) -> None:
        # display "request_id" in the console
            self.last_request_id = request_id
            logger.info("[vace] queued request %s", request_id)

        def on_queue_update(update) -> None:
        # display logs / updates in the console
            if with_logs and isinstance(update, self._fal.InProgress):
                for entry in update.logs or []:
                    logger.info("[vace] %s", entry.get("message", "").rstrip())

        logger.info(
            "[vace] %s: %d frames @ %dfps, %d steps, cfg %.1f, shift %.1f, seed %s",
            self.model, T, fps, self.num_inference_steps, self.guidance_scale, self.shift, seed,
        )
        result = self._client.subscribe(
            self.model, arguments=args, with_logs=with_logs,
            on_enqueue=on_enqueue, on_queue_update=on_queue_update,
        )

        #TODO: out fps测试稳定之后不再需要报告 正式OOD pipeline中可进行省略
        out, source, out_fps = self._collect(result)  
        returned = (int(out.shape[2]), int(out.shape[1]))
        conformed = returned != (work_w, work_h)
        back = scale
        if conformed:
            # Its own resize, once more uniform about the centre: scale to cover, crop the rest.
            back *= max(returned[0] / work_w, returned[1] / work_h)
            logger.warning(
                "[vace] sent %dx%d but got %dx%d back: the endpoint resized it after all and the "
                "teacher is mapped back assuming it scaled to cover and centre-cropped. Set "
                "work_size to %dx%d for this resolution so it renders what it is sent",
                work_w, work_h, *returned, *returned,
            )
        if returned != (W, H) or back != 1.0:
            out = centre_scale(out, 1.0 / back, H, W, replicate=True)
        if out.shape[0] != T:
            raise RuntimeError(
                f"VACE returned {out.shape[0]} frames for a {T}-frame clip, so it resampled "
                f"temporally; the bald video would no longer align with the source"
            )
        logger.info(
            # "[vace] got %d frames of %dx%d from the %s, seed %s",
            # out.shape[0], out.shape[2], out.shape[1], source, result.get("seed"),
            "[vace] got %d frames of %dx%d at %.3ffps from the %s, seed %s",
            out.shape[0], *returned, out_fps or 0.0, source, result.get("seed"),
        )
        return VaceResult(
            frames=out,
            request_id=self.last_request_id,
            seed=result.get("seed"),
            video_url=(result.get("video") or {}).get("url"),
            inputs={k: str(v) for k, v in paths.items()},
            checks=checks,
            frames_type=source,
            conformed=conformed,
            work_size=(work_w, work_h),
            work_scale=scale,
            returned_size=returned,
            fps=out_fps,
        )

    # ---- output ----
    def _collect(self, result: Dict) -> Tuple[np.ndarray, str, Optional[float]]:
        """Result payload -> ([T,H,W,3] uint8, where the frames came from, the mp4's own fps).

        The zip is preferred: it is the model's own frames, while the mp4 has been through an
        encode whose losses would land in the composite. The mp4 is still fetched either way --
        it is the fallback when the zip is empty, and its container fps is the only place the
        returned rate is reported -- but it goes to a scratch file and is deleted. Keeping it
        would only add a second, independently lossy encode of frames the caller re-encodes
        itself anyway; the teacher each stage actually writes IS the array returned here.
        """
        video_url = (result.get("video") or {}).get("url")
        if not video_url:
            raise RuntimeError(f"no video in the VACE response: {sorted(result)}")

        fd, name = tempfile.mkstemp(prefix="vace_", suffix=".mp4")
        os.close(fd)
        scratch = Path(name)
        try:
            scratch.write_bytes(self._download(video_url))
            # Decoded at its own length rather than through read_rgb_video, whose repeat-last
            # pad would hide a temporal resample -- the one thing `generate` has to reject.
            from decord import VideoReader, cpu
            vr = VideoReader(str(scratch), ctx=cpu(0))
            try:
                out_fps = float(vr.get_avg_fps())
            except Exception:                   # a container without a usable rate: unknown
                out_fps = None

            zip_url = (result.get("frames_zip") or {}).get("url")
            if zip_url:
                frames = self._read_frames_zip(self._download(zip_url))
                if frames is not None:
                    return frames, "zip", out_fps
                logger.warning("[vace] the frames zip held no images; falling back to the mp4")
            return vr.get_batch(list(range(len(vr)))).asnumpy(), "video", out_fps
        finally:
            vr = None                           # release the decoder's handle before unlinking
            try:
                scratch.unlink()
            except OSError as exc:              # never fail a finished generation over a temp file
                logger.warning("[vace] could not remove %s: %s", scratch, exc)

    def _download(self, url: str) -> bytes:
        resp = requests.get(url, timeout=self.download_timeout)
        resp.raise_for_status()
        return resp.content

    @staticmethod
    def _read_frames_zip(blob: bytes) -> Optional[np.ndarray]:
        """Frames zip -> [T,H,W,3] uint8, ordered by filename. None when it holds no images."""
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            names = sorted(
                n for n in zf.namelist()
                if not n.endswith("/") and Path(n).suffix.lower() in (".png", ".jpg", ".jpeg")
            )
            if not names:
                return None
            frames = [
                np.asarray(Image.open(io.BytesIO(zf.read(n))).convert("RGB")) for n in names
            ]
        return np.stack(frames)


def available_models() -> Tuple[str, ...]:
    """VACE task endpoints on fal.ai. Only inpainting is wired up here."""
    return (
        "fal-ai/wan-22-vace-fun-a14b/inpainting",
        "fal-ai/wan-22-vace-fun-a14b/outpainting",
        "fal-ai/wan-vace-14b/inpainting",       # the 2.1-era model, kept as a fallback
    )
