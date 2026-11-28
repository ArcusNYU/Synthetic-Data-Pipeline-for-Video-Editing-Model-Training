"""
[FLUX.2 keyframe editor over the BFL HTTP API -- OOD pipeline steps D1 / D2]
Reference: https://docs.bfl.ai/  (submit -> poll `polling_url` -> download `result.sample`)

API:
    editor = FluxApiEditor(api_key="bfl-...")            # or $BFL_API_KEY
    bald   = editor.remove_hair(keyframe_n, seed=s, size=(576, 960))
    edited = FluxApiEditor(model="flux-2-max").transfer_hair(bald, donor_ref, seed=s + 1)
Notes:
- D1's output is NOT usable on its own: a maskless editor re-encodes the whole canvas, which
  measures ~10/255 mean drift over 20% of the pixels outside the hair. It has to be
  composited back over the source with geom.paste_back_edit, which brings that to ~0.2/255.
- Cost and reproducibility: every call is billed, so callers should treat the result as a
  cached artefact (demo.py only re-requests under --force). `seed` is forwarded, but a hosted
  model is versioned server-side -- pin `model` to a release rather than a "-preview" alias if
  a dataset has to stay reproducible, and record the returned request id.
- Resolution: the endpoint returns its own canvas rather than the requested one. The result is
  resampled onto the clip canvas and a warning is logged if the aspect ratio came back
  different, since a silent stretch would desynchronise the keyframe from the video frames.
- The API key is never written to manifest.json or to the log.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import requests
from PIL import Image

logger = logging.getLogger(__name__)

# ============================================================
# Prompts
# ============================================================
# Last validated prompt before exposure locking. Keep this verbatim as the rollback/A-B fallback.
PROMPT_BALD_FALLBACK = """
Edit this photo so that the person is completely bald.

Remove all of the hair on the head and replace the area it used to cover with realistic bare
scalp: skin whose tone, texture and lighting match the person's own face, following the
natural shape of the skull, with no hairline, no stubble and no remaining strands.

Change nothing else. Keep the person's identity, facial features, expression, face position,
face size, head orientation, eye position and nose position exactly as they are. Do not
rotate, scale, move or redraw the person. Keep the ears, body, clothing, background, lighting
and colours unchanged. Keep the same composition, crop, aspect ratio and canvas as the input.
"""

# Exposure-locked variant. The spatial qualifier is essential: a global relight would improve
# scalp consistency at the cost of the background fidelity that paste-back is meant to preserve.
PROMPT_BALD = """
Edit this photo so that the person is completely bald.

Remove all of the hair on the head and replace the area it used to cover with realistic bare
scalp. Match the person's own face under the same illumination: preserve its skin tone, texture,
exposure, white balance, local contrast, shadow direction and highlight intensity. Follow the
natural shape of the skull, with no hairline, no stubble and no remaining strands. Do not make
the scalp systematically brighter, darker, smoother or glossier than the face.

Change nothing else. Keep the person's identity, facial features, expression, face position,
face size, head orientation, eye position and nose position exactly as they are. Do not rotate,
scale, move or redraw the person. Keep the ears, body, clothing, background, lighting and colours
unchanged. Do not globally brighten, darken, recolor, regrade or relight the image. Restrict every
change to the former hair region and its immediate edge. Keep the same composition, crop, aspect
ratio and canvas as the input.
"""

PROMPT_HAIR_TRANSFER = """
Image 1 is the fixed bald base image. Image 2 provides the hairstyle to transfer.

Place the exact hairstyle from Image 2 onto the person in Image 1. Preserve its defining
design: silhouette, length, hairline, parting, asymmetry, volume, strand direction, curl or
wave pattern, loose wisps, color, and texture. Do not invent, simplify, mirror, symmetrize,
shorten, lengthen, restyle, or recolor the hairstyle.

Adapt only the hairstyle's placement, perspective, and occlusion to fit the existing head
position, head size, head orientation, and viewing angle in Image 1. Transform the hairstyle
to fit Image 1; never move, rotate, resize, reshape, or redraw the face or head.

Keep every non-hair pixel from Image 1 unchanged, including the face, skin, clothing, body,
background, lighting, framing, aspect ratio, and image dimensions.
"""

# Terse variant. Long freeze-lists cost tokens and can themselves dilute the edit, so the two
# are worth A/B-ing per dataset before the prompt is frozen into the real pipeline.
# PROMPT_BALD_SHORT = (
#     "Make this person completely bald. Replace all the hair with bare scalp skin that matches "
#     "their face. Keep everything else in the photo exactly the same."
# )

BASE_URL = "https://api.bfl.ai/v1"
# Terminal states other than success. "Pending" / "Queued" mean keep polling.
_FAILED = {"Error", "Failed", "Request Moderated", "Content Moderated", "Task not found"}


class FluxApiEditor:
    """FLUX.2 over HTTP: maskless hair editing, one billed request per keyframe."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "flux-2-pro",          # pinned; a "-preview" alias tracks the latest
        base_url: str = BASE_URL,
        poll_interval: float = 0.5,         # official example's interval
        max_wait: float = 300.0,            # seconds before a request is given up on
        request_timeout: float = 60.0,
        max_retries: int = 4,               # transient HTTP failures only
        output_format: str = "png",         # lossless: the keyframe is re-encoded downstream
        safety_tolerance: Optional[int] = None,
        prompt_upsampling: bool = False,    # a VLM rewrite loosens exactly our freeze-list
    ):
        key = api_key or os.environ.get("BFL_API_KEY")
        if not key:
            raise ValueError(
                "no BFL API key: pass api_key=... or set the BFL_API_KEY environment variable"
            )
        self._key = key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.poll_interval = float(poll_interval)
        self.max_wait = float(max_wait)
        self.request_timeout = float(request_timeout)
        self.max_retries = int(max_retries)
        self.output_format = output_format
        self.safety_tolerance = safety_tolerance
        self.prompt_upsampling = bool(prompt_upsampling)
        self.last_request_id: Optional[str] = None

    # ---- core ----
    def edit(
        self,
        images: Sequence[Image.Image | np.ndarray | str],
        prompt: str,
        seed: int = 0,
        size: Optional[Tuple[int, int]] = None,      # (height, width) of the output
    ) -> Image.Image:
        """Run one edit. `images` is [source] for D1 and [source, reference] for D2.

        A `str` entry is passed through as a URL; anything else is inlined as base64.
        """
        if not images:
            raise ValueError("edit() needs at least the source image")
        payload: Dict = {
            "prompt": prompt.strip(),
            "seed": int(seed),
            "output_format": self.output_format,
            "prompt_upsampling": self.prompt_upsampling,
        }
        if self.safety_tolerance is not None:
            payload["safety_tolerance"] = int(self.safety_tolerance)
        for i, img in enumerate(images):
            # input_image, input_image_2, input_image_3, ...
            payload[f"input_image{'' if i == 0 else f'_{i + 1}'}"] = _encode(img)

        result = self._poll(self._submit(payload))
        out = self._download(result["sample"])

        if size is not None:
            out_h, out_w = int(size[0]), int(size[1])
            if out.size != (out_w, out_h):
                got, want = out.width / out.height, out_w / out_h
                if abs(got - want) / want > 0.01:
                    logger.warning(
                        "[flux-api] returned %dx%d (aspect %.3f) but the clip canvas is %dx%d "
                        "(aspect %.3f); resampling will stretch the frame",
                        out.width, out.height, got, out_w, out_h, want,
                    )
                out = out.resize((out_w, out_h), Image.LANCZOS)
        return out

    # ---- HTTP ----
    @property
    def _headers(self) -> Dict[str, str]:
        return {"accept": "application/json", "x-key": self._key, "Content-Type": "application/json"}

    def _submit(self, payload: Dict) -> str:
        url = f"{self.base_url}/{self.model}"
        response = self._request("post", url, json=payload)
        if "polling_url" not in response:
            raise RuntimeError(f"{self.model} did not return a polling_url: {response}")
        self.last_request_id = response.get("id")
        logger.info("[flux-api] %s submitted, request id %s", self.model, self.last_request_id)
        return response["polling_url"]

    def _poll(self, polling_url: str) -> Dict:
        deadline = time.monotonic() + self.max_wait
        while True:
            time.sleep(self.poll_interval)
            result = self._request("get", polling_url)
            status = result.get("status")
            if status == "Ready":
                return result["result"]
            if status in _FAILED:
                raise RuntimeError(f"{self.model} request {self.last_request_id} {status}: {result}")
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"{self.model} request {self.last_request_id} still {status!r} after "
                    f"{self.max_wait:.0f}s"
                )

    def _download(self, url: str) -> Image.Image:
        # `sample` is a short-lived signed URL, so it is fetched immediately and decoded into
        # memory rather than stored.
        for attempt in range(self.max_retries):
            try:
                resp = requests.get(url, timeout=self.request_timeout)
                resp.raise_for_status()
                return Image.open(io.BytesIO(resp.content)).convert("RGB")
            except requests.RequestException as exc:
                _backoff(attempt, self.max_retries, exc, logger)
        raise RuntimeError("unreachable")

    def _request(self, method: str, url: str, **kwargs) -> Dict:
        """One JSON call, retrying rate limits and server errors with exponential backoff."""
        for attempt in range(self.max_retries):
            try:
                resp = requests.request(
                    method, url, headers=self._headers, timeout=self.request_timeout, **kwargs,
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    resp.raise_for_status()
                if not resp.ok:
                    # 4xx other than 429 is a bad request or a bad key: retrying cannot help.
                    raise RuntimeError(f"{method.upper()} {url} -> {resp.status_code}: {resp.text}")
                return resp.json()
            except requests.RequestException as exc:
                _backoff(attempt, self.max_retries, exc, logger)
        raise RuntimeError("unreachable")

    # ---- OOD entry points ----
    def remove_hair(
        self,
        keyframe: Image.Image | np.ndarray | str,
        seed: int = 0,
        size: Optional[Tuple[int, int]] = None,
        prompt: str = PROMPT_BALD,
    ) -> Image.Image:
        """Base stage: source keyframe -> bald keyframe."""
        return self.edit([keyframe], prompt, seed=seed, size=size)

    def transfer_hair(
        self,
        keyframe: Image.Image | np.ndarray | str,
        reference: Image.Image | np.ndarray | str,
        seed: int = 0,
        size: Optional[Tuple[int, int]] = None,
        prompt: str = PROMPT_HAIR_TRANSFER,
    ) -> Image.Image:
        """Edit stage: bald keyframe + donor reference -> edited keyframe.

        The source is the BALD keyframe: with the subject's own hair already gone the model has
        nothing to blend the donor style with, which is what PROMPT_HAIR_TRANSFER assumes when it
        calls Image 1 "the fixed bald base image".
        """
        return self.edit([keyframe, reference], prompt, seed=seed, size=size)


# ============================================================
# helpers
# ============================================================
def _encode(img: Image.Image | np.ndarray | str) -> str:
    """PIL/ndarray -> base64 PNG; a str is assumed to already be a URL and passed through."""
    if isinstance(img, str):
        return img
    pil = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
    buf = io.BytesIO()
    pil.convert("RGB").save(buf, format="PNG")     # lossless in, no double JPEG generation
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _backoff(attempt: int, max_retries: int, exc: Exception, log: logging.Logger) -> None:
    if attempt >= max_retries - 1:
        raise RuntimeError(f"giving up after {max_retries} attempts: {exc}") from exc
    delay = 2.0 ** attempt
    log.warning("[flux-api] %s; retrying in %.0fs (%d/%d)", exc, delay, attempt + 1, max_retries)
    time.sleep(delay)


def available_models() -> List[str]:
    """Endpoint names worth trying, cheapest first. [max] is the quality ceiling."""
    return ["flux-2-pro", "flux-2-pro-preview", "flux-2-flex", "flux-2-max", "flux-2-dev"]
