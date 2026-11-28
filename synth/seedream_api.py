"""
[Seedream 5.0 Pro Edit over the Atlas Cloud HTTP API -- OOD pipeline step D2 (hair transfer)]
Reference: https://www.atlascloud.ai/zh/models/bytedance/seedream-v5.0-pro/edit?tab=api
(submit -> poll the prediction id -> download outputs[0])

Differences from the BFL API that this wrapper hides:
- Auth is a Bearer token (ATLASCLOUD_API_KEY), not an x-key header.
- Submit and poll are two different endpoints, and every field of interest is nested under
  the response's `data` object.
- Local images go in as base64 *data URLs* (data:image/png;base64,...), not raw base64; a plain
  str is passed straight through as an already-hosted URL.
- No seed: the endpoint takes none, so runs are not bit-reproducible. `seed` is accepted for
  interface parity with FluxApiEditor and ignored (warned once).
- size is an enumerated whitelist with a >=1MP floor, so the picture cannot be requested at its
  own size. Asked for a canvas of another shape, the endpoint recomposes the picture to fill it
  (its choice of crop / extend / squeeze), and resampling that back moves the head off the bald
  base -- by tens of px for a 672x576 CelebV core, which was sent to 1024*1024. So Image 1 is
  reflect-padded to the exact aspect of the option needing the least padding, and the result is
  scaled back uniformly and the padding cropped off (_fit_size). Callers pass the content inside
  the letterbox (geom.letterbox_bounds), so a 16:9 or 1:1 core needs no padding at all.
- The API key is read from api.env file.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import time
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import requests
from PIL import Image

logger = logging.getLogger(__name__)

# ============================================================
# Prompts
# ============================================================
# NOTE: WARNING: 任何情况下都不能改动如下的prompt指令 已经经过了测试和验证 不能有任何改动
# The validated hair-transfer instruction:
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

BASE_URL = "https://api.atlascloud.ai/api/v1"
MODEL = "bytedance/seedream-v5.0-pro/edit"

# The endpoint's whitelisted output canvases, "W*H", as listed on the Atlas API page (2026.11).
# Every one is >=1MP, so none matches the clip; see _fit_size. Landscape 16:9 (2048*1152) also
# sits in the cheaper <=2.61MP tier.
_SIZE_OPTIONS: Tuple[str, ...] = (
    "2048*2048", "2368*1776", "1776*2368", "2816*1584", "1584*2816",
    "2496*1664", "1664*2496", "3136*1344", "1024*1024", "1536*1536",
    "1776*1328", "1328*1776", "2048*1152", "1152*2048",
)
# NOTE: atlas cloud网站上进行测试的时候也使用的就是2048*1152 效果稳定

_DONE = {"completed", "succeeded"}
_FAILED = {"failed", "error", "canceled", "cancelled"}


class SeedreamApiEditor:
    """Seedream 5.0 Pro Edit over HTTP: multi-reference hair transfer, one request per keyframe."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = MODEL,
        base_url: str = BASE_URL,
        poll_interval: float = 2.0,         # the docs' example interval
        max_wait: float = 300.0,            # seconds before a request is given up on
        request_timeout: float = 60.0,
        max_retries: int = 4,               # transient HTTP failures only
        output_format: str = "jpeg",        # the edit is re-encoded to jpg downstream anyway
        thinking: str = "enabled",          # deep-thinking prompt optimization: enabled | disabled
        prompt_optimization_mode: str = "standard",     # standard | fast (same billing)
    ):
        key = api_key or os.environ.get("ATLASCLOUD_API_KEY")
        if not key:
            raise ValueError(
                "no Atlas Cloud API key: pass api_key=... or set the ATLASCLOUD_API_KEY "
                "environment variable"
            )
        self._key = key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.poll_interval = float(poll_interval)
        self.max_wait = float(max_wait)
        self.request_timeout = float(request_timeout)
        self.max_retries = int(max_retries)
        self.output_format = output_format
        self.thinking = thinking
        self.prompt_optimization_mode = prompt_optimization_mode
        self.last_request_id: Optional[str] = None
        self._seed_warned = False

    # ---- core ----
    def edit(
        self,
        images: Sequence[Image.Image | np.ndarray | str],
        prompt: str,
        seed: int = 0,
        size: Optional[Tuple[int, int]] = None,      # (height, width) of the CLIP canvas
    ) -> Image.Image:
        """Run one edit. `images` is [image1, image2, ...], mapped to "Image 1/2/..." in order.

        A `str` entry is passed through as a URL; anything else is inlined as a base64 data URL.
        """
        if not images:
            raise ValueError("edit() needs at least the source image")
        if seed and not self._seed_warned:
            logger.warning(
                "[seedream] the edit endpoint takes no seed; results are not reproducible "
                "(seed=%s ignored)", seed,
            )
            self._seed_warned = True

        req_size, pad = _SIZE_OPTIONS[0], (0, 0, 0, 0)
        if size is not None:
            tgt_h, tgt_w = int(size[0]), int(size[1])
            req_size, pad = _fit_size((tgt_h, tgt_w))
        if any(pad):
            first = images[0]
            if isinstance(first, str):
                raise ValueError("Image 1 has to be pixels, not a URL, to be padded to a size option")
            first = np.asarray(first.convert("RGB") if isinstance(first, Image.Image) else first)
            if first.shape[:2] != (tgt_h, tgt_w):
                raise ValueError(f"Image 1 is {first.shape[1]}x{first.shape[0]}, not the "
                                 f"{tgt_w}x{tgt_h} `size` it is padded from")
            top, bottom, left, right = pad
            images = [np.pad(first, ((top, bottom), (left, right), (0, 0)), mode="reflect"),
                      *images[1:]]
            logger.info(
                "[seedream] no option has the %dx%d picture's shape: reflect-padded it to %dx%d "
                "(t%d b%d l%d r%d) for %s, and the padding is cropped off the result",
                tgt_w, tgt_h, tgt_w + left + right, tgt_h + top + bottom,
                top, bottom, left, right, req_size,
            )
        payload: Dict = {
            "model": self.model,
            "prompt": prompt.strip(),
            "images": [_encode(img) for img in images],
            "size": req_size,
            "output_format": self.output_format,
            "thinking": self.thinking,
            "prompt_optimization_mode": self.prompt_optimization_mode,
            "enable_base64_output": False,               # we fetch the returned URL ourselves
        }

        result = self._poll(self._submit(payload))
        outputs = result.get("outputs") or []
        if not outputs:
            raise RuntimeError(f"{self.model} returned no outputs: {result}")
        out = self._download(outputs[0])

        if size is not None:
            # A gap between what came back and what we asked for is unexpected and worth a shout.
            if out.size != _parse_size(req_size):
                logger.warning(
                    "[seedream] requested %s but received %dx%d", req_size, out.width, out.height,
                )
            top, bottom, left, right = pad
            padded = (tgt_w + left + right, tgt_h + top + bottom)
            if out.size != padded:
                out = out.resize(padded, Image.LANCZOS)
            if any(pad):
                out = out.crop((left, top, left + tgt_w, top + tgt_h))
        return out

    # ---- HTTP ----
    @property
    def _headers(self) -> Dict[str, str]:
        return {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"}

    def _submit(self, payload: Dict) -> str:
        """POST the job, return the prediction id to poll."""
        data = _unwrap(self._request("post", f"{self.base_url}/model/generateImage", json=payload))
        pred_id = data.get("id")
        if not pred_id:
            raise RuntimeError(f"{self.model} did not return a prediction id: {data}")
        self.last_request_id = pred_id
        logger.info("[seedream] %s submitted, prediction id %s", self.model, pred_id)
        return str(pred_id)

    def _poll(self, prediction_id: str) -> Dict:
        url = f"{self.base_url}/model/prediction/{prediction_id}"
        deadline = time.monotonic() + self.max_wait
        while True:
            time.sleep(self.poll_interval)
            data = _unwrap(self._request("get", url))
            status = str(data.get("status", "")).lower()
            if status in _DONE:
                return data
            if status in _FAILED:
                raise RuntimeError(
                    f"{self.model} prediction {prediction_id} {status}: "
                    f"{data.get('error') or data}"
                )
            if time.monotonic() > deadline:
                raise TimeoutError(
                    f"{self.model} prediction {prediction_id} still {status!r} after "
                    f"{self.max_wait:.0f}s"
                )

    def _download(self, url: str) -> Image.Image:
        # `outputs[0]` is a short-lived URL, so it is fetched immediately and decoded into memory.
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

    # ---- OOD entry point ----
    def transfer_hair(
        self,
        keyframe: Image.Image | np.ndarray | str,
        reference: Image.Image | np.ndarray | str,
        seed: int = 0,
        size: Optional[Tuple[int, int]] = None,
        prompt: str = PROMPT_HAIR_TRANSFER,
    ) -> Image.Image:
        """Edit stage: bald keyframe (Image 1) + donor reference (Image 2) -> edited keyframe.

        The source is the BALD keyframe: with the subject's own hair already gone the model has
        nothing to blend the donor style with, which is what PROMPT_HAIR_TRANSFER assumes when it
        calls Image 1 "the fixed bald base image".
        """
        return self.edit([keyframe, reference], prompt, seed=seed, size=size)


# ============================================================
# helpers
# ============================================================
def _encode(img: Image.Image | np.ndarray | str) -> str:
    """PIL/ndarray -> base64 PNG data URL; a str is assumed to be a URL and passed through."""
    if isinstance(img, str):
        return img
    pil = img if isinstance(img, Image.Image) else Image.fromarray(np.asarray(img))
    buf = io.BytesIO()
    pil.convert("RGB").save(buf, format="PNG")     # lossless in, no double JPEG generation
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_size(spec: str) -> Tuple[int, int]:
    """'W*H' -> (W, H)."""
    w, h = spec.split("*")
    return int(w), int(h)


def _fit_size(size: Tuple[int, int]) -> Tuple[str, Tuple[int, int, int, int]]:
    """Picture (H, W) -> (whitelist option, padding (t, b, l, r) that gives it the option's aspect).

    Only one side is padded, split evenly, so the picture stays centred. The option needing the
    least padding wins, the cheaper one on a tie; an exact aspect needs none.
    """
    h, w = int(size[0]), int(size[1])

    def padded(spec: str) -> Tuple[int, int]:
        ow, oh = _parse_size(spec)
        if ow * h >= oh * w:                    # the option is wider: pad the width
            return max(w, round(h * ow / oh)), h
        return w, max(h, round(w * oh / ow))

    def key(spec: str) -> Tuple[int, int]:
        pw, ph = padded(spec)
        ow, oh = _parse_size(spec)
        return (pw * ph, ow * oh)

    spec = min(_SIZE_OPTIONS, key=key)
    pw, ph = padded(spec)
    top, left = (ph - h) // 2, (pw - w) // 2
    return spec, (top, ph - h - top, left, pw - w - left)


def _unwrap(resp: Dict) -> Dict:
    """Atlas nests the payload under `data`; fall back to the top level if it ever stops."""
    if isinstance(resp, dict) and isinstance(resp.get("data"), dict):
        return resp["data"]
    return resp


def _backoff(attempt: int, max_retries: int, exc: Exception, log: logging.Logger) -> None:
    if attempt >= max_retries - 1:
        raise RuntimeError(f"giving up after {max_retries} attempts: {exc}") from exc
    delay = 2.0 ** attempt
    log.warning("[seedream] %s; retrying in %.0fs (%d/%d)", exc, delay, attempt + 1, max_retries)
    time.sleep(delay)
