"""
[GPT Image keyframe editor over the OpenAI Image API -- base stage (bald keyframes)]
Reference: https://developers.openai.com/api/docs/guides/image-generation?generate-images-api=image

API:
    editor = GptImageEditor()                            # or api_key=...; else $GPT_API_KEY
    bald   = editor.remove_hair(keyframe_n, size=(576, 960))
    editor.last_request_id, editor.last_usage            # provenance and token usage of that call
Notes:
- Request: size "1920x1152", quality "medium", output_format "png" (lossless).
  background / moderation / partial_images are left at their API defaults.
- Resolution: the API accepts multiples of 16 covering at least 655,360 px, but both sides must be
  multiples of 32 in practice. On the earlier 960x544 clips, canvases with a height of 16 mod 32
  (1104x624, 1440x816, and the 1666x944 that "auto" picks) came back squeezed upwards by 4-7 px
  towards the bottom, while 1920x1088 (twice that canvas) stayed within 0.5 px. The default is now
  1920x1152: exactly twice the 960x576 clip canvas and on the 32 px grid; its drift is not measured
  yet. The source is resized onto the requested canvas before the call and the result back onto the clip
  canvas, so the two resamples cancel. A warning is logged when the result's aspect differs from
  the clip's, because the resample would then stretch the frame.
- The Image API has no seed: `seed` is accepted for interface parity and ignored, so a repeated
  request is not reproducible. Callers should treat the result as a cached artefact.
"""

from __future__ import annotations

import base64
import io
import logging
import os
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# ============================================================
# Prompt
# ============================================================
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

DEFAULT_MODEL = "gpt-image-2.5-flare"


class GptImageEditor:
    """GPT Image over the OpenAI Image API: maskless bald edit, one billed request per keyframe."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        size: str = "1920x1152",            # "auto" or a custom "WIDTHxHEIGHT", 32 px multiples
        quality: str = "medium",            # low | medium | high | xhigh | max | auto
        output_format: str = "png",         # lossless: the keyframe is re-encoded downstream
        timeout: float = 300.0,             # complex edits can take ~2 minutes
        max_retries: int = 4,               # SDK retries 429 / 5xx / connection errors only
    ):
        key = api_key or os.environ.get("GPT_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError(
                "no OpenAI API key: pass api_key=... or set GPT_API_KEY (api.env) / OPENAI_API_KEY"
            )
        from openai import OpenAI

        self._client = OpenAI(api_key=key, timeout=float(timeout), max_retries=int(max_retries))
        self.model = model
        self.size = size
        self.canvas = _parse_size(size)     # (width, height); None for "auto"
        if self.canvas is not None and (self.canvas[0] % 32 or self.canvas[1] % 32):
            logger.warning(
                "[gpt-image] %s is off the 32 px grid; such canvases come back warped by up to 7 px",
                size,
            )
        self.quality = quality
        self.output_format = output_format
        self.last_request_id: Optional[str] = None
        self.last_usage: Optional[Dict] = None

    # ---- core ----
    def edit(
        self,
        image: Image.Image | np.ndarray,
        prompt: str,
        size: Optional[Tuple[int, int]] = None,      # (height, width) of the clip canvas
    ) -> Image.Image:
        """Run one maskless edit and return it on the clip canvas when `size` is given."""
        source = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
        source = source.convert("RGB")
        if self.canvas is not None and source.size != self.canvas:
            source = source.resize(self.canvas, Image.LANCZOS)
        result = self._client.images.edit(
            model=self.model,
            image=("keyframe.png", _png_bytes(source), "image/png"),
            prompt=prompt.strip(),
            size=self.size,
            quality=self.quality,
            output_format=self.output_format,
        )
        self.last_request_id = getattr(result, "_request_id", None)
        usage = getattr(result, "usage", None)
        self.last_usage = usage.to_dict() if usage is not None else None
        tokens = self.last_usage or {}
        logger.info(
            "[gpt-image] %s finished, request id %s, tokens in %s / out %s",
            self.model, self.last_request_id, tokens.get("input_tokens"), tokens.get("output_tokens"),
        )
        out = Image.open(io.BytesIO(base64.b64decode(result.data[0].b64_json))).convert("RGB")
        if self.canvas is not None and out.size != self.canvas:
            logger.warning(
                "[gpt-image] requested %dx%d but received %dx%d",
                *self.canvas, out.width, out.height,
            )

        if size is not None:
            out_h, out_w = int(size[0]), int(size[1])
            if out.size != (out_w, out_h):
                got, want = out.width / out.height, out_w / out_h
                if abs(got - want) / want > 0.01:
                    logger.warning(
                        "[gpt-image] returned %dx%d (aspect %.3f) but the clip canvas is %dx%d "
                        "(aspect %.3f); resampling will stretch the frame",
                        out.width, out.height, got, out_w, out_h, want,
                    )
                out = out.resize((out_w, out_h), Image.LANCZOS)
        return out

    # ---- base-stage entry point ----
    def remove_hair(
        self,
        keyframe: Image.Image | np.ndarray,
        seed: int = 0,                      # unused: the Image API takes no seed
        size: Optional[Tuple[int, int]] = None,
        prompt: str = PROMPT_BALD,
    ) -> Image.Image:
        """Base stage: source keyframe -> bald keyframe."""
        del seed
        return self.edit(keyframe, prompt, size=size)


def _parse_size(size: str) -> Optional[Tuple[int, int]]:
    """'auto' -> None; 'WIDTHxHEIGHT' -> (width, height)."""
    if size == "auto":
        return None
    width, _, height = size.lower().partition("x")
    return int(width), int(height)


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")                     # lossless in, no double JPEG generation
    return buf.getvalue()
