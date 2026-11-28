"""Single-clip prototype for the OOD hairstyle-transfer data pipeline.

Each clip lives in its own synth/samples/instance*/ folder (instance0, instance2, ...), which holds
the inputs below and receives every artefact; only api.env stays shared in synth/:
    {clip_id}.mp4   source/GT clip (V_gt)
    masks.npz       source hair masks (M_raw) # 还可以使用OOD/seg.py得到
    geometry.npz    per-frame tracks from the data pipeline; only read, by gate
    ref_hair.jpg    donor hairstyle
    meta.json       clip metadata

Each video stage keeps its stills, masks, control videos and results in its own subfolder:
    bald/       baldframe0.png, baldframe{T-1}.png (+ _raw)                     <- base
                ctrl_bald.mp4, masks_bald.mp4, bald_raw.mp4, bald.mp4, compare.mp4  <- bald
    transfer/   editframe.png (+ _raw.png, _mask.npz)                            <- edit
                ctrl_transfer.mp4, masks_transfer.mp4, transfer_raw.mp4,
                transfer.npz, transfer.mp4, compare.mp4                          <- transfer
manifest.json and the combo outputs stay at the top, next to tune_base/ tune_edit/ tune_bald/
tune_transfer/ from the offline tuners:
    keyframes.jpg        ref_hair | frame 0 + baldframe0 | frame T-1 + baldframe{T-1} | frame 0 + editframe
    bald_blend.mp4       source / ctrl_bald / bald, top to bottom
    train.mp4            transfer.mp4 with its Sapiens2 hair (grown by transfer_fidelity_dilate) in grey
    transfer_blend.mp4   source | bald over train | transfer

The four consecutive composites are:

    GT keyframe -> GPT Image bald raw
        -> blend(GT, M_raw) -> bald keyframe
        -> Seedream edited raw -> Sapiens2 M_edit_keyframe
        -> blend(bald keyframe, M_edit_keyframe) -> edited keyframe

    GT video + gen_mask(M_raw, gen_dilate_size) -> bald VACE raw
        -> blend(GT video, M_raw) -> bald video
        -> transfer VACE raw -> Sapiens2 M_edit_video
        -> blend(bald video, M_edit_video) -> transfer video

All four blends use Config.[blend_dilate_size].
Each keeps a stage-specific [core_grow_px] and [feather_px]:

    kernel_size = blend_dilate_size + 2 * core_grow_px
    boundary    ~= blend_dilate_size // 2 + core_grow_px
    out         = alpha * generated + (1 - alpha) * source

`core_grow_px` and half the dilation size therefore grow the SAME ellipse radius. Feather is
different: it is a distance-field alpha ramp. Every production blend feathers inward, so
alpha is exactly zero outside `boundary` and the source is byte-for-byte untouched there.

###[Principle 1]### -- preserve a solid generated margin:
    feather_cost = 0 if feather_px == 0 else feather_px + 1
    solid_px = max(0, blend_dilate_size//2 + core_grow_px - feather_cost):
    recommend: feather_px < blend_dilate_size//2 + core_grow_px

For a bald blend, solid_px must stay positive. If feather consumes the whole margin, parser-
missed GT strands fall inside the ramp and (1-alpha)*GT brings them back as a dark ring. A wider
feather is not automatically better: it smooths the transition but also mixes more source.
The current defaults keep `solid_px > 0` in every blend. Making the inward feather wider is not
automatically safer: it mixes source/generated pixels across more of the band and can turn a
tone mismatch into a broad translucent halo.

###[Principle 2]### -- keep generator seams outside composite support:
    gen_dilate_size // 2 >= edit_alpha_reach(bald-video blend)

VACE creates its own seam where its generation mask ends. The final blend must reach alpha=0
before that seam so source pixels overwrite it. `gen_dilate_size=None` derives the minimum odd
kernel; an explicit larger value buys seam clearance but makes VACE invent more content.

Membrane colour matching runs BEFORE alpha blending. It measures source/generated log-colour
difference only where alpha==0 (same coordinates, same expected scene), solves a harmonic field
through the alpha>0 hole, and applies that field to generated pixels.
Its boundary must be clear of hair, shadows and translucent strands or those real
content differences will be propagated as if they were exposure error.

Quality terms:
    drift         change outside the base dilated mask, including the blend band
    beyond        drift after excluding alpha>0; the true untouched-background check
    leak          deleted teacher hair that source blending puts back (offline bald tuning)
    ring          error on hair-free transition pixels (offline bald tuning)
    clamp_frac    membrane pixels hitting the colour-correction limit
    fidelity      transfer vs GT outside both original and edited hair silhouettes

Run all stages with `python OOD/demo.py --instance instance0 --stages all` (`-i 0` also works);
add `--force` to rebuild cached outputs.
Hosted APIs generate images/videos, while Sapiens2 parsing needs the configured GPU. `--local`
moves bald and transfer from fal onto 2 GPUs of this server (synth/vace.py), same inputs. When a
future backend accepts multiple keyframes, submit them in frame-index order.

Stage order: gate -> base -> edit -> bald -> transfer -> combo
"""

from __future__ import annotations

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import gc
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent
for _p in (str(PROJECT_ROOT), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

HG_ROOT = Path("/ssd_data/highspeed/users/Arcus")
SAMPLES = _HERE / "samples"     # instance0/, instance1/, ... one clip each

from utils.io import read_json, read_mask_npz, read_rgb_video, write_json_atomic, write_mp4
from utils.utils import gen_seed_from_clip_id

import param    # synth/param.py: the per-clip knobs tuned by hand, see Config

from geom import (
    compose_transfer,
    dilate_mask_seq,
    drop_faint_fragments,
    drop_hair_specks,
    edit_alpha,
    edit_alpha_reach,
    edit_alpha_solid,
    gen_mask_seq,
    gray_masked_video,
    letterbox_bounds,
    letterbox_mask,
    paste_back_video,
    settle_islands,
    transfer_fidelity,
)

logger = logging.getLogger("ood.demo")

STAGES: Tuple[str, ...] = ("gate", "base", "edit", "bald", "transfer", "combo")


class StageClock:
    """Wall-clock timer for one stage and the named sections inside it.

    Call `section("name")` at each subsection boundary; the previous section (if any) is closed
    and logged. `finish()` closes the open section and logs the stage total plus the per-section breakdown.
    """

    def __init__(self, stage: str):
        self.stage = stage
        self.t0 = time.perf_counter()
        self._section: Optional[str] = None
        self._section_t0 = self.t0
        self.sections: Dict[str, float] = {}

    def section(self, name: str) -> None:
        now = time.perf_counter()
        if self._section is not None:
            dt = now - self._section_t0
            self.sections[self._section] = dt
            logger.info("[%s] %s done in %.1fs", self.stage, self._section, dt)
        self._section = name
        self._section_t0 = now

    def finish(self) -> None:
        now = time.perf_counter()
        if self._section is not None:
            dt = now - self._section_t0
            self.sections[self._section] = dt
            logger.info("[%s] %s done in %.1fs", self.stage, self._section, dt)
            self._section = None
        parts = " ".join(f"{k}={v:.1f}s" for k, v in self.sections.items()) or "no sections"
        logger.info("[%s] done in %.1fs (%s)", self.stage, now - self.t0, parts)


# ============================================================
#                        Configuration
# ============================================================
# TODO: Dataset-independent fields move to data/Atelier/config.yaml after prototype tuning.

@dataclass
class Config:
    """Everything config.yaml will own once this graduates into data/Atelier."""
    # ---- weights ----
    weight_dir: Path = PROJECT_ROOT / "weights"
    seg_weight: Path = PROJECT_ROOT / "weights/Sapiens"
    mediapipe_model: Path = PROJECT_ROOT / "weights/MediaPipe/face_landmarker.task"
    vlm_dir: Path = PROJECT_ROOT / "weights/QwenVL"     # Qwen3-VL-8B-Instruct, as in data/{set}.yaml

    # ---- clip geometry (mirrors data/{set}/{set}.yaml) ----
    num_frames: int = 145
    fps: int = 24
    height: int = 576
    width: int = 960

    # ---- gate ----
    # A clip where MediaPipe finds no face in any full frame is retried on a square crop whose
    # side is this many times the longest edge of the Sapiens2 face box over the whole clip.
    gate_crop_scale: float = 1.2
    # Used only when the crop fails too: face_scale_norm is then read off the Sapiens2 face box
    # times this ratio. Face_Neck also spans the neck, so its box runs larger than MediaPipe's
    # landmark box; the ratio measured 0.67-0.91 (median 0.78) over 7 clips.
    gate_mask_scale_ratio: float = 0.78

    # ---- d. hosted keyframe editors ----
    bald_model: str = "gpt-image-2.5-flare"
    bald_size: str = "1920x1152"        # "auto" or "WIDTHxHEIGHT"; sides multiples of 32
    bald_quality: str = "medium"        # rendering effort / cost
    gpt_api_key: Optional[str] = None   # else $GPT_API_KEY; never written to the manifest
    seedream_model: str = "bytedance/seedream-v5.0-pro/edit"
    atlas_api_key: Optional[str] = None  # else $ATLASCLOUD_API_KEY; never written to the manifest

    # Shared by all four composites.
    # This is a kernel SIZE, so its approximate radius is blend_dilate_size // 2.
    # Each operation keeps its own core/feather because their sources and failure modes differ.
    blend_dilate_size: int = 15 # origin: 15
    drift_warn_frac: float = 0.05
    # px the edit stage's Seedream result may have moved against baldframe0 before it is flagged
    # (geom.edit_misalignment). Known-good edits measure 0.2-4.3px; a picture squeezed into a 1:1
    # canvas measures ~40px.
    edit_misalign_warn_px: float = 6.0
    # The pipeline's letters prompt (data/pipe.py VlmFilter.judge_crop), asked of the tight box
    # around the edit's new hair; None turns the check off.
    edit_letters_prompt: Optional[Path] = PROJECT_ROOT / "data/prompt_crop.txt"

    # blend_dilate_size & core_grow_px 联合作用于对于原始GT图像mask的膨胀 
    # 膨胀后mask的边界在项目中定义为boundary 同时定义变量 reach (mask膨胀的范围)
    # reach_px = blend_dilate_size // 2 + core_grow_px + 1(safety margin)
    # membrane算法的作用在于对生成的图像进行颜色校正 使得生成的图像与原始GT图像在mask膨胀区域之外的区域颜色保持一致
    # 最理想的情况下 会在boundary分界线上达到颜色校正的效果 
    # 而feather羽化的作用在于对boundary向内进行羽化处理 使得生成图像与原始GT图像在mask膨胀区域内的边界处过渡更加自然 (例如boundary虽然颜色接近 但是内外的亮度/纹理还是有差异)
    # 羽化对于blend拼接边界线的淡化能够避免模型在自监督训练时由于形状的接近 产生了关于轮廓的shortcut归纳偏置
    # feather需要满足的条件为 solid_px > 0:
    # solid_px = blend_dilate_size // 2 + core_grow_px - (feather_px + 1), 即 feather_px + 1 < blend_dilate_size // 2 + core_grow_px

    # ---- base. bald keyframe: GPT Image raw over the GT keyframe ----
    # bald_keyframe_core_grow_px: int = 
    # bald_keyframe_feather_px: int = 
    bald_keyframe_core_grow_px: int = param.bald_keyframe_core_grow_px
    bald_keyframe_feather_px: int = param.bald_keyframe_feather_px
    bald_keyframe_color_match: str = "membrane"
    bald_keyframe_color_sigma: Optional[float] = None
    # 对于bald keyframe的合成 在 core=10的时候 泄露基本消失

    # ---- edit. hairstyle transfer over the bald keyframe ----
    transfer_backend: str = "seedream"  # "none" | "seedream"
    # edited_keyframe_core_grow_px: int = 5
    # edited_keyframe_feather_px: int = 5
    edited_keyframe_core_grow_px: int = param.edited_keyframe_core_grow_px
    edited_keyframe_feather_px: int = param.edited_keyframe_feather_px
    edited_keyframe_color_match: str = "membrane"
    edited_keyframe_color_sigma: Optional[float] = None

    # ---- e. bald video (VACE inpainting over the fal.ai queue) ----
    vace_steps: int = 30                # upstream default
    vace_guidance: float = 5.0          # upstream default; 4 is worth an A/B once shift is set
    vace_shift: float = 5.0             # upstream recommends different values for 480p vs 720p
    vace_acceleration: str = "regular"  # "none" | "low" | "regular"; "none"/"regular" tested equal
    vace_quality: str = "maximum"       # the output is training data, so never "high"
    vace_ref_image: bool = False        # send a bald still as ref_image too
    vace_model: str = "fal-ai/wan-22-vace-fun-a14b/inpainting"
    # The endpoint renders a 960x576 clip at 928x544 on this tier.
    vace_resolution: str = "580p"
    vace_work_size: Optional[Tuple[int, int]] = (928, 544)
    # NOTE: Control masks need 4:4:4; 4:2:0 softens edges and shifts neutral gray.
    vace_pix_fmt: str = "yuv444p"
    fal_api_key: Optional[str] = None   # else $FAL_API_KEY; never written to the manifest
    # --local: bald / transfer on this server's GPUs (synth/vace.py) with the same inputs and the
    # settings above that the model sees; the fal-only ones (acceleration, quality) do not apply.
    vace_local: bool = False
    vace_gpus: Optional[str] = None     # the local worker's 2 GPUs; else $VACE_GPUS, else the 2 least used

    # VACE generation mask kernel, independent of the base-keyframe blend. None derives the
    # smallest odd kernel whose radius covers the bald-video blend; lowering it puts VACE's own
    # mask-edge seam inside retained alpha support.
    # gen_dilate_size: Optional[int] = 
    gen_dilate_size: Optional[int] = param.gen_dilate_size
    # gen_dilate_size决定了bald_ctrl给进API的视频的mask的膨胀范围 这个范围需要大于bald_video的blend_dilate_size + core_grow_px 
    # 以保证在bald video blending中 gt video的paste back操作能够将API输出产生的VACE接缝线覆盖掉 VACE的接缝线就是由gen_dilate_size决定的
    # 存在硬性约束: gen_dilate_size // 2 >= reach_px = blend_dilate_size // 2 + core_grow_px + 1
    # 在实际调试过程中 最理想的方式是 gen dilate 刚好略大于要求值 所以blend dilate size尽可能小 然后gen dilate size算出来对应的最小值
    # 此时泄露最低 同时对于原视频的保真范围也是最高的
    # NOTE: 在2026.11的测试发现更优策略:
    # 对于 median face scale norm > 0.4的视频 将 Gen_dilate_size继续提升至 35; <0.4: 29

    # NOTE: 在2026.11的测试中暂时未发现VACE生成的bald video中存在VACE seam缝线 所以gen_dilate_size可以调小往回调
    # gen_dilate_size applies to every hair island alike: a smaller kernel for the ones besides the
    # largest left strips narrower than a token wherever they joined it, which VACE renders as
    # flickering streaks (instance34) and white smears (instance1).
    # An island still smaller than one DiT token (16px at VACE's working scale, ~16.5 clip px on
    # fal) is read as picture rather than as a region to fill, so it is grown to cover one.
    # None derives it from vace_work_size; 0 grows nothing.
    gen_token_px: Optional[float] = None
    # Holes the generation mask encloses are filled up to this fraction of the frame's mask.
    gen_fill_hole_frac: float = 0.1
    # Islands under this fraction of the frame's largest are specks, not strands: bald video drops
    # them from both the VACE mask and the composite. instance40's eye specks (parser false
    # positives, grey patches -> white blobs) are 0.02%; instance43's strands behind the ear 0.3-2%.
    gen_speck_frac: float = 1e-3
    # Before dilating, hair fragments (islands besides the largest) whose hair is within this RGB
    # distance of its surroundings are dropped, judged per track over time and whatever their size
    # (geom.drop_faint_fragments): a leak no one sees, where the parser's fragments come and go.
    gen_fragment_min_contrast: float = 15.0
    # After dilating, islands of the generation mask apart from the main region with little hair
    # (under 4 tokens and 5% of the main region's) are dropped if their spot is masked for under
    # this many frames; kept ones are held through the frames they miss (geom.settle_islands).
    gen_island_min_frames: int = 8

    # ---- bald video: VACE teacher over the GT video ----
    # bald_video_core_grow_px: int = 
    # bald_video_feather_px: int = 
    bald_video_core_grow_px: int = param.bald_video_core_grow_px
    bald_video_feather_px: int = param.bald_video_feather_px
    # feather_px 与 dilate size的组合搭配关系 (blend_dilate_size=15):
    # reach_px = 15//2 + core + 1  ->  gen_dilate_size 下限 = 2 * reach_px + 1
    # solid_px = 15//2 + core - (feather + 1) > 0  ->  feather_px <= core + 5
    # bald_video_core_grow_px=15 -> reach 23 -> gen_dilate_size >= 47 (49 留 1px 余量) -> feather_px <= 20
    # bald_video_core_grow_px=20 -> reach 28 -> gen_dilate_size >= 57 (59 留 1px 余量) -> feather_px <= 25
    # feather 向内羽化 不改变 reach: gen_dilate_size 只由 core 决定 feather 只受 solid_px > 0 约束
    bald_video_color_match: str = "membrane"
    bald_video_color_sigma: Optional[float] = None
    # bald video blending 的 feather 如同 baldframe的blending过程 同样越小越好
    # Membrane only. Gaussian sigma in frames over the per-frame colour fields; 0 fits each frame
    # on its own, which flickers. band_px hands the correction back to the per-frame fit within
    # that distance of the blend boundary; 0 smooths everywhere. See geom._membrane_video.
    bald_video_color_temporal_sigma: float = 2.0
    bald_video_color_temporal_band_px: float = 0.0
    # t=2 b=0 去除了 composite 中的明暗闪烁 jitter接近 VACE bald_raw 本身 b>0 并没有更好

    # ---- f. transfer video (VACE inpainting) ----
    # The outer box follows the GT face track but is sized from edited-keyframe hair.
    # The protected face hole is subtracted after the box is filled.
    face_label_ids: Tuple[int, ...] = (3, 2, 24, 25, 26, 27, 28)
    # Face_Neck + glasses + mouth classes; Hair remains editable.
    face_smooth_k: int = 3              # temporal majority on the face mask; 1 disables
    transfer_grow_frac: float = 0.045    # hair mask bbox expansion fraction -> 0.05/0.06
    # Fixed padding on every side of the hairstyle anchor box, added after grow_frac. It pushes
    # VACE's OUTER box seam away from the new hair; it is not a mask dilation or blend radius.
    transfer_safety_px: int = 4
    transfer_box_smooth_k: int = 5
    # Erodes the protected face hole, moving VACE's inner seam onto the face and leaving room
    # for bangs. VACE preserves face geometry well in practice; the observed risk is mainly a
    # brightness/tone mismatch in this newly generated ring.
    # transfer_face_shrink_px: int = 
    transfer_face_shrink_px: int = param.transfer_face_shrink_px
    # 需要 >= transfer video blend 的 reach_px (15//2 + transfer_video_core_grow_px + 1 = 18); 见 transfer_video_* 的备注
    # Copies of frame 0 prepended to the control videos and dropped from the result, so the
    # pinned keyframe's discontinuity lands outside the clip. 0 disables it.
    # 8 rather than 4: 4 frames would absorb the jump, but 145 + 4 = 149 frames come back as 148
    # (fal counts frames from the rounded duration), while 145 + 8 = 153 come back whole.
    # Other clip lengths are rounded up to a safe total; see vace_api2.lead_in_frames.
    transfer_lead_in: int = 8
    # NOTE: 在2026.11的测试中发现 对于 median face scale norm > 0.4的视频 可以尝试将 transfer_face_shrink_px提升至25
    # 原因在于可以更多的使得原始发际线变成mask区域 同时也应该这样给出更多的空间用于生成刘海 并且这样做最后的transfer video更有可能盖过bald video中产生的接缝线

    # ---- f. Sapiens2 re-parse of the transfer video ----
    hair_label_ids: Tuple[int, ...] = (4,)      # Sapiens2 class 4 = Hair
    seg_batch: int = 8
    closing_kernel_size: int = 3
    closing_iterations: int = 1
    temporal_smooth_k: int = 3
    # px the parsed M_edit is grown by (utils.cv.grow_mask) into the model-input mask saved as
    # transfer.npz["mask"]; the data loader never dilates synth masks. Keep equal to
    # data/Build/synth.yaml and infer/infer.yaml seg.input_dilate_px.
    input_dilate_px: int = 5

    # ---- f2. transfer video: VACE transfer over bald.mp4 ----
    # transfer_video_core_grow_px: int = 
    # transfer_video_feather_px: int = 
    transfer_video_core_grow_px: int = param.transfer_video_core_grow_px
    transfer_video_feather_px: int = param.transfer_video_feather_px
    # 与 transfer_face_shrink_px 的搭配关系 (blend_dilate_size=15, 向内羽化, 以 M_edit 为基准):
    # reach_px = 15//2 + core + 1 = 18          M_edit 往外 18px 之后 alpha=0 全部取 bald.mp4
    # solid_px = 15//2 + core - (feather + 1) = 6   M_edit 往外 6px 以内是纯 teacher; 需要 > 0 即 feather_px <= core + 5
    # face_shrink_px 把 VACE 的内接缝放在 GT 脸部边界往里 20px 处 接缝只有落在 reach 之外才会被 bald.mp4 盖掉:
    #   face_shrink_px - (新头发伸进 GT 脸部边界的深度) >= reach_px
    #   头发停在脸部边界上: 20 >= 18 留 2px 余量; 刘海每多伸进脸部 1px 余量少 1px
    #   超过 2px 接缝就进入 blend 带 表现为脸上一圈亮度/色调差; 刘海最深也只能画到接缝 (再往里是保护区)
    # feather 向内画 不改变 reach 所以 face_shrink 只跟 core 绑定: core 每 +1 face_shrink 也要 +1
    # face_shrink 越大 刘海空间和接缝余量越大 但 VACE 重画的脸也越多
    transfer_video_color_match: str = "membrane"
    transfer_video_color_sigma: Optional[float] = None
    # Not a blend parameter. Kernel size of the slack around M_raw | M_edit in the fidelity metric,
    # and of the growth applied to transfer.mp4's own Sapiens2 hair before combo greys it out
    # into train.mp4.
    transfer_fidelity_dilate: int = 10 # FIXME: 在 median < 0.2的情况下 需要调整成5 

    # ---- runtime ----
    device: str = "cuda"


# unified blend manifest for all four composites
def _blend_manifest(
    dilate_size: int,
    core_grow_px: int,
    feather_px: int,
    color_match: str,
    color_sigma: Optional[float],
) -> Dict:
    """Canonical provenance block shared by all four composites."""
    return {
        "blend_dilate_size": int(dilate_size),
        "core_grow_px": int(core_grow_px),
        "feather_px": int(feather_px),
        "feather_inside": True,
        "solid_px": edit_alpha_solid(dilate_size, core_grow_px, feather_px),
        "reach_px": edit_alpha_reach(dilate_size, core_grow_px, feather_px),
        "color_match": color_match,
        "color_sigma": color_sigma,
    }


def _check_resume_blend(previous: Dict, current: Dict, stage: str) -> None:
    """Refuse to describe cached and new artefacts with one incompatible blend spec."""
    old = previous.get("blend")
    if old is not None and old != current:
        raise RuntimeError(
            f"{stage} blend settings changed while cached outputs remain; rerun "
            f"--stages {stage} --force so every artefact has the same provenance"
        )


# ============================================================
#                        Clip context
# ============================================================
@dataclass
class Clip:
    root: Path
    clip_id: str
    meta: Dict
    video: Path
    masks: Path
    ref: Path
    num_frames: int
    fps: int
    height: int
    width: int

    def read_frames(self, path: Optional[Path] = None) -> np.ndarray:
        return read_rgb_video(path or self.video, self.num_frames)

    def read_masks(self) -> np.ndarray:
        return read_mask_npz(self.masks, self.num_frames)

    @property
    def bald_dir(self) -> Path:
        return self.root / "bald"

    @property
    def transfer_dir(self) -> Path:
        return self.root / "transfer"

    def baldframe(self, idx: int) -> Path:
        """bald/baldframe{idx}.png; base writes the two ends the bald video is pinned to."""
        return self.bald_dir / f"baldframe{idx}.png"

    @property
    def editframe(self) -> Path:
        """transfer/editframe.png, the donor style on baldframe0.png; pinned as the transfer's frame 0."""
        return self.transfer_dir / "editframe.png"

    @property
    def manifest(self) -> Path:
        return self.root / "manifest.json"

    @property
    def seed_base(self) -> int:
        """Per-clip deterministic seed, shared with the training-side generators."""
        return gen_seed_from_clip_id(self.clip_id)


def load_clip(root: Path, cfg: Config, clip_id: Optional[str] = None) -> Clip:
    """Resolve the demo material in `root` and reconcile it with meta.json."""
    meta = read_json(root / "meta.json", default={}) or {}
    if clip_id is None:
        clip_id = meta.get("clip_id")
    if clip_id is None:
        # Fall back to the single source mp4 in the folder (excluding our own outputs).
        generated = {
            "bald.mp4", "bald_raw.mp4", "transfer.mp4", "transfer_raw.mp4",
            "masked_transfer.mp4", "masks_raw.mp4",
            # both VACE stages' control videos
            "ctrl_bald.mp4", "masks_bald.mp4", "ctrl_transfer.mp4", "masks_transfer.mp4",
            # combo outputs
            "bald_blend.mp4", "transfer_blend.mp4", "train.mp4",
        }
        cands = [p for p in sorted(root.glob("*.mp4")) if p.name not in generated]
        if len(cands) != 1:
            raise FileNotFoundError(
                f"cannot infer clip_id: expected exactly one source mp4 in {root}, found {len(cands)}"
            )
        clip_id = cands[0].stem

    video = root / f"{clip_id}.mp4"
    if not video.exists():
        raise FileNotFoundError(f"clip video not found: {video}")
    return Clip(
        root=root,
        clip_id=str(clip_id),
        meta=meta,
        video=video,
        masks=root / "masks.npz",
        ref=root / "ref_hair.jpg",
        num_frames=int(meta.get("num_frames", cfg.num_frames)),
        fps=int(meta.get("fps", cfg.fps)),
        height=int(meta.get("height", cfg.height)),
        width=int(meta.get("width", cfg.width)),
    )


# ============================================================
#                        Small helpers
# ============================================================
def _load_env_file(path: Path) -> None:
    """Populate os.environ from a KEY=VALUE file, without clobbering real environment variables.
    """
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def _update_manifest(
    clip: Clip, payload: Dict, remove: Tuple[str, ...] = (),
) -> Dict:
    """Merge into manifest.json -- the provenance record of every generated artefact."""
    man = read_json(clip.manifest, default={}) or {}
    man.setdefault("clip_id", clip.clip_id)
    for key in remove:
        man.pop(key, None)
    man.update(payload)
    man["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_json_atomic(man, clip.manifest)
    return man


# All PNG: every still in this chain is re-read as a model input (bald frame -> hairstyle edit,
# and both -> the videos' pinned frames), and jpeg's chroma subsampling would compound over
# those hops, softening exactly the hairline the mask teacher is asked to trace.
def _raw_path(path: Path) -> Path:
    """The untouched API result kept next to its composite: baldframe0.png -> baldframe0_raw.png."""
    return path.with_name(f"{path.stem}_raw{path.suffix}")


def _free_gpu() -> None:
    """Drop a stage's models before the next one loads its own tens of GB."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _done(path: Path, force: bool, stage: str) -> bool:
    if path.exists() and not force:
        logger.info("[%s] %s already exists; skipping (use --force to redo)", stage, path.name)
        return True
    return False


# ============================================================
# gate. Face scale -- manifest["gate"]
# ============================================================
def _spread(values: np.ndarray) -> Dict[str, float]:
    """median / p90 / max over frames; empty when no frame has a value."""
    v = np.asarray(values, dtype=np.float64)
    if not v.size:
        return {}
    return {
        "median": round(float(np.median(v)), 4),
        "p90": round(float(np.percentile(v, 90)), 4),
        "max": round(float(v.max()), 4),
    }


def _square_crop(
    frames: np.ndarray, box: Tuple[int, int, int, int], scale: float,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Square window centred on a (y0, y1, x0, x1) box, side = its longest edge * scale.

    -> (crops [T,side,side,3], (x, y) of the window's top-left in the frame). The window may
    hang off the frame; that part stays black.
    """
    y0, y1, x0, x1 = box
    T, H, W = frames.shape[:3]
    side = max(1, int(round(max(y1 - y0, x1 - x0) * scale)))
    wx, wy = int(round((x0 + x1 - side) / 2)), int(round((y0 + y1 - side) / 2))
    crops = np.zeros((T, side, side, frames.shape[3]), dtype=frames.dtype)
    sx0, sy0, sx1, sy1 = max(wx, 0), max(wy, 0), min(wx + side, W), min(wy + side, H)
    crops[:, sy0 - wy:sy1 - wy, sx0 - wx:sx1 - wx] = frames[:, sy0:sy1, sx0:sx1]
    return crops, (wx, wy)


def _gate_small_face(
    clip: Clip, cfg: Config, frames: np.ndarray, clock: "StageClock",
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """face_scale_norm for a clip whose full frames gave MediaPipe no face at all.

    The landmarker's face detector sees the whole frame letterboxed to 128x128, so a face below
    roughly 0.13 face_scale_norm is never found, and without a first detection the landmarker
    never starts tracking. Its landmark model crops from the full-resolution frame, so detecting
    on a crop around the face gives the same face_scale_norm once the box is mapped back.

    Only the largest face island of each frame counts: Sapiens2 also labels bare skin on hands
    (even a few shoe pixels) as Face_Neck, which would stretch the box down to the feet and leave
    the face as small in the crop as it was in the frame.

    -> (face_ok [T] bool, face_scale [T], manifest fields)
    """
    from geom import landmark_face_track
    from media import FaceLandmarkTracker
    from utils.cv import largest_component, mask_bbox
    from utils.parse import SapiensParser

    T, H, W = frames.shape[:3]
    clock.section("sapiens_face")
    seg = SapiensParser(cfg.seg_weight, device=cfg.device, batch_size=cfg.seg_batch)
    face = SapiensParser.select(seg.parse_video(frames), list(cfg.face_label_ids))
    del seg
    _free_gpu()
    face = SapiensParser.morphological_close(face, cfg.closing_kernel_size, cfg.closing_iterations)
    face = SapiensParser.smooth(face, k=cfg.face_smooth_k)
    face = np.stack([largest_component(f) for f in face])
    union = mask_bbox(face.any(axis=0))
    if union is None:
        logger.warning("[gate] Sapiens2 found no face in %s either", clip.root.name)
        return np.zeros(T, dtype=bool), np.zeros(T, dtype=np.float32), {"face_source": None}

    clock.section("mediapipe_crop")
    crops, (wx, wy) = _square_crop(frames, union, cfg.gate_crop_scale)
    side = crops.shape[1]
    logger.info(
        "[gate] MediaPipe found no face in the full frames; Sapiens2's face box over the clip is "
        "%dx%d, so retrying on the %dx%d crop at x%d y%d (x%.2f)",
        union[3] - union[2], union[1] - union[0], side, side, wx, wy, cfg.gate_crop_scale,
    )
    with FaceLandmarkTracker(cfg.mediapipe_model) as mesh:
        mp_out = mesh.infer_video(crops, clip.fps)
    info = {"crop_xywh": [wx, wy, side, side]}
    face_ok = mp_out["face_valid"] > 0
    if face_ok.any():
        bbox = mp_out["face_bbox"].copy()
        bbox[:, [0, 2]] = np.clip(bbox[:, [0, 2]] + wx, 0, W)
        bbox[:, [1, 3]] = np.clip(bbox[:, [1, 3]] + wy, 0, H)
        _, face_scale = landmark_face_track(bbox, mp_out["face_valid"], H, W)
        return face_ok, face_scale, {"face_source": "mediapipe_crop", **info}

    logger.warning(
        "[gate] MediaPipe found no face on the crop either; face_scale_norm is Sapiens2's face "
        "box x %.2f instead, a rougher number than MediaPipe's", cfg.gate_mask_scale_ratio,
    )
    face_ok = np.zeros(T, dtype=bool)
    face_scale = np.zeros(T, dtype=np.float32)
    for t in range(T):
        box = mask_bbox(face[t])
        if box is not None:
            face_ok[t] = True
            face_scale[t] = cfg.gate_mask_scale_ratio * np.sqrt(
                (box[1] - box[0]) * (box[3] - box[2]) / (H * W))
    return face_ok, face_scale, {"face_source": "sapiens_mask", **info}


def stage_gate(clip: Clip, cfg: Config, force: bool = False) -> None:
    """How far the clip is zoomed in, for choosing the bald-video radii; kept in manifest["gate"].

    face_scale_norm = sqrt(face box area / frame area), the box spanning all 478 MediaPipe
    landmarks -- the track data/Build/select.py writes into production geometry.npz, so a
    threshold found on these numbers carries over as it is. Hair extent is no measure of this:
    it varies with the hairstyle and with the parse. geometry.npz is only read: demo clips
    mostly lack the face track, so it is recomputed here.

    A face too small for MediaPipe in the full frame is measured on a crop around Sapiens2's face
    box instead (_gate_small_face); manifest["gate"]["face_source"] records which number it is.
    """
    from geom import landmark_face_track
    from media import FaceLandmarkTracker

    clock = StageClock("gate")
    geometry = clip.root / "geometry.npz"
    stored: Dict[str, np.ndarray] = {}
    if geometry.exists():
        with np.load(geometry) as z:
            stored = {k: z[k] for k in z.files}
        logger.info("[gate] geometry.npz holds %s", ", ".join(
            f"{k} {tuple(v.shape)} {v.dtype}" for k, v in stored.items()
        ))

    clock.section("mediapipe")
    frames = clip.read_frames()
    T, H, W = frames.shape[:3]
    with FaceLandmarkTracker(cfg.mediapipe_model) as mesh:
        mp_out = mesh.infer_video(frames, clip.fps)
    face_ok = mp_out["face_valid"] > 0
    _, face_scale = landmark_face_track(mp_out["face_bbox"], mp_out["face_valid"], H, W)
    source: Dict = {"face_source": "mediapipe"}
    if not face_ok.any():
        face_ok, face_scale, source = _gate_small_face(clip, cfg, frames, clock)
    gate = {
        **source,
        "face_valid": round(float(face_ok.mean()), 4),
        "face_scale_norm": _spread(face_scale[face_ok]),
    }

    old = np.asarray(stored.get("face_scale_norm", []), dtype=np.float64).reshape(-1)
    if (old > 0).any() and face_ok.any():
        logger.info(
            "[gate] geometry.npz's own face_scale_norm: median %.3f (recomputed %.3f)",
            float(np.median(old[old > 0])), gate["face_scale_norm"]["median"],
        )
    if gate["face_scale_norm"]:
        s = gate["face_scale_norm"]
        logger.info(
            "[gate] summary %s: face_scale_norm median %.3f p90 %.3f max %.3f (face in %d/%d "
            "frames, from %s) | bald video now gen_dilate_size %s, core %d",
            clip.root.name, s["median"], s["p90"], s["max"], int(face_ok.sum()), T,
            gate["face_source"], cfg.gen_dilate_size, cfg.bald_video_core_grow_px,
        )
    else:
        logger.warning("[gate] no face in any of the %d frames of %s, neither from MediaPipe "
                       "nor from Sapiens2", T, clip.root.name)
    clock.finish()
    _update_manifest(clip, {"gate": gate})


# ============================================================
# d. Base keyframes -- bald/baldframe0.png + bald/baldframe{T-1}.png
# ============================================================
def _blend_baldframe(
    cfg: Config, source: np.ndarray, raw: np.ndarray, hair_mask: np.ndarray,
) -> Tuple[np.ndarray, Dict[str, float], Dict[str, float]]:
    """GPT Image raw -> (bald keyframe, drift, beyond) under the current base blend settings."""
    from geom import outside_mask_drift, paste_back_edit

    bald = paste_back_edit(
        source, raw, hair_mask,
        dilate_size=cfg.blend_dilate_size,
        core_grow_px=cfg.bald_keyframe_core_grow_px,
        feather_px=cfg.bald_keyframe_feather_px,
        feather_inside=True,
        color_match=cfg.bald_keyframe_color_match,
        color_sigma=cfg.bald_keyframe_color_sigma,
    )
    # The editor runs without a mask, so it can quietly regrade or shift the whole
    # frame, and paste-back cannot undo a moved subject. This matters most for the two
    # frames the bald video is pinned to, whose drift spreads across every frame between.
    #
    # `drift` starts outside the shared base dilation, so it still includes the extra
    # core/ramp. `beyond` excludes alpha>0 and is the true untouched-background check.
    alpha = edit_alpha(
        hair_mask,
        cfg.blend_dilate_size,
        cfg.bald_keyframe_core_grow_px,
        cfg.bald_keyframe_feather_px,
        feather_inside=True,
    )
    drift = outside_mask_drift(
        source, bald, hair_mask, dilate_size=cfg.blend_dilate_size,
    )
    beyond = outside_mask_drift(
        source, bald, hair_mask, dilate_size=cfg.blend_dilate_size,
        exclude=alpha > 0,
    )
    return bald, drift, beyond


# TODO: stage edit阶段多线程提交 得到结果 baldframe_first & baldframe_last & editframe
def stage_base(clip: Clip, cfg: Config, force: bool = False) -> None:
    """Bald stills for both ends of the clip -- the frames the bald video is pinned to.

    An end that already has a raw from an earlier run is a contest, decided per end: the new
    edit replaces it only if its drift (changed_frac) is lower. Otherwise the earlier raw stays
    and is re-blended with the current settings, which is also what makes the two drifts
    comparable, and keeps both ends under the one blend this entry records.
    """
    clock = StageClock("base")
    ends = (0, clip.num_frames - 1)
    todo = [idx for idx in ends if force or not clip.baldframe(idx).exists()]

    manifest = read_json(clip.manifest, default={}) or {}
    stored: Dict = dict(manifest.get("base") or {})
    entry: Dict = {} if force else dict(stored)
    if not todo:
        logger.info("[base] baldframes already exist; skipping")
        return

    size = (clip.height, clip.width)
    base = clip.seed_base
    entry["seed"] = base

    # ---- bald keyframes: maskless instruction edit ----
    clock.section("gpt_image")
    from gpt_api import PROMPT_BALD, GptImageEditor

    blend_info = _blend_manifest(
        cfg.blend_dilate_size,
        cfg.bald_keyframe_core_grow_px,
        cfg.bald_keyframe_feather_px,
        cfg.bald_keyframe_color_match,
        cfg.bald_keyframe_color_sigma,
    )
    previous = {} if force else entry
    _check_resume_blend(previous, blend_info, "base")
    if not force and not previous and len(todo) < len(ends):
        raise RuntimeError(
            "cached baldframes have no compatible blend provenance; rerun base "
            "with --force before filling the missing one"
        )

    editor = GptImageEditor(
        api_key=cfg.gpt_api_key, model=cfg.bald_model,
        size=cfg.bald_size, quality=cfg.bald_quality,
    )
    prompt_bald = PROMPT_BALD
    masks = clip.read_masks()
    # Both ends come from the decoder every video stage reads the clip with, so each still is
    # pixel for pixel the frame its video is later pinned to.
    frames = clip.read_frames()
    clip.bald_dir.mkdir(parents=True, exist_ok=True)
    # From `stored`, not `previous`: under --force an end the earlier edit wins keeps that
    # edit's request id and usage.
    request_ids: Dict[str, str] = dict(stored.get("request_ids") or {})
    usages: Dict[str, Dict] = dict(stored.get("usage") or {})
    bald_drifts: Dict[str, Dict[str, float]] = dict(stored.get("drift") or {})
    bald_beyonds: Dict[str, Dict[str, float]] = dict(stored.get("drift_beyond") or {})
    for idx in todo:
        out_path = clip.baldframe(idx)
        raw_path = _raw_path(out_path)
        hair_mask = masks[idx]
        source = frames[idx]
        # Scored before the call, so a raw that cannot be re-blended fails before it is paid for.
        earlier = (
            _blend_baldframe(cfg, source, _read_rgb_image(raw_path), hair_mask)
            if raw_path.exists() else None
        )
        logger.info(
            "[base] frame %d -> %s via %s", idx, out_path.name, cfg.bald_model,
        )

        raw = np.asarray(
            editor.remove_hair(Image.fromarray(source), seed=base, size=size, prompt=prompt_bald)
        )
        bald, drift, beyond = _blend_baldframe(cfg, source, raw, hair_mask)
        if earlier is not None:
            take_new = drift["changed_frac"] < earlier[1]["changed_frac"]
            logger.info(
                "[base] %s: new edit %s drifts %.2f%%, the earlier raw %.2f%% -> keeping the %s",
                out_path.name, editor.last_request_id, 100 * drift["changed_frac"],
                100 * earlier[1]["changed_frac"], "new edit" if take_new else "earlier raw",
            )
            if not take_new:
                bald, drift, beyond = earlier
        else:
            take_new = True
        if take_new:
            if editor.last_request_id is not None:
                request_ids[out_path.name] = editor.last_request_id
            if editor.last_usage is not None:
                usages[out_path.name] = editor.last_usage
            # Persist the untouched maskless edit (pre paste-back) next to the composite as
            # baldframe{idx}_raw.png, so the paste-back knobs can be swept offline with
            # synth/tune_base.py without spending another API call.
            Image.fromarray(raw).save(raw_path)
        Image.fromarray(bald).save(out_path)

        bald_drifts[out_path.name] = drift
        bald_beyonds[out_path.name] = beyond
        log = logger.warning if beyond["changed_frac"] > cfg.drift_warn_frac else logger.info
        log(
            "[base] %s drift outside the hair: mean_abs=%.2f/255, %.1f%% changed "
            "(includes the composite band); past the band: mean_abs=%.2f/255, %.1f%%",
            out_path.name,
            drift["mean_abs"], 100 * drift["changed_frac"],
            beyond["mean_abs"], 100 * beyond["changed_frac"],
        )

    entry.update({
        "model": cfg.bald_model,
        "size": cfg.bald_size,
        "quality": cfg.bald_quality,
        "request_ids": request_ids,
        "usage": usages,
        "blend": blend_info,
        "drift": bald_drifts,
        "drift_beyond": bald_beyonds,
    })

    clock.finish()
    _update_manifest(clip, {"base": entry})


# ============================================================
# e. Edited keyframe -- transfer/editframe.png
# ============================================================
def _hair_letters(cfg: Config, image: np.ndarray, hair_mask: np.ndarray, name: str) -> Optional[bool]:
    """The pipeline's letters check (data/pipe.py VlmFilter.judge_crop) on the TIGHT box around
    `hair_mask` in `image` -> True when text / a watermark / a logo shows there.

    None when the check is off or could not run. A diagnostic only, so it must never cost the
    paid edit. Unlike the pipeline's veto, an answer that does not parse counts as no letters.
    """
    from utils.cv import mask_bbox

    if not cfg.edit_letters_prompt:
        return None
    box = mask_bbox(hair_mask > 0)
    if box is None:
        logger.warning("[edit] letters check skipped: Sapiens2 found no hair in %s", name)
        return None
    y0, y1, x0, x1 = box
    logger.info("[edit] Qwen3-VL letters check of the new hair's %dx%d box in %s",
                x1 - x0, y1 - y0, name)
    vlm = None
    try:
        from data.pipe import VlmFilter

        vlm = VlmFilter(cfg.vlm_dir, prompt_file=os.devnull,
                        prompt_crop_file=cfg.edit_letters_prompt)
        # judge_crop with its parse-failure default flipped: _CROP_DEFAULTS says letters.
        letters = bool(vlm._judge_image(
            np.ascontiguousarray(image[y0:y1, x0:x1]),
            vlm.crop_prompt.format(category="hair"), {"letters": False},
        )["letters"])
    except Exception as exc:
        logger.warning("[edit] letters check failed (%s: %s)", type(exc).__name__, exc)
        letters = None
    del vlm
    _free_gpu()
    if letters:
        logger.warning(
            "[edit] LETTERS: Qwen3-VL sees letters / text / a logo inside the new hair's box "
            "(x%d-%d y%d-%d) in %s", x0, x1, y0, y1, name,
        )
    elif letters is not None:
        logger.info("[edit] no letters inside the new hair's box in %s", name)
    return letters


def stage_edit(clip: Clip, cfg: Config, force: bool = False) -> None:
    """Put the donor hairstyle on bald/baldframe0.png and blend it over that bald base."""
    clock = StageClock("edit")
    if cfg.transfer_backend == "none":
        logger.info("[edit] hairstyle transfer is disabled")
        return
    out_path = clip.editframe
    if _done(out_path, force, "edit"):
        return
    if cfg.transfer_backend != "seedream":
        raise ValueError(
            f"unknown transfer_backend {cfg.transfer_backend!r}; expected 'seedream' or "
            f"'none' ('flux'/'qwen' are archived and no longer wired up)"
        )
    src_path = clip.baldframe(0)
    if not src_path.exists():
        raise RuntimeError(f"{src_path.name} missing; run --stages base first")
    if not clip.ref.exists():
        raise FileNotFoundError(f"donor reference not found: {clip.ref}")

    from seedream_api import PROMPT_HAIR_TRANSFER, SeedreamApiEditor
    from geom import edit_misalignment, letterbox_bounds, outside_mask_drift, paste_back_edit
    from utils.cv import mask_bbox
    from utils.parse import SapiensParser

    blend_info = _blend_manifest(
        cfg.blend_dilate_size,
        cfg.edited_keyframe_core_grow_px,
        cfg.edited_keyframe_feather_px,
        cfg.edited_keyframe_color_match,
        cfg.edited_keyframe_color_sigma,
    )
    base = clip.seed_base

    # Generation chain: frame 0 -> baldframe0 -> editframe.
    # Seedream is maskless, so parse the NEW hair, retain
    # that region, and restore the bald frame everywhere else before VACE sees it.
    clock.section("seedream")
    editor = SeedreamApiEditor(api_key=cfg.atlas_api_key, model=cfg.seedream_model)
    ref_img = Image.open(clip.ref).convert("RGB")
    logger.info(
        "[edit] %s + %s -> %s via %s",
        src_path.name, clip.ref.name, out_path.name, cfg.seedream_model,
    )
    source = np.asarray(Image.open(src_path).convert("RGB"))
    # Seedream hands back a FILLED canvas. Give it a letterboxed frame and it reads the
    # bars as picture, scales the content out to the edges and returns no bars at all,
    # so the head lands a few px off where the clip has it. Nothing shows in the still;
    # it shows as a jump between frame 0 and the rest of the transfer video, since this
    # still is the only frame VACE is pinned to. Crop the bars, edit, put them back.
    top, bottom, left, right = letterbox_bounds(source)
    h, w = source.shape[:2]
    core = source[top:h - bottom, left:w - right]
    # seed is inert on Seedream (no seed param); kept for a uniform editor interface.
    edited = editor.transfer_hair(
        Image.fromarray(core), ref_img, seed=base + 1, size=core.shape[:2],
        prompt=PROMPT_HAIR_TRANSFER,
    )
    raw_canvas = source.copy()
    raw_canvas[top:h - bottom, left:w - right] = np.asarray(edited.convert("RGB"))
    clip.transfer_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(raw_canvas).save(_raw_path(out_path))
    if top or bottom or left or right:
        logger.info(
            "[edit] edited the %dx%d content inside the letterbox (t%d b%d l%d r%d) "
            "and restored the bars", core.shape[1], core.shape[0], top, bottom, left, right,
        )

    clock.section("sapiens")
    logger.info("[edit] Sapiens2 hair parse of %s", _raw_path(out_path).name)
    seg = SapiensParser(cfg.seg_weight, device=cfg.device, batch_size=cfg.seg_batch)
    parsed = seg.parse_video(raw_canvas[None])
    hair_mask = SapiensParser.morphological_close(
        SapiensParser.select(parsed, list(cfg.hair_label_ids)),
        cfg.closing_kernel_size,
        cfg.closing_iterations,
    )[0]
    del seg
    _free_gpu()

    mask_path = out_path.with_name(f"{out_path.stem}_mask.npz")
    np.savez_compressed(mask_path, mask=hair_mask.astype(np.uint8))

    # Seedream redraws the whole frame, so it can also move it, and the drift below cannot see
    # that: it is measured on the composite, which is the source outside the new hair. Matched on
    # the raw instead, over the picture minus the new hair and 25px around it (its strands and
    # shadow). A diagnostic only, so it must never cost the paid edit above.
    keep = np.zeros(hair_mask.shape, dtype=bool)
    keep[top:h - bottom, left:w - right] = True
    keep &= dilate_mask_seq(hair_mask, kernel_size=51) == 0
    try:
        geometry = edit_misalignment(source, raw_canvas, keep, region=mask_bbox(hair_mask > 0))
    except Exception as exc:
        logger.warning("[edit] geometry check failed (%s: %s)", type(exc).__name__, exc)
        geometry = None
    misaligned = None
    if geometry is None:
        logger.warning(
            "[edit] geometry check inconclusive: too little unedited picture matches between "
            "%s and %s", src_path.name, _raw_path(out_path).name,
        )
    else:
        misaligned = geometry["shift_px"] > cfg.edit_misalign_warn_px
        (logger.warning if misaligned else logger.info)(
            "[edit] %s against %s: scale x %.3f y %.3f, the new hair's box moved up to %.1fpx "
            "(%d/%d matches)%s",
            _raw_path(out_path).name, src_path.name, geometry["sx"], geometry["sy"],
            geometry["shift_px"], geometry["inliers"], geometry["matches"],
            f" -- MISALIGNED (> {cfg.edit_misalign_warn_px:g}px): the new hair will not sit on "
            f"the head" if misaligned else "",
        )

    clock.section("vlm")
    letters = _hair_letters(cfg, raw_canvas, hair_mask, _raw_path(out_path).name)

    composed = paste_back_edit(
        source,
        raw_canvas,
        hair_mask,
        dilate_size=cfg.blend_dilate_size,
        core_grow_px=cfg.edited_keyframe_core_grow_px,
        feather_px=cfg.edited_keyframe_feather_px,
        feather_inside=True,
        color_match=cfg.edited_keyframe_color_match,
        color_sigma=cfg.edited_keyframe_color_sigma,
    )
    Image.fromarray(composed).save(out_path)

    alpha = edit_alpha(
        hair_mask,
        cfg.blend_dilate_size,
        cfg.edited_keyframe_core_grow_px,
        cfg.edited_keyframe_feather_px,
        feather_inside=True,
    )
    drift = outside_mask_drift(
        source, composed, hair_mask, dilate_size=cfg.blend_dilate_size,
    )
    beyond = outside_mask_drift(
        source,
        composed,
        hair_mask,
        dilate_size=cfg.blend_dilate_size,
        exclude=alpha > 0,
    )
    log = logger.warning if beyond["changed_frac"] > cfg.drift_warn_frac else logger.info
    log(
        "[edit] %s drift outside the new hair: mean_abs=%.2f/255, %.1f%% changed; "
        "past the blend: mean_abs=%.2f/255, %.1f%%",
        out_path.name,
        drift["mean_abs"],
        100 * drift["changed_frac"],
        beyond["mean_abs"],
        100 * beyond["changed_frac"],
    )

    clock.finish()
    _update_manifest(clip, {"edit": {
        "seed": base,
        "request_id": editor.last_request_id,
        "donor_ref": clip.ref.name,
        "blend": blend_info,
        "drift": drift,
        "drift_beyond": beyond,
        "geometry": geometry,           # geom.edit_misalignment; None = no verdict
        "misaligned": misaligned,
        "letters": letters,             # _hair_letters; None = no verdict
    }})


def _vace_local(cfg: Config, transfer: bool):
    """--local: stage_bald's / stage_transfer's VACE client on this server's GPUs (synth/vace.py).

    Takes the Config fields the fal clients take, minus the fal-only ones.
    """
    from vace import VaceLocalInpainter, VaceLocalTransfer, _least_used_gpus

    if cfg.vace_gpus is None:
        # Chosen here, not left to the worker: it would inherit this process's pinned
        # CUDA_VISIBLE_DEVICES. Kept in cfg so bald and transfer share one worker.
        cfg.vace_gpus = os.environ.get("VACE_GPUS") or _least_used_gpus(2)
    return (VaceLocalTransfer if transfer else VaceLocalInpainter)(
        num_inference_steps=cfg.vace_steps,
        guidance_scale=cfg.vace_guidance,
        shift=cfg.vace_shift,
        work_size=cfg.vace_work_size,
        pix_fmt=cfg.vace_pix_fmt,
        weights_dir=Path(os.environ.get("VACE_WEIGHTS") or HG_ROOT / "VACE"),
        gpus=cfg.vace_gpus,
    )


# ============================================================
# f. Bald video -- bald/bald_raw.mp4 (teacher) + bald/bald.mp4 (V_bald)
# ============================================================
# VACE receives the wider generation mask; the final composite uses the shared blend dilation.
# TODO: 在正式的 ood data pipeline中 需要支持多线程上传并处理得到的bald video
# 并且需要支持 控制总量的 args --nums 传入 这样能够进行小范围批量测试 避免造成付费API浪费
def stage_bald(clip: Clip, cfg: Config, force: bool = False, dry: bool = False) -> None:
    """`dry` stops after writing ctrl_bald.mp4 + masks_bald.mp4: no VACE call, no manifest entry."""
    clock = StageClock("bald")
    out_dir = clip.bald_dir
    out_path = out_dir / "bald.mp4"
    if not dry and _done(out_path, force, "bald"):
        return
    anchor_keyframe = clip.baldframe(0)                      # -> VACE first_frame
    tail_keyframe = clip.baldframe(clip.num_frames - 1)      # -> VACE last_frame
    # Both ends are mandatory: the bald video is pinned to a known scalp at each, or it has room
    # to drift towards the middle where the first frame's conditioning has decayed. The control
    # video does not contain them, so a dry run goes ahead without.
    for kf in (anchor_keyframe, tail_keyframe):
        if not kf.exists() and not dry:
            raise RuntimeError(f"{kf.name} missing; run --stages base first")

    # TODO: max-frame limit for hosted backends will come from data/Atelier/config.yaml
    from vace_api import BALD_VIDEO_PROMPT, NEGATIVE_PROMPT, VaceApiInpainter, fit_scale

    clock.section("prepare")
    frames = clip.read_frames()
    # Without its specks and faint fragments for the composite too, so what is dropped stays ground truth.
    masks = drop_hair_specks(clip.read_masks(), cfg.gen_speck_frac)
    masks = drop_faint_fragments(masks, frames, cfg.gen_fragment_min_contrast)

    # The mask the model is given, as opposed to the tight Sapiens2 seg silhouette. Its edge is where
    # VACE stops repainting and starts copying, so that is where VACE's own seam lands; the
    # composite band below has to end before it. Checked before generating, which is the
    # expensive part, and neither shows up in bald_raw.mp4 -- only in the composite after it.
    blend_info = _blend_manifest(
        cfg.blend_dilate_size,
        cfg.bald_video_core_grow_px,
        cfg.bald_video_feather_px,
        cfg.bald_video_color_match,
        cfg.bald_video_color_sigma,
    )
    band = int(blend_info["reach_px"])
    if cfg.gen_dilate_size is None:
        gen_dilate = 2 * band + 1
        logger.info(
            "[bald] generation mask derived from the composite reach: %dpx -> kernel %d",
            band, gen_dilate,
        )
    else:
        gen_dilate = max(1, int(cfg.gen_dilate_size))
        if gen_dilate % 2 == 0:
            logger.warning(
                "[bald] gen_dilate_size=%d is even; using the centered odd kernel %d",
                gen_dilate, gen_dilate + 1,
            )
            gen_dilate += 1
    if cfg.gen_token_px is not None:
        token_px = float(cfg.gen_token_px)
    else:
        clip_size = (frames.shape[2], frames.shape[1])
        work_w, work_h = cfg.vace_work_size or clip_size
        token_px = 16.0 / (fit_scale(frames, work_w, work_h) if (work_w, work_h) != clip_size else 1.0)
    dilated = gen_mask_seq(masks, gen_dilate, token_px=token_px, max_hole_frac=cfg.gen_fill_hole_frac)
    # The settled hair mask is the composite's too: a dropped island's hair stays ground truth and
    # a held one is replaced in every frame, so the composite blinks no more than VACE's input.
    masks, dilated = settle_islands(masks, dilated, frames, token_px=token_px, min_frames=cfg.gen_island_min_frames)

    painted = gen_dilate // 2
    if band > painted:
        seam_zone = (
            "inside the effectively solid teacher region"
            if painted <= int(blend_info["solid_px"])
            else "inside the inward feather ramp"
        )
        logger.warning(
            "[bald] blend reaches about %dpx but gen_dilate_size=%d repaints only %dpx; "
            "VACE's mask-edge seam lies %s and may survive. Try gen_dilate_size >= %d or "
            "reduce the bald-video core",
            band, gen_dilate, painted, seam_zone, 2 * band + 1,
        )
    keyframe_band = edit_alpha_reach(
        cfg.blend_dilate_size,
        cfg.bald_keyframe_core_grow_px,
        cfg.bald_keyframe_feather_px,
    )
    if keyframe_band > band:
        # Uniformly on every frame, the first included -- base's wider band survives only in
        # baldframe0.png and in what it conditioned the teacher to generate.
        logger.info(
            "[bald] base edits %dpx past the silhouette but this composite keeps only %dpx; "
            "the %dpx in between stays ground truth, strands included",
            keyframe_band, band, keyframe_band - band,
        )

    clock.section("vace")
    if cfg.vace_local and not dry:
        inpainter = _vace_local(cfg, transfer=False)
    else:
        inpainter = VaceApiInpainter(
            api_key=cfg.fal_api_key,
            model=cfg.vace_model,
            num_inference_steps=cfg.vace_steps,
            guidance_scale=cfg.vace_guidance,
            shift=cfg.vace_shift,
            acceleration=cfg.vace_acceleration,
            video_quality=cfg.vace_quality,
            resolution=cfg.vace_resolution,
            work_size=cfg.vace_work_size,
            pix_fmt=cfg.vace_pix_fmt,
            dry_run=dry,
        )
    # The endpoint pins first/last frames directly from the bald stills.
    # ******
    # result = None
    # inpainter.generate(
    result = inpainter.generate(
        frames, dilated, work_dir=out_dir, fps=clip.fps,
        first_frame=anchor_keyframe,
        last_frame=tail_keyframe,
        # A reference image is a competing channel for the same information; the A/B is whether
        # it holds the scalp steady better than first/last frame conditioning, which decays
        # towards the middle of the clip.
        ref_images=[anchor_keyframe] if cfg.vace_ref_image else None,
        prompt=BALD_VIDEO_PROMPT, negative_prompt=NEGATIVE_PROMPT,
        seed=clip.seed_base,
    )
    if dry:
        logger.info(
            "[bald] --dry: %s/ctrl_bald.mp4 + masks_bald.mp4 written with gen_dilate_size %d; "
            "bald.mp4 and the manifest are untouched", out_dir.name, gen_dilate,
        )
        clock.finish()
        return

    teacher = result.frames

    clock.section("compose")
    # The composite is a per-frame blend, so it only holds if the teacher is still on the source
    # timeline. Frame count is already enforced (generate raises otherwise); fps is the other
    # half -- a clip returned at 16fps is the same 145 frames stretched in time, which desyncs the
    # blend. bald_raw.mp4 is then written at the clip's own rate regardless.
    if result.fps is not None and round(result.fps) != clip.fps:
        logger.warning(
            "[bald] VACE returned %.3ffps, not %dfps; the frame count matches so the blend still "
            "aligns, but the service resampled in time -- check acceleration / downsample settings",
            result.fps, clip.fps,
        )
    write_mp4(teacher, out_dir / "bald_raw.mp4", fps=clip.fps)

    # V_bald = M_soft * V_teacher + (1 - M_soft) * V_gt, with the teacher colour-matched to the
    # ground truth first so the band carries no step of its own. The raw teacher is kept next to
    # it so the blend can be judged separately from the generation.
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
    write_mp4(bald, out_path, fps=clip.fps)
    # TODO: 在正式的 ood data pipeline中 需要顺手删除对应的 bald_raw.mp4 防止额外的空间占用
    # 但是在 --debug 模式下 这些中间量需要保存 方便debug以及排查问题
    # TODO TODO FIXME FIXME NOTE NOTE
    _write_grid([[frames], [teacher], [bald]], out_dir / "compare.mp4", clip.fps)

    logger.info("[bald] wrote bald_raw.mp4 + bald.mp4 + compare.mp4 in %s/", out_dir.name)
    clock.finish()
    _update_manifest(clip, {
        "bald_video": {
            # "model": cfg.vace_model,
            # "steps": cfg.vace_steps,
            # "guidance_scale": cfg.vace_guidance,
            # "shift": cfg.vace_shift,
            # "acceleration": cfg.vace_acceleration,
            # "video_quality": cfg.vace_quality,
            # "ctrl_pix_fmt": cfg.vace_pix_fmt,       # default: yuv444p
            "backend": "local" if cfg.vace_local else "fal",
            "request_id": result.request_id,        # local: the worker's job id
            "seed": result.seed,
            "resolution": cfg.vace_resolution,
            "work_size": result.work_size,          # (W, H) the uploads were scaled to
            "work_scale": result.work_scale,        # clip -> work_size, about the centre
            "returned_size": result.returned_size,  # != work_size means the endpoint resized
            # "pinned_frames": pinned,                # sent as first_frame / last_frame
            # "ref_image": cfg.vace_ref_image,
            # "frames_type": result.frames_type,      # "zip" means no output re-encode
            # "returned_fps": result.fps,
            # "conformed": result.conformed,          # True means the output needed resizing
            "input_checks": result.checks,          # grey drift / mask softness
            "gen_dilate_size": gen_dilate,
            "gen_token_px": round(token_px, 2),
            "gen_fill_hole_frac": float(cfg.gen_fill_hole_frac),
            "gen_speck_frac": float(cfg.gen_speck_frac),
            "gen_fragment_min_contrast": float(cfg.gen_fragment_min_contrast),
            "gen_island_min_frames": int(cfg.gen_island_min_frames),
            "blend": {
                **blend_info, "painted_px": painted,
                "color_temporal_sigma": float(cfg.bald_video_color_temporal_sigma),
                "color_temporal_band_px": float(cfg.bald_video_color_temporal_band_px),
            },
            # "prompt": BALD_VIDEO_PROMPT.strip(),
        },
    }, remove=("bald",))


# ============================================================
# g. Transfer video -- transfer/transfer_raw.mp4 (teacher) + transfer.npz (M_edit) + transfer.mp4
# ============================================================
#further TODO: 后期考虑加入 frontal edited keyframe.png 作为全程生成参考
def stage_transfer(clip: Clip, cfg: Config, force: bool = False, dry: bool = False) -> None:
    """`dry` stops after writing ctrl_transfer.mp4 + masks_transfer.mp4 (lead-in included):
    no VACE call, no manifest entry."""
    clock = StageClock("transfer")
    out_dir = clip.transfer_dir
    out_path = out_dir / "transfer.mp4"
    if not dry and _done(out_path, force, "transfer"):
        return
    first_frame = clip.editframe
    if not first_frame.exists():
        raise RuntimeError(f"{first_frame.name} missing; run --stages edit first")
    bald_mp4 = clip.bald_dir / "bald.mp4"
    if not bald_mp4.exists():
        raise RuntimeError("bald/bald.mp4 missing; run --stages bald first")

    # TODO: max-frame limit for hosted backends will come from data/Atelier/config.yaml
    from utils.cv import grow_mask
    from utils.parse import SapiensParser
    from vace_api2 import (
        NEGATIVE_PROMPT, TRANSFER_VIDEO_PROMPT, VaceApiTransfer, build_anchor_masks,
    )

    clock.section("read")
    frames = clip.read_frames()
    bald = clip.read_frames(bald_mp4)
    # Parse the face from GT, not bald.mp4: generated scalp can be classified as face and enlarge
    # the protected hole, while source-hair occlusions give the conservative hole we want.
    edited = np.asarray(Image.open(first_frame).convert("RGB"))
    if edited.shape[:2] != frames.shape[1:3]:
        # The image editor picks its own working size, so the returned keyframe can come back off by
        # a few px. The box is read off it, so it has to be in the clip's coordinates.
        import cv2
        logger.warning(
            "[transfer] %s is %dx%d, not %dx%d; resizing before the box is measured",
            first_frame.name, edited.shape[1], edited.shape[0],
            frames.shape[2], frames.shape[1],
        )
        edited = cv2.resize(
            edited, (frames.shape[2], frames.shape[1]), interpolation=cv2.INTER_AREA,
        )

    # g.a the mask. One Sapiens2 pass over the clip AND the edited keyframe -- same parser, same
    # warp, same label set, so the face box and the hair box the offsets come from are directly
    # comparable. The clip contributes faces only; its hair is not used at all, because the box
    # has to fit the DONOR's style and the control video no longer has the original.
    clock.section("sapiens_anchor")
    logger.info(
        "[transfer] Sapiens2 face parse of %d frames + hair parse of %s",
        len(frames), first_frame.name,
    )
    seg = SapiensParser(cfg.seg_weight, device=cfg.device, batch_size=cfg.seg_batch)
    parsing = seg.parse_video(np.concatenate([frames, edited[None]], axis=0))
    # FIXME: 进入正式的 ood data pipeline后 parser(Sapiens) 需要常驻GPU 不再需要每次都释放

    clip_parsing, edited_parsing = parsing[:-1], parsing[-1]
    # Sealed and majority-voted before anything reads it. Sapiens decides each frame on its own,
    # so its face boundary can still move by a pixel or two; that jitter goes into the mask VACE
    # is given, and VACE renders it as flicker. Closing first because the vote cannot recover a
    # hole that is present on most frames.
    face = SapiensParser.select(clip_parsing, list(cfg.face_label_ids))
    face = SapiensParser.morphological_close(
        face, cfg.closing_kernel_size, cfg.closing_iterations,
    )
    # NOTE WARNING: Face_Neck also protects the neck, so very long donor hair can be clipped there.
    face = SapiensParser.smooth(face, k=cfg.face_smooth_k)
    edited_hair = SapiensParser.morphological_close(
        SapiensParser.select(edited_parsing, list(cfg.hair_label_ids)),
        cfg.closing_kernel_size, cfg.closing_iterations,
    )
    anchor = build_anchor_masks(
        face, edited_hair,
        anchor_idx=0,
        safety_px=cfg.transfer_safety_px,
        grow_frac=cfg.transfer_grow_frac,
        box_smooth_k=cfg.transfer_box_smooth_k,
        face_shrink_px=cfg.transfer_face_shrink_px,
        # A frame-0 box that ends anywhere in the top bar touches the picture's top as well.
        content_top=letterbox_bounds(bald)[0],
    )
    # The transfer mask has two generator seams. safety_px/grow_frac push its OUTER box boundary
    # beyond the hairstyle. face_shrink_px moves the INNER face-hole boundary onto the face,
    # where the final M_edit blend should restore bald.mp4. VACE keeps face geometry stable in
    # current tests; the practical failure to watch is a brightness/tone ring at that boundary.
    # A box around a head near the top of frame reaches the letterbox, and there is nothing
    # there to regenerate. Left in, VACE repaints the bars, Sapiens2 can read that as hair, and
    # the composite carries invented content into what should stay flat black.
    pad = letterbox_mask(bald)
    if pad.any():
        anchor["masks"][:, pad] = 0

    # g.b generation. Same endpoint and settings as the bald video; the control videos land
    # next to it as ctrl_transfer.mp4 / masks_transfer.mp4 for the same manual audit, with the
    # lead-in still in front.
    clock.section("vace")
    if cfg.vace_local and not dry:
        generator = _vace_local(cfg, transfer=True)
        # The worker may share this process's GPU, and it needs the room while it denoises;
        # Sapiens2 is loaded again for the hair parse after.
        seg = None
        _free_gpu()
    else:
        generator = VaceApiTransfer(
            api_key=cfg.fal_api_key,
            model=cfg.vace_model,
            num_inference_steps=cfg.vace_steps,
            guidance_scale=cfg.vace_guidance,
            shift=cfg.vace_shift,
            acceleration=cfg.vace_acceleration,
            video_quality=cfg.vace_quality,
            resolution=cfg.vace_resolution,
            work_size=cfg.vace_work_size,
            pix_fmt=cfg.vace_pix_fmt,
            dry_run=dry,
        )
    result = generator.generate(
        bald, anchor["masks"], work_dir=out_dir, fps=clip.fps,
        first_frame=first_frame, lead_in=cfg.transfer_lead_in,
        prompt=TRANSFER_VIDEO_PROMPT, negative_prompt=NEGATIVE_PROMPT,
        seed=clip.seed_base,
    )
    if dry:
        logger.info(
            "[transfer] --dry: %s/ctrl_transfer.mp4 + masks_transfer.mp4 written with "
            "face_shrink_px %d (top pinned: %s); transfer.mp4 and the manifest are untouched",
            out_dir.name, cfg.transfer_face_shrink_px, anchor["top_pinned"],
        )
        clock.finish()
        return
    teacher = result.frames
    if result.fps is not None and round(result.fps) != clip.fps:
        logger.warning(
            "[transfer] VACE returned %.3ffps, not %dfps; the frame count matches so the "
            "composite still aligns, but the service resampled in time", result.fps, clip.fps,
        )
    write_mp4(teacher, out_dir / "transfer_raw.mp4", fps=clip.fps)

    # g.c the mask teacher. Only WHERE the new hair is survives from the generation, so this
    # is the one place edge quality is the whole product -- same Sapiens2 instance, same recipe
    # main.py uses, so M_edit and M_raw stay directly comparable.
    clock.section("sapiens_hair")
    logger.info("[transfer] Sapiens2 hair parse of the returned frames")
    if seg is None:
        seg = SapiensParser(cfg.seg_weight, device=cfg.device, batch_size=cfg.seg_batch)
    m_edit = SapiensParser.select(seg.parse_video(teacher), list(cfg.hair_label_ids))
    m_edit = SapiensParser.morphological_close(
        m_edit, cfg.closing_kernel_size, cfg.closing_iterations,
    )
    m_edit = SapiensParser.smooth(m_edit, k=cfg.temporal_smooth_k)
    # The bars were held out of the generation (pad, above) and stay black, but the parser can
    # still read a bar as hair. Neither M_edit nor the grown mask may reach into one.
    m_edit[:, pad] = 0
    # The model-input mask is grown here, once, the way data/Build/edit.py and inference do it.
    # The blend, coverage and fidelity below keep the raw silhouette: their radii are tuned on it,
    # so it is stored next to the grown mask for tune_transfer.py.
    m_input = grow_mask(m_edit, cfg.input_dilate_px)
    m_input[:, pad] = 0
    np.savez_compressed(
        out_dir / "transfer.npz", mask=m_input, mask_raw=m_edit.astype(np.uint8),
    )
    del seg
    _free_gpu()

    # g.d both halves of the training pair, from one composition. They are the same routing
    # with a different fill -- the target keeps the generated hair, the source greys it out --
    # so splitting them across stages would only mean parsing or decoding twice to rebuild
    # state this function already holds.
    clock.section("compose")
    # A masks.npz made before the pipeline cleared the letterbox can still cover the bars; left
    # in, delta_remove (M_raw AND NOT M_edit) would count them as hair the new style removed.
    m_raw = clip.read_masks()
    m_raw[:, pad] = 0
    band: Dict[str, float] = {}
    blend_info = _blend_manifest(
        cfg.blend_dilate_size,
        cfg.transfer_video_core_grow_px,
        cfg.transfer_video_feather_px,
        cfg.transfer_video_color_match,
        cfg.transfer_video_color_sigma,
    )
    comp = compose_transfer(
        bald, teacher, m_raw, m_edit, input_mask=m_input,
        dilate_size=cfg.blend_dilate_size,
        core_grow_px=cfg.transfer_video_core_grow_px,
        feather_px=cfg.transfer_video_feather_px,
        feather_inside=True,
        color_match=cfg.transfer_video_color_match,
        color_sigma=cfg.transfer_video_color_sigma,
        stats=band,
    )
    write_mp4(comp["transfer"], out_path, fps=clip.fps)
    # write_mp4(comp["masked_transfer"], out_dir / "masked_transfer.mp4", fps=clip.fps)
    _write_grid(
        [[frames, bald], [teacher, comp["transfer"]]], out_dir / "compare.mp4", clip.fps,
    )

    hair_px, edit_px = float(m_raw.mean()), float(m_edit.mean())
    delta_px = float(comp["delta_remove"].mean())
    logger.info(
        "[transfer] wrote transfer_raw.mp4 + transfer.npz + transfer.mp4 + compare.mp4 in %s/ "
        "-- coverage: M_raw %.3f%%, M_edit %.3f%%, delta_remove %.3f%% of pixels",
        out_dir.name, 100 * hair_px, 100 * edit_px, 100 * delta_px,
    )

    # The headline number for a sample: outside BOTH silhouettes this is supposed to be the
    # source clip and nothing else, so whatever is left is the total cost of steps e and f.
    # Reported per clip so a batch can be filtered on it, and so it can be aggregated for a
    # paper without re-running anything.
    fidelity = transfer_fidelity(
        frames, comp["transfer"], m_raw, m_edit, dilate_size=cfg.transfer_fidelity_dilate,
    )
    log = logger.warning if fidelity["changed_frac"] > cfg.drift_warn_frac else logger.info
    log(
        "[transfer] transfer.mp4 vs the source outside both hair masks (%.1f%% of the frame): "
        "mean_abs=%.2f/255, %.2f%% of pixels changed, PSNR %.1fdB",
        100 * fidelity["coverage"], fidelity["mean_abs"],
        100 * fidelity["changed_frac"], fidelity["psnr"],
    )
    clock.finish()
    _update_manifest(clip, {
        "transfer_video": {
            "backend": "local" if cfg.vace_local else "fal",
            "request_id": result.request_id,
            "seed": result.seed,
            "resolution": cfg.vace_resolution,
            "work_size": result.work_size,
            "work_scale": result.work_scale,
            "returned_size": result.returned_size,
            "input_checks": result.checks,
            "anchor_box": {
                "offset_tblr": [int(v) for v in anchor["offset_tblr"]],
                "floor_hw": [int(v) for v in anchor["floor_hw"]],
                "safety_px": cfg.transfer_safety_px,
                "grow_frac": cfg.transfer_grow_frac,
                "face_shrink_px": cfg.transfer_face_shrink_px,
                "box_smooth_k": cfg.transfer_box_smooth_k,
                "face_smooth_k": cfg.face_smooth_k,
                "top_pinned": anchor["top_pinned"],
                "coverage": float(anchor["masks"].mean()),
            },
            "blend": {
                **blend_info,
                # High clamp means the membrane boundary likely intersects real hair/shadow;
                # move it clear by increasing core, not by widening inward feather.
                **{f"clamp_{k}": v for k, v in band.items()},
            },
            # Fraction of the frame each binary mask covers (mean over T,H,W). Not fidelity:
            #   m_raw         GT hair (masks.npz) -- the original style's silhouette
            #   m_edit        Sapiens2 hair on transfer_raw -- the donor style's silhouette
            #   delta_remove  m_raw AND NOT m_edit -- where the original covered and the new
            #                 style does not, i.e. the OOD inpaint region these samples exist for
            "coverage": {"m_raw": hair_px, "m_edit": edit_px, "delta_remove": delta_px},
            "input_dilate_px": cfg.input_dilate_px,  # transfer.npz["mask"] = M_edit grown by this
            # End-to-end upper bound; it includes accumulated video-codec error.
            "fidelity": {**fidelity, "dilate_size": cfg.transfer_fidelity_dilate},
        },
    }, remove=("transfer",))


# ============================================================
# h. Visual audit + train.mp4 -- keyframes.jpg, bald_blend.mp4, train.mp4, transfer_blend.mp4
# ============================================================
def _read_rgb_image(path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"combo input missing: {path.name}")
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB")).copy()


def _stack_white(images: List[np.ndarray], axis: int) -> np.ndarray:
    """Stack RGB images and centre-pad the other dimension with white."""
    if not images:
        raise ValueError("cannot stack an empty image list")
    if axis not in (0, 1):
        raise ValueError(f"stack axis must be 0 or 1, got {axis}")

    other = 1 - axis
    extent = max(image.shape[other] for image in images)
    padded = []
    for image in images:
        before = (extent - image.shape[other]) // 2
        after = extent - image.shape[other] - before
        widths = [(0, 0), (0, 0), (0, 0)]
        widths[other] = (before, after)
        padded.append(np.pad(image, widths, mode="constant", constant_values=255))
    return np.concatenate(padded, axis=axis)


def _write_keyframe_combo(clip: Clip, out_path: Path) -> None:
    frames = clip.read_frames()
    tail_idx = clip.num_frames - 1
    rows = [
        _read_rgb_image(clip.ref),
        _stack_white([frames[0], _read_rgb_image(clip.baldframe(0))], axis=1),
        _stack_white([frames[tail_idx], _read_rgb_image(clip.baldframe(tail_idx))], axis=1),
        _stack_white([frames[0], _read_rgb_image(clip.editframe)], axis=1),
    ]
    sheet = _stack_white(rows, axis=0)
    Image.fromarray(sheet).save(out_path, quality=95, subsampling=0)


def _pad_even(video: np.ndarray) -> np.ndarray:
    """yuv420p requires even dimensions; pad the bottom/right edge with white."""
    return np.pad(
        video,
        ((0, 0), (0, video.shape[1] % 2), (0, video.shape[2] % 2), (0, 0)),
        mode="constant",
        constant_values=255,
    )


def _write_grid(grid: List[List[np.ndarray]], out_path: Path, fps: int) -> None:
    """Tile same-size [T,H,W,3] videos row by row into one mp4."""
    rows = [np.concatenate(row, axis=2) for row in grid]
    write_mp4(_pad_even(np.concatenate(rows, axis=1)), out_path, fps=fps)


def _read_combo_video(clip: Clip, path: Path) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"combo input missing: {path.name}")
    return clip.read_frames(path)


def _write_video_combo(clip: Clip, inputs: List[Path], out_path: Path) -> None:
    """Decode each input on the clip timeline and stack it top-to-bottom."""
    videos = [_read_combo_video(clip, path) for path in inputs]
    width = max(video.shape[2] for video in videos)
    padded = []
    for video in videos:
        left = (width - video.shape[2]) // 2
        right = width - video.shape[2] - left
        padded.append(
            np.pad(video, ((0, 0), (0, 0), (left, right), (0, 0)),
                   mode="constant", constant_values=255)
        )
    write_mp4(_pad_even(np.concatenate(padded, axis=1)), out_path, fps=clip.fps)


def _train_video(cfg: Config, transfer: np.ndarray) -> np.ndarray:
    """transfer.mp4 with its own Sapiens2 hair, grown by transfer_fidelity_dilate, greyed out.
    The letterbox bars stay black: the parser can read a bar as hair and the dilation can grow
    into one, but a bar holds no picture to regenerate."""
    from utils.cv import clear_letterbox
    from utils.parse import SapiensParser

    seg = SapiensParser(cfg.seg_weight, device=cfg.device, batch_size=cfg.seg_batch)
    hair = SapiensParser.select(seg.parse_video(transfer), list(cfg.hair_label_ids))
    del seg
    _free_gpu()
    hair = SapiensParser.morphological_close(hair, cfg.closing_kernel_size, cfg.closing_iterations)
    hair = SapiensParser.smooth(hair, k=cfg.temporal_smooth_k)
    hair = clear_letterbox(dilate_mask_seq(hair, kernel_size=cfg.transfer_fidelity_dilate), transfer)
    logger.info("[combo] train.mp4 greys out %.3f%% of pixels", 100 * float(hair.mean()))
    return gray_masked_video(transfer, hair)


def stage_combo(clip: Clip, cfg: Config, force: bool = False) -> None:
    """Build compact image/video sheets for manual seam and alignment review, plus train.mp4."""
    clock = StageClock("combo")
    keyframes_out = clip.root / "keyframes.jpg"
    bald_out = clip.root / "bald_blend.mp4"
    train_out = clip.root / "train.mp4"
    transfer_out = clip.root / "transfer_blend.mp4"
    outputs = (keyframes_out, bald_out, train_out, transfer_out)
    if not force and all(path.exists() for path in outputs):
        logger.info("[combo] visual audits already exist; skipping")
        return

    if force or not keyframes_out.exists():
        clock.section("keyframes")
        _write_keyframe_combo(clip, keyframes_out)
        logger.info("[combo] wrote %s", keyframes_out.name)

    if force or not bald_out.exists():
        clock.section("bald_video")
        _write_video_combo(
            clip,
            [clip.video, clip.bald_dir / "ctrl_bald.mp4", clip.bald_dir / "bald.mp4"],
            bald_out,
        )
        logger.info("[combo] wrote %s", bald_out.name)

    transfer = train = None
    if force or not train_out.exists():
        clock.section("train_video")
        transfer = _read_combo_video(clip, clip.transfer_dir / "transfer.mp4")
        train = _train_video(cfg, transfer)
        write_mp4(train, train_out, fps=clip.fps)
        logger.info("[combo] wrote %s", train_out.name)

    if force or not transfer_out.exists():
        clock.section("transfer_video")
        if transfer is None:
            transfer = _read_combo_video(clip, clip.transfer_dir / "transfer.mp4")
        if train is None:
            train = _read_combo_video(clip, train_out)
        _write_grid(
            [[clip.read_frames(), _read_combo_video(clip, clip.bald_dir / "bald.mp4")],
             [train, transfer]],
            transfer_out, clip.fps,
        )
        logger.info("[combo] wrote %s", transfer_out.name)

    clock.finish()
    _update_manifest(clip, {
        "combo": {
            "keyframes": keyframes_out.name,
            "bald_video": bald_out.name,
            "train_video": train_out.name,
            "train_mask_dilate": cfg.transfer_fidelity_dilate,
            "transfer_video": transfer_out.name,
        },
    })


# ============================================================
#                              CLI
# ============================================================
def _parse_stages(raw: str) -> List[str]:
    if raw.strip().lower() == "all":
        return list(STAGES)
    wanted = [s.strip() for s in raw.split(",") if s.strip()]
    unknown = [s for s in wanted if s not in STAGES]
    if unknown:
        raise SystemExit(f"unknown stage(s) {unknown}; choose from {list(STAGES)}")
    return [s for s in STAGES if s in wanted]           # keep pipeline order


def _resolve_instance(name: Optional[str]) -> Path:
    """synth/samples/instance* folder that holds one clip's inputs and receives all of its artefacts.

    `name` may be the full folder name ("instance2") or just its suffix ("2"). Without it, the
    single existing instance folder is used; several of them make the choice ambiguous.
    """
    if name:
        folder = name if name.startswith("instance") else f"instance{name}"
        root = SAMPLES / folder
        if not root.is_dir():
            raise SystemExit(f"instance folder not found: {root}")
        return root

    found = sorted(p for p in SAMPLES.glob("instance*") if p.is_dir())
    if len(found) != 1:
        raise SystemExit(
            f"pass --instance; found {len(found)} instance folders under {SAMPLES}: "
            f"{[p.name for p in found]}"
        )
    return found[0]


def main() -> None:
    p = argparse.ArgumentParser("OOD pipeline prototype (single clip)")
    p.add_argument("--instance", "-i", default=None,
                   help="synth/samples/instance* folder to read from and write to, e.g. instance0 or 0; "
                        "optional when exactly one instance folder exists")
    p.add_argument("--clip-id", default=None,
                   help="defaults to meta.json's clip_id, else the single source mp4's stem")
    p.add_argument("--stages", default="all",
                   help=f"comma-separated subset of {list(STAGES)}, or 'all'")
    p.add_argument("--force", action="store_true", help="redo stages whose outputs exist")
    p.add_argument("--dry", action="store_true",
                   help="bald / transfer write only their control videos (ctrl_*.mp4 + masks_*.mp4) "
                        "and stop before VACE is called; base and edit are skipped")
    p.add_argument("--device", default="cuda")
    p.add_argument("--local", action="store_true",
                   help="bald / transfer on this server's GPUs (synth/vace.py) from the same inputs as fal; "
                        "without it both go to fal. Run demo.py itself on one of the worker's GPUs, e.g. "
                        "CUDA_VISIBLE_DEVICES=3 python demo.py -i 0 --stages bald,transfer --local --gpus 3,5")
    p.add_argument("--gpus", default=None,
                   help="with --local: the worker's 2 GPUs (nvidia-smi numbering); default $VACE_GPUS, "
                        "else the 2 with the least memory in use")
    # p.add_argument("--flux-prompt", default=None,
    #                help="override the bald instruction; use 'short' for PROMPT_BALD_SHORT")
    p.add_argument("--bald-model", default=None,
                   help="OpenAI image model for the base bald edit (default gpt-image-2.5-flare)")
    p.add_argument("--bald-size", default=None,
                   help="base request canvas: WIDTHxHEIGHT (default 1920x1152) or 'auto'")
    p.add_argument("--bald-quality", default=None,
                   choices=["low", "medium", "high", "xhigh", "max", "auto"],
                   help="base rendering quality (default medium)")
    p.add_argument("--gpt-api-key", default=None,
                   help="OpenAI API key for base; defaults to $GPT_API_KEY")
    p.add_argument("--seedream-model", default=None,
                   help="Atlas Cloud model for the edit-stage hair transfer "
                        "(default bytedance/seedream-v5.0-pro/edit)")
    p.add_argument("--atlas-api-key", default=None,
                   help="Atlas Cloud API key for edit; defaults to $ATLASCLOUD_API_KEY")
    p.add_argument("--blend-dilate-size", type=int, default=None,
                   help="shared blend-mask kernel size (default 15)")
    p.add_argument("--bald-keyframe-core-grow", type=int, default=None,
                   help="extra bald-keyframe blend radius (default: param.py)")
    p.add_argument("--bald-keyframe-feather", type=int, default=None,
                   help="inward bald-keyframe feather width (default: param.py)")
    p.add_argument("--bald-keyframe-color-match",
                   choices=["none", "global", "lowfreq", "membrane"], default=None,
                   help="bald-keyframe colour correction (default membrane)")
    p.add_argument("--bald-keyframe-color-sigma", type=float, default=None,
                   help="lowfreq colour-field sigma; ignored by membrane")
    p.add_argument("--edited-keyframe-core-grow", type=int, default=None,
                   help="extra edited-keyframe blend radius (default: param.py)")
    p.add_argument("--edited-keyframe-feather", type=int, default=None,
                   help="inward edited-keyframe feather width (default: param.py)")
    p.add_argument("--edited-keyframe-color-match",
                   choices=["none", "global", "lowfreq", "membrane"], default=None,
                   help="edited-keyframe colour correction (default membrane)")
    p.add_argument("--edited-keyframe-color-sigma", type=float, default=None,
                   help="lowfreq colour-field sigma; ignored by membrane")
    p.add_argument("--fal-api-key", default=None,
                   help="fal.ai API key for the bald video; defaults to $FAL_API_KEY")
    p.add_argument("--vace-guidance", type=float, default=None,
                   help="VACE guidance scale (default 5)")
    p.add_argument("--vace-shift", type=float, default=None,
                   help="VACE shift (default 5)")
    p.add_argument("--vace-ref-image", action="store_true",
                   help="also send the anchor bald keyframe as a reference image (A/B)")
    p.add_argument("--gen-dilate-size", type=int, default=None,
                   help="VACE bald-generation mask kernel (default: param.py; None there "
                        "derives it from the blend reach)")
    p.add_argument("--bald-video-core-grow", type=int, default=None,
                   help="extra bald-video blend radius (default: param.py)")
    p.add_argument("--bald-video-feather", type=int, default=None,
                   help="inward bald-video feather width (default: param.py)")
    p.add_argument("--bald-video-color-match",
                   choices=["none", "global", "lowfreq", "membrane"], default=None,
                   help="bald-video colour correction (default membrane)")
    p.add_argument("--bald-video-color-sigma", type=float, default=None,
                   help="lowfreq colour-field sigma; ignored by membrane")
    p.add_argument("--bald-video-color-temporal", type=float, default=None,
                   help="membrane temporal sigma in frames (default 2; 0 = per-frame fit)")
    p.add_argument("--bald-video-color-temporal-band", type=float, default=None,
                   help="px from the blend boundary that keep the per-frame fit (default 0)")
    p.add_argument("--transfer", choices=["none", "seedream"], default=None,
                   help="edit-stage hairstyle backend; 'none' runs only through base")
    p.add_argument("--seg-weight", default=None)
    p.add_argument("--mediapipe-model", default=None,
                   help="MediaPipe face_landmarker.task for gate "
                        "(default weights/MediaPipe/face_landmarker.task)")
    p.add_argument("--transfer-safety-px", type=int, default=None,
                   help="extra slack per side on the anchor box (default 8)")
    p.add_argument("--transfer-grow-frac", type=float, default=None,
                   help="extra slack as a share of the anchor box's own size (default 0.10)")
    p.add_argument("--transfer-face-shrink-px", type=int, default=None,
                   help="px the protected face hole is eroded by (default: param.py)")
    p.add_argument("--face-smooth-k", type=int, default=None,
                   help="temporal majority window on the Sapiens2 face mask (default 3; 1 disables)")
    p.add_argument("--transfer-box-smooth-k", type=int, default=None,
                   help="temporal median window on the anchor box edges (default 5; 1 disables)")
    p.add_argument("--transfer-lead-in", type=int, default=None,
                   help="copies of frame 0 sent ahead of the clip and dropped again, so the "
                        "pinned keyframe's jump lands outside it (default 8; 0 disables)")
    p.add_argument("--transfer-video-core-grow", type=int, default=None,
                   help="extra transfer-video blend radius (default: param.py)")
    p.add_argument("--transfer-video-feather", type=int, default=None,
                   help="inward transfer-video feather width (default: param.py)")
    p.add_argument("--transfer-video-color-match",
                   choices=["none", "global", "lowfreq", "membrane"], default=None,
                   help="transfer-video colour correction (default membrane)")
    p.add_argument("--transfer-video-color-sigma", type=float, default=None,
                   help="lowfreq colour-field sigma; ignored by membrane")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(stream=sys.stdout)],
    )

    _load_env_file(_HERE / "api.env")

    cfg = Config(device=args.device)
    if args.transfer_safety_px is not None:
        cfg.transfer_safety_px = int(args.transfer_safety_px)
    if args.transfer_grow_frac is not None:
        cfg.transfer_grow_frac = float(args.transfer_grow_frac)
    if args.transfer_face_shrink_px is not None:
        cfg.transfer_face_shrink_px = int(args.transfer_face_shrink_px)
    if args.face_smooth_k is not None:
        cfg.face_smooth_k = int(args.face_smooth_k)
    if args.transfer_box_smooth_k is not None:
        cfg.transfer_box_smooth_k = int(args.transfer_box_smooth_k)
    if args.transfer_lead_in is not None:
        cfg.transfer_lead_in = int(args.transfer_lead_in)
    if args.blend_dilate_size is not None:
        cfg.blend_dilate_size = int(args.blend_dilate_size)
    if args.transfer_video_core_grow is not None:
        cfg.transfer_video_core_grow_px = int(args.transfer_video_core_grow)
    if args.transfer_video_feather is not None:
        cfg.transfer_video_feather_px = int(args.transfer_video_feather)
    if args.transfer_video_color_match is not None:
        cfg.transfer_video_color_match = args.transfer_video_color_match
    if args.transfer_video_color_sigma is not None:
        cfg.transfer_video_color_sigma = float(args.transfer_video_color_sigma)
    if args.bald_model is not None:
        cfg.bald_model = args.bald_model
    if args.bald_size is not None:
        cfg.bald_size = args.bald_size
    if args.bald_quality is not None:
        cfg.bald_quality = args.bald_quality
    if args.gpt_api_key is not None:
        cfg.gpt_api_key = args.gpt_api_key
    if args.seedream_model is not None:
        cfg.seedream_model = args.seedream_model
    if args.atlas_api_key is not None:
        cfg.atlas_api_key = args.atlas_api_key
    if args.bald_keyframe_core_grow is not None:
        cfg.bald_keyframe_core_grow_px = int(args.bald_keyframe_core_grow)
    if args.bald_keyframe_feather is not None:
        cfg.bald_keyframe_feather_px = int(args.bald_keyframe_feather)
    if args.bald_keyframe_color_match is not None:
        cfg.bald_keyframe_color_match = args.bald_keyframe_color_match
    if args.bald_keyframe_color_sigma is not None:
        cfg.bald_keyframe_color_sigma = float(args.bald_keyframe_color_sigma)
    if args.edited_keyframe_core_grow is not None:
        cfg.edited_keyframe_core_grow_px = int(args.edited_keyframe_core_grow)
    if args.edited_keyframe_feather is not None:
        cfg.edited_keyframe_feather_px = int(args.edited_keyframe_feather)
    if args.edited_keyframe_color_match is not None:
        cfg.edited_keyframe_color_match = args.edited_keyframe_color_match
    if args.edited_keyframe_color_sigma is not None:
        cfg.edited_keyframe_color_sigma = float(args.edited_keyframe_color_sigma)
    if args.gen_dilate_size is not None:
        cfg.gen_dilate_size = int(args.gen_dilate_size)
    if args.fal_api_key is not None:
        cfg.fal_api_key = args.fal_api_key
    if args.vace_guidance is not None:
        cfg.vace_guidance = float(args.vace_guidance)
    if args.vace_shift is not None:
        cfg.vace_shift = float(args.vace_shift)
    cfg.vace_ref_image = bool(args.vace_ref_image)
    if args.gpus is not None and not args.local:
        raise SystemExit("--gpus picks the local worker's GPUs; it needs --local")
    cfg.vace_local = bool(args.local)
    if args.gpus is not None:
        cfg.vace_gpus = args.gpus
    if args.bald_video_core_grow is not None:
        cfg.bald_video_core_grow_px = int(args.bald_video_core_grow)
    if args.bald_video_feather is not None:
        cfg.bald_video_feather_px = int(args.bald_video_feather)
    if args.bald_video_color_match is not None:
        cfg.bald_video_color_match = args.bald_video_color_match
    if args.bald_video_color_sigma is not None:
        cfg.bald_video_color_sigma = float(args.bald_video_color_sigma)
    if args.bald_video_color_temporal is not None:
        cfg.bald_video_color_temporal_sigma = float(args.bald_video_color_temporal)
    if args.bald_video_color_temporal_band is not None:
        cfg.bald_video_color_temporal_band_px = float(args.bald_video_color_temporal_band)
    if args.transfer is not None:
        cfg.transfer_backend = args.transfer
    for attr, value in (
        ("seg_weight", args.seg_weight),
        ("mediapipe_model", args.mediapipe_model),
    ):
        if value:
            setattr(cfg, attr, Path(value))

    root = _resolve_instance(args.instance).resolve()
    clip = load_clip(root, cfg, args.clip_id)
    stages = _parse_stages(args.stages)
    if args.dry:
        paid = [s for s in stages if s in ("base", "edit")]
        if paid:
            logger.warning("--dry: skipping %s, which have no dry mode and would call a paid API", paid)
        stages = [s for s in stages if s not in paid]
    logger.info("clip_id=%s  root=%s  stages=%s%s%s", clip.clip_id, root, stages,
                "  (dry)" if args.dry else "", "  (VACE local)" if args.local else "")

    runners = {
        "gate": lambda: stage_gate(clip, cfg, args.force),
        "base": lambda: stage_base(clip, cfg, args.force),
        "edit": lambda: stage_edit(clip, cfg, args.force),
        "bald": lambda: stage_bald(clip, cfg, args.force, dry=args.dry),
        "transfer": lambda: stage_transfer(clip, cfg, args.force, dry=args.dry),
        "combo": lambda: stage_combo(clip, cfg, args.force),
    }
    for stage in stages:
        runners[stage]()
    # Per-stage and per-section wall times are logged (and written into the manifest) by
    # StageClock inside each stage_*; the outer loop used to double-count them.


if __name__ == "__main__":
    main()
