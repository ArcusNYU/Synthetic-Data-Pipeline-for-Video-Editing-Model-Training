"""WAN2.2-VACE-Fun-A14B inpainting on local GPUs -- the bald video (OOD step E) without fal.ai.

Model:  alibaba-pai/Wan2.2-VACE-Fun-A14B, BF16, both experts, as downloaded to weights/VACE
Code:   VideoX-Fun, the model authors' own inference code. This file drives the pipeline of
        examples/wan2.2_vace_fun/predict_v2v_mask.py; it does not reimplement any of it.

Same contract as vace_api.VaceApiInpainter: `generate(frames, masks, work_dir, ...)` returns a
VaceResult with exactly T frames at the source resolution, from the same control convention
(masked region flattened to grey 127, white mask = regenerate) and the same defaults (30 steps,
cfg 5, shift 5, UniPC). The worker is handed what the endpoint is uploaded, built by the same
code: ctrl / mask videos at work_size (928x544, one centre scale, vace_api.fit_scale) in the
upload encode, and the bald stills as separate PNGs through the same scale, pinned as frame 0 /
T-1 after decoding. Only where it runs differs:

    this process (demo.py)                       worker (torchrun, one process per GPU)
    VaceLocalInpainter.generate                  loads the weights once, then serves clips
      writes ctrl + mask + stills            ->  reads them, pins the stills, runs the pipeline
      reads the frames back                  <-  writes them to <queue>/done/<job>.npy

Why a separate worker: the two experts (35 GB each) and the T5 encoder (11 GB) do not fit one 80 GB
card next to the activations of a 145-frame clip, so they are sharded over 2 GPUs (FSDP) and the
token sequence is split between them (Ulysses) -- how the Wan authors run their 14B models, and it
takes one process per GPU. demo.py itself has to stay one process: its other stages call paid APIs.

Setup on the GPU server, once:
    git clone https://github.com/aigc-apps/VideoX-Fun.git          # project root, or $VIDEOX_FUN_ROOT
    git -C VideoX-Fun checkout 13bb3c625e8b1e457d7124d92207b49e00e4a6fe   # the revision this targets
    pip install -r VideoX-Fun/requirements.txt
    pip install xfuser==0.4.2 yunchang==0.6.2                      # VideoX-Fun's multi-GPU pins
    pip install flash-attn --no-build-isolation

Running:
    demo.py --local sends bald and transfer here instead of fal. The first `generate` starts a worker
    and demo.py stops it when it exits. demo.py's own GPU (Sapiens2) is best one of the worker's two:
        CUDA_VISIBLE_DEVICES=3 python synth/demo.py -i 0 --stages bald,transfer --local --gpus 3,5
    --gpus defaults to $VACE_GPUS, else the 2 with least memory in use.
    Or keep one up across demo.py runs, so the weights load once instead of once per run:
        CUDA_VISIBLE_DEVICES=3,5 torchrun --standalone --nproc_per_node=2 synth/vace.py serve
        python synth/vace.py status
        python synth/vace.py stop                 # after the clip in progress
    demo.py uses a live worker on the same queue directory (tmp/vace_worker) instead of starting one.
    `serve --dry-run` skips the model and returns the control video: it checks the launcher and the
    queue on any machine in seconds.

Memory per GPU: ~40 GB of weights (both experts and the T5, each halved by FSDP) plus activations for
~73k tokens (37 latent frames x 34 x 58: 145 frames at 928x544). If that runs out, --offload-vace-hints
(VACE_OFFLOAD_HINTS=1) keeps VACE's 8 hint tensors in host RAM between blocks; the numbers computed
are unchanged. Host RAM: each rank reads one expert (35 GB) at a time.
NOTE: attention over all tokens dominates the cost, so time grows ~quadratically in frames x pixels.
"""

from __future__ import annotations

import argparse
import atexit
import importlib
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

_HERE = Path(__file__).resolve().parent
PROJECT_ROOT = _HERE.parent
for _p in (str(PROJECT_ROOT), str(_HERE)):         # sibling modules + utils stay importable
    if _p not in sys.path:
        sys.path.insert(0, _p)

from utils.io import read_json, read_rgb_video, write_json_atomic              # noqa: E402
from vace_api import (                                                           # noqa: E402
    BALD_VIDEO_PROMPT, NEGATIVE_PROMPT, VaceApiInpainter, VaceResult, _scale_still, centre_scale, fit_scale,
)
from vace_api2 import TransferMixin                                              # noqa: E402

logger = logging.getLogger("ood.vace.local")

MODEL = "alibaba-pai/Wan2.2-VACE-Fun-A14B"
VIDEOX_FUN_REVISION = "13bb3c625e8b1e457d7124d92207b49e00e4a6fe"
# VideoX-Fun's config for the Wan2.2 A14B MoE models, VACE-Fun included. Its sub-paths are the HF
# repo's own layout: low_noise_model/, high_noise_model/, Wan2.1_VAE.pth,
# models_t5_umt5-xxl-enc-bf16.pth, google/umt5-xxl.
VIDEOX_CONFIG = "config/wan2.2/wan_civitai_t2v.yaml"
NUM_HEADS = 40              # Ulysses splits attention heads, so the GPU count has to divide this
SAMPLERS = ("unipc", "dpm++", "euler")     # the fal endpoint's names for Flow_Unipc / Flow_DPM++ / Flow

HEARTBEAT_EVERY = 10.0      # s between a worker's liveness writes
HEARTBEAT_STALE = 90.0      # s of silence after which a worker counts as gone
# What a job asks of the worker. 2: the stills come as PNGs for the worker to pin; a worker from
# before that would skip them without a word, so clients refuse to attach to one.
PROTOCOL = 2


def default_weights() -> Path:
    return Path(os.environ.get("VACE_WEIGHTS") or PROJECT_ROOT / "weights" / "VACE")


def default_videox_root() -> Path:
    return Path(os.environ.get("VIDEOX_FUN_ROOT") or PROJECT_ROOT / "VideoX-Fun")


def default_queue() -> Path:
    return Path(os.environ.get("VACE_WORKER_DIR") or PROJECT_ROOT / "tmp" / "vace_worker")


# ============================================================
# client: what demo.py calls
# ============================================================
class VaceLocalInpainter:
    """WAN2.2-VACE-Fun inpainting on local GPUs: one job per clip, one shared worker per queue.

    Drop-in for VaceApiInpainter in stage_bald -- same `generate` arguments, same VaceResult.
    Constructing it is cheap: the worker, and its weight load, starts on the first `generate` and is
    reused by every later instance pointing at the same queue directory.
    """

    CTRL_NAME = VaceApiInpainter.CTRL_NAME
    MASK_NAME = VaceApiInpainter.MASK_NAME
    build_control = staticmethod(VaceApiInpainter.build_control)
    check = staticmethod(VaceApiInpainter.check)
    # The upload encode itself (crf 0, full range, self.pix_fmt), so the worker decodes what the
    # endpoint decodes; it is the format of the copies kept in work_dir as well.
    write_inputs = VaceApiInpainter.write_inputs

    def __init__(
        self,
        num_inference_steps: int = 30,
        guidance_scale: float = 5.0,
        shift: float = 5.0,
        sampler: str = "unipc",                 # unipc | dpm++ | euler
        # TeaCache reuses a step's output when the timestep embedding barely moved; off = every step
        # computed. VideoX-Fun suggests 0.10 for the 14B models, with the first 5 steps always run.
        teacache_threshold: Optional[float] = None,
        # VaceApiInpainter's: the frame the 580p tier renders a 960x576 clip at, reached the same
        # way. None generates at the clip's own size.
        work_size: Optional[Tuple[int, int]] = (928, 544),
        pix_fmt: str = "yuv444p",
        weights_dir: Optional[Path] = None,     # else $VACE_WEIGHTS, else weights/VACE
        videox_root: Optional[Path] = None,     # else $VIDEOX_FUN_ROOT, else ./VideoX-Fun
        queue_dir: Optional[Path] = None,       # else $VACE_WORKER_DIR, else tmp/vace_worker
        gpus: Optional[str] = None,             # "3,5"; else $VACE_GPUS / $CUDA_VISIBLE_DEVICES / least used
        num_gpus: Optional[int] = None,         # else $VACE_NUM_GPUS, else 2
        offload_vace_hints: Optional[bool] = None,  # else $VACE_OFFLOAD_HINTS; see the module docstring
        job_timeout: float = 6 * 3600.0,        # the first clip also waits for the weight load
    ):
        if sampler not in SAMPLERS:
            raise ValueError(f"sampler {sampler!r} not in {SAMPLERS}")
        n = int(num_gpus or os.environ.get("VACE_NUM_GPUS") or 2)
        if n < 1 or NUM_HEADS % n:
            raise ValueError(f"{n} GPUs: Ulysses splits the {NUM_HEADS} attention heads, so use 1, 2, 4, 5 or 8")
        if offload_vace_hints is None:
            offload_vace_hints = os.environ.get("VACE_OFFLOAD_HINTS", "").strip() not in ("", "0")

        self.num_inference_steps = int(num_inference_steps)
        self.guidance_scale = float(guidance_scale)
        self.shift = float(shift)
        self.sampler = sampler
        self.teacache_threshold = float(teacache_threshold) if teacache_threshold else None
        self.work_size = tuple(work_size) if work_size else None
        self.pix_fmt = pix_fmt
        self.job_timeout = float(job_timeout)
        self.last_request_id: Optional[str] = None
        self.last_meta: Dict = {}               # the worker's report on the last clip: seconds, sec_per_step, peak_gb
        self._spec = _WorkerSpec(
            queue=Path(queue_dir or default_queue()).resolve(),
            weights=Path(weights_dir or default_weights()).resolve(),
            videox_root=Path(videox_root or default_videox_root()).resolve(),
            gpus=gpus,
            num_gpus=n,
            offload_vace_hints=bool(offload_vace_hints),
        )

    # ---- input construction ----
    @staticmethod
    def pin_keyframes(
        frames: np.ndarray,                     # [T,H,W,3] uint8 RGB
        masks: np.ndarray,                      # [T,H,W], nonzero = regenerate
        first_frame: Optional[Path] = None,
        last_frame: Optional[Path] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Put the stills into frame 0 / T-1 and clear those frames' masks, on copies.

        This is how the model takes first/last frames: VideoX-Fun's pipeline has no other input for
        them, its scripts put the still in as that frame of the video with mask 0 there = keep. The
        worker does it after decoding, from the PNGs, as the endpoint does from first_frame_url /
        last_frame_url.
        """
        frames = np.array(frames, dtype=np.uint8)   # a copy: the caller composites with the originals
        masks = np.asarray(masks) > 0
        T, H, W = frames.shape[:3]
        for idx, path in ((0, first_frame), (T - 1, last_frame)):
            if path is None:
                continue
            frames[idx] = _read_still(Path(path), H, W)
            masks[idx] = False
        return frames, masks

    # ---- the call ----
    def generate(
        self,
        frames: np.ndarray,                     # [T,H,W,3] uint8 RGB, the source clip
        masks: np.ndarray,                      # [T,H,W], already dilated by the caller
        work_dir: Path,
        fps: int = 24,
        first_frame: Optional[Path] = None,     # baldframe0.png, pinned as frame 0
        last_frame: Optional[Path] = None,      # baldframe{T-1}.png, pinned as frame T-1
        ref_images: Optional[List[Path]] = None,# optional: frontal_keyframe.png
        prompt: str = BALD_VIDEO_PROMPT,
        negative_prompt: str = NEGATIVE_PROMPT,
        seed: Optional[int] = None,
        with_logs: bool = True,
    ) -> VaceResult:
        """One clip -> one bald video, returned as [T,H,W,3] uint8 at the source resolution.

        Step for step VaceApiInpainter.generate up to the upload: the ctrl / mask videos kept in
        work_dir at the clip's size, then the ones sent at work_size and the stills through the same
        scale. The worker gets those files where the endpoint gets URLs, and the frames come back
        through the same inverse scale.
        frames_type is "local": the pipeline's own decoded frames, never through an encoder.
        """
        frames = np.asarray(frames)
        T, H, W = frames.shape[:3]
        if (T - 1) % 4:
            raise ValueError(
                f"{T} frames: the VAE packs 4 frames into each latent after the first, so only 4n+1 "
                f"frames come back one to one; pad or trim the clip first"
            )
        work_w, work_h = self.work_size or (W, H)
        if work_h % 16 or work_w % 16:
            raise ValueError(f"{work_w}x{work_h}: both sides must be multiples of 16 (VAE stride 8 x patch 2)")
        refs = [str(Path(p).resolve()) for p in ref_images or []]
        for p in refs:
            if not Path(p).is_file():
                raise FileNotFoundError(p)

        paths = self.write_inputs(work_dir, frames, masks, fps=fps)
        scale = fit_scale(frames, work_w, work_h) if (work_w, work_h) != (W, H) else 1.0
        stills = {"first_frame": first_frame, "last_frame": last_frame}
        stills = {key: Path(p) for key, p in stills.items() if p is not None}
        if seed is None:                        # the endpoint picks one too; reported back either way
            seed = int.from_bytes(os.urandom(4), "little") >> 1
        jid = f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:8]}"
        # On the queue, which every worker serving it can read; dropped once the job is over.
        scratch = self._spec.queue / "inputs" / jid
        scratch.mkdir(parents=True, exist_ok=True)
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
            checks = self.check(sent["ctrl"], sent["mask"], sent_masks, T)  # TODO: to be removed after testing

            job = {
                "id": jid,
                "protocol": PROTOCOL,
                "created": time.time(),
                "client": f"{socket.gethostname()}:{os.getpid()}",
                "ctrl": str(sent["ctrl"].resolve()),
                "mask": str(sent["mask"].resolve()),
                "first_frame": str(stills["first_frame"].resolve()) if "first_frame" in stills else None,
                "last_frame": str(stills["last_frame"].resolve()) if "last_frame" in stills else None,
                "ref_images": refs,
                "num_frames": T, "height": work_h, "width": work_w, "fps": int(fps),
                "prompt": prompt.strip(),
                "negative_prompt": negative_prompt.strip(),
                "seed": int(seed),
                "num_inference_steps": self.num_inference_steps,
                "guidance_scale": self.guidance_scale,
                "shift": self.shift,
                "sampler": self.sampler,
                "teacache_threshold": self.teacache_threshold,
            }
            self.last_request_id = jid
            logger.info(
                "[vace] local %s: %d frames %dx%d @ %dfps, %d steps, cfg %.1f, shift %.1f, %s, seed %d, job %s",
                MODEL, T, work_w, work_h, fps, self.num_inference_steps, self.guidance_scale, self.shift,
                self.sampler, seed, jid,
            )
            out, meta = _handle(self._spec).run(job, with_logs=with_logs, timeout=self.job_timeout)
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        self.last_meta = meta

        if out.shape != (T, work_h, work_w, 3):
            raise RuntimeError(
                f"VACE returned {out.shape[0]} frames of {out.shape[2]}x{out.shape[1]} for a {T}-frame "
                f"{work_w}x{work_h} job; the bald video would no longer align with the source"
            )
        if (work_w, work_h) != (W, H):
            out = centre_scale(out, 1.0 / scale, H, W, replicate=True)
        logger.info(
            "[vace] got %d frames of %dx%d in %.1f min (%.1f s/step), peak %s GB per GPU",
            T, work_w, work_h, meta.get("seconds", 0.0) / 60.0, meta.get("sec_per_step") or 0.0,
            "/".join(f"{g:.0f}" for g in meta.get("peak_gb", [])),
        )
        return VaceResult(
            frames=out,
            request_id=jid,
            seed=int(seed),
            video_url=None,
            inputs={k: str(v) for k, v in paths.items()},
            checks=checks,
            frames_type="local",
            conformed=False,
            work_size=(work_w, work_h),
            work_scale=scale,
            returned_size=(work_w, work_h),
            fps=float(fps),                     # the frames are the clip's own timeline, 1:1
        )


class VaceLocalTransfer(TransferMixin, VaceLocalInpainter):
    """The transfer video on local GPUs: VaceApiTransfer's lead-in and prompts over VaceLocalInpainter."""


def _read_still(path: Path, H: int, W: int) -> np.ndarray:
    from PIL import Image
    img = Image.open(path).convert("RGB")
    if img.size != (W, H):
        logger.warning(
            "[vace] %s is %dx%d, not %dx%d -- resized to pin it", path.name, img.size[0], img.size[1], W, H,
        )
        img = img.resize((W, H), Image.LANCZOS)
    return np.asarray(img)


# ============================================================
# client <-> worker: a directory queue
# ============================================================
# <queue>/pending/<id>.json        written by the client
# <queue>/running/<id>.json        claimed by a worker (rename, so two workers never share a job)
# <queue>/running/<id>.progress.json
# <queue>/done/<id>.npy, <id>.json the frames, then the meta that announces them (or {"error": ...})
# <queue>/done/<id>.rank<r>.error.txt   a rank's traceback, for failures that kill the worker
# <queue>/workers/<host>-<pid>.json     a worker's heartbeat
# <queue>/logs/                    stdout of the workers this module started
# <queue>/STOP                     asks every worker on the queue to exit after its clip
@dataclass(frozen=True)
class _WorkerSpec:
    queue: Path
    weights: Path
    videox_root: Path
    gpus: Optional[str]
    num_gpus: int
    offload_vace_hints: bool


def _live_workers(queue: Path) -> List[Dict]:
    out = []
    for p in sorted((queue / "workers").glob("*.json")):
        info = read_json(p)
        if info and time.time() - float(info.get("updated", 0.0)) < HEARTBEAT_STALE:
            out.append(info)
    return out


def _least_used_gpus(n: int) -> Optional[str]:
    """The n GPUs with the least memory in use (nvidia-smi numbering); None if it cannot tell."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=30, check=True,
        ).stdout
        rows = sorted((float(used), int(idx)) for idx, used in (l.split(",") for l in out.strip().splitlines()))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if len(rows) < n:
        return None
    busy = [f"GPU {i} ({used / 1024:.0f} GB)" for used, i in rows[:n] if used > 2048]
    if busy:
        logger.warning("[vace] no %d idle GPUs; using %s, already in use", n, ", ".join(busy))
    return ",".join(str(i) for _, i in sorted(rows[:n], key=lambda r: r[1]))


class _WorkerHandle:
    """The client's side of one queue: attach to a live worker there, or start one and own it."""

    def __init__(self, spec: _WorkerSpec):
        self.spec = spec
        self.proc: Optional[subprocess.Popen] = None
        self.log_path: Optional[Path] = None
        atexit.register(self.close)

    def ensure(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            return
        if self.proc is not None:
            self._forget_own_heartbeats()
        live = _live_workers(self.spec.queue)
        if live:
            if self.proc is None:
                stale = [w for w in live if w.get("protocol") != PROTOCOL]
                if stale:
                    w = stale[0]
                    raise RuntimeError(
                        f"the worker on {self.spec.queue} ({w.get('host')} pid {w.get('pid')}) runs an older "
                        f"vace.py, which would generate without the pinned first/last frames; stop it "
                        f"(python synth/vace.py stop) and start it again from this one"
                    )
                w = live[0]
                logger.info(
                    "[vace] using the worker already on %s (%s pid %s, GPUs %s, %s)",
                    self.spec.queue, w.get("host"), w.get("pid"), w.get("gpus"), w.get("status"),
                )
            self.proc = None
            return
        self._start()

    def _start(self) -> None:
        s = self.spec
        env = os.environ.copy()
        gpus = s.gpus or env.get("VACE_GPUS")
        if not gpus and not env.get("CUDA_VISIBLE_DEVICES"):
            gpus = _least_used_gpus(s.num_gpus)
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = gpus
            env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")   # the numbering nvidia-smi shows
        visible = env.get("CUDA_VISIBLE_DEVICES")
        if visible and len([g for g in visible.split(",") if g.strip()]) < s.num_gpus:
            raise ValueError(f"CUDA_VISIBLE_DEVICES={visible} has fewer than the {s.num_gpus} GPUs asked for")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        env["PYTHONUNBUFFERED"] = "1"

        (s.queue / "logs").mkdir(parents=True, exist_ok=True)
        self.log_path = s.queue / "logs" / f"worker-{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.log"
        cmd = [
            sys.executable, "-m", "torch.distributed.run", "--standalone",
            f"--nproc_per_node={s.num_gpus}",
            str(Path(__file__).resolve()), "serve",
            "--queue", str(s.queue), "--weights", str(s.weights), "--videox-root", str(s.videox_root),
            "--parent-pid", str(os.getpid()),
        ]
        if s.offload_vace_hints:
            cmd.append("--offload-vace-hints")
        with open(self.log_path, "ab") as log:
            self.proc = subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(PROJECT_ROOT),
                # its own process group, so close() can take torchrun and every rank down together
                start_new_session=(os.name == "posix"),
            )
        logger.info(
            "[vace] started a %d-GPU worker (GPUs %s, pid %d); it loads ~80 GB of weights first. Log: %s",
            s.num_gpus, visible or "0..%d" % (s.num_gpus - 1), self.proc.pid, self.log_path,
        )

    def close(self) -> None:
        proc, self.proc = self.proc, None
        if proc is None:
            return
        if proc.poll() is None:
            logger.info("[vace] stopping the worker (pid %d)", proc.pid)
            try:
                if os.name == "posix":
                    os.killpg(proc.pid, signal.SIGTERM)
                else:
                    proc.terminate()
                proc.wait(timeout=60)
            except Exception:                   # never fail an exiting demo over its worker
                try:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                except Exception:
                    pass
        self._forget_own_heartbeats()

    def _forget_own_heartbeats(self) -> None:
        # A killed worker skips its cleanup, and its last heartbeat would pass for a live worker for a while.
        for p in (self.spec.queue / "workers").glob("*.json"):
            if (read_json(p) or {}).get("parent_pid") == os.getpid():
                p.unlink(missing_ok=True)

    def run(self, job: Dict, with_logs: bool, timeout: float) -> Tuple[np.ndarray, Dict]:
        self.ensure()
        q, jid = self.spec.queue, job["id"]
        for sub in ("pending", "running", "done"):
            (q / sub).mkdir(parents=True, exist_ok=True)
        done = q / "done" / f"{jid}.json"
        npy = q / "done" / f"{jid}.npy"
        write_json_atomic(job, q / "pending" / f"{jid}.json")
        try:
            meta = self._wait(jid, done, with_logs, timeout)
            if meta.get("error"):
                raise RuntimeError(f"the VACE worker failed on {jid}:\n{meta['error']}")
            return np.load(npy), meta
        finally:
            # Also how a client cancels: a worker drops results whose running/ file is gone.
            for p in (q / "pending" / f"{jid}.json", q / "running" / f"{jid}.json",
                      q / "running" / f"{jid}.progress.json", done, npy,
                      *(q / "done").glob(f"{jid}.rank*.error.txt")):
                p.unlink(missing_ok=True)

    def _wait(self, jid: str, done: Path, with_logs: bool, timeout: float) -> Dict:
        t0 = time.time()
        last_log = t0
        while True:
            if done.exists():
                meta = read_json(done)
                if meta is not None:
                    return meta
            if self.proc is not None and self.proc.poll() is not None:
                if done.exists():
                    continue
                raise RuntimeError(
                    f"the VACE worker exited with code {self.proc.returncode} while on {jid}"
                    f"{self._errors(jid)}\n--- last lines of {self.log_path} ---\n{self._tail()}"
                )
            if self.proc is None and not _live_workers(self.spec.queue):
                raise RuntimeError(
                    f"the VACE worker on {self.spec.queue} stopped responding while on {jid}{self._errors(jid)}"
                )
            if time.time() - t0 > timeout:
                raise TimeoutError(f"no result for {jid} after {timeout / 3600:.1f} h")
            if with_logs and time.time() - last_log >= 60.0:
                last_log = time.time()
                logger.info("[vace] %s", self._describe(jid, time.time() - t0))
            time.sleep(2.0)

    def _describe(self, jid: str, waited: float) -> str:
        q = self.spec.queue
        prog = read_json(q / "running" / f"{jid}.progress.json")
        if prog:
            left = (prog["total"] - prog["step"]) * (prog.get("sec_per_step") or 0.0)
            return (f"step {prog['step']}/{prog['total']}, {prog.get('sec_per_step') or 0:.1f} s/step, "
                    f"~{left / 60:.0f} min of denoising left")
        if (q / "running" / f"{jid}.json").exists():
            return f"encoding the inputs ({waited / 60:.0f} min)"
        states = [w.get("status") for w in _live_workers(q)]
        if "loading" in states:
            return f"worker loading weights ({waited / 60:.0f} min)"
        return f"queued behind another clip ({waited / 60:.0f} min)"

    def _errors(self, jid: str) -> str:
        paths = sorted((self.spec.queue / "done").glob(f"{jid}.rank*.error.txt"))
        return "".join(f"\n{p.read_text(errors='ignore')}" for p in paths)

    def _tail(self, lines: int = 40) -> str:
        """The ranks' last output. When a rank dies, torchrun appends its own traceback and
        summary, which would fill the tail; the rank's traceback is what precedes that report."""
        if self.log_path is None or not self.log_path.exists():
            return "(no log)"
        text = self.log_path.read_text(errors="ignore").splitlines()
        cut = next((i for i, line in enumerate(text) if "failed (exitcode" in line), len(text))
        return "\n".join(text[:cut][-lines:])


_HANDLES: Dict[Path, _WorkerHandle] = {}


def _handle(spec: _WorkerSpec) -> _WorkerHandle:
    h = _HANDLES.get(spec.queue)
    if h is not None and h.spec != spec:
        h.close()
        h = None
    if h is None:
        h = _HANDLES[spec.queue] = _WorkerHandle(spec)
    return h


# ============================================================
# worker: `torchrun --nproc_per_node=N synth/vace.py serve`
# ============================================================
def _rank() -> int:
    return int(os.environ.get("RANK", "0"))


def _check_worker_env(weights: Path, videox_root: Path, world: int) -> None:
    """Fail on the usual setup gaps, with the fix in the message, before minutes of loading."""
    if not (videox_root / "videox_fun").is_dir():
        raise RuntimeError(
            f"VideoX-Fun not found at {videox_root}: git clone https://github.com/aigc-apps/VideoX-Fun.git "
            f"there (revision {VIDEOX_FUN_REVISION[:8]}), or set $VIDEOX_FUN_ROOT"
        )
    missing = [sub for sub in ("high_noise_model", "low_noise_model") if not any((weights / sub).glob("*.safetensors"))]
    missing += [f for f in ("Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/tokenizer_config.json")
                if not (weights / f).is_file()]
    if missing:
        raise RuntimeError(f"{weights} lacks {missing}: download {MODEL} there, or set $VACE_WEIGHTS")
    if world > 1:
        # Imported, not just looked up: VideoX-Fun swallows a failed xfuser import (a flash-attn
        # built against another torch, say) and later says only "xfuser is not installed".
        for module, pip in (("flash_attn", "flash-attn --no-build-isolation"), ("yunchang", "yunchang==0.6.2"),
                            ("xfuser.core.distributed", "xfuser==0.4.2"),
                            ("xfuser.core.long_ctx_attention", "xfuser==0.4.2")):
            try:
                importlib.import_module(module)
            except Exception as exc:
                raise RuntimeError(
                    f"multi-GPU inference needs {module} (pip install {pip}); importing it failed: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
    def git(*args: str) -> Tuple[str, str]:
        try:
            out = subprocess.run(["git", "-C", str(videox_root), *args], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.SubprocessError) as exc:
            return "", str(exc)
        return (out.stdout.strip(), "") if out.returncode == 0 else ("", out.stderr.strip() or f"exit {out.returncode}")

    fix = f"git -C {videox_root} checkout -f {VIDEOX_FUN_REVISION}"
    rev, err = git("rev-parse", "HEAD")
    if not rev:
        logger.warning("cannot tell which VideoX-Fun revision %s holds (git: %s); this file expects %s",
                       videox_root, err, VIDEOX_FUN_REVISION[:8])
    elif rev != VIDEOX_FUN_REVISION:
        logger.warning("VideoX-Fun is at %s, not %s, which this file was written against: %s",
                       rev[:8], VIDEOX_FUN_REVISION[:8], fix)
    # A half-switched checkout imports one revision's files against another's.
    changed, _ = git("status", "--porcelain", "--untracked-files=no")
    if changed:
        files = changed.splitlines()
        logger.warning("VideoX-Fun has %d modified or deleted file(s) (%s%s); %s discards them",
                       len(files), ", ".join(f.strip() for f in files[:5]), ", ..." if len(files) > 5 else "", fix)


class _Engine:
    """Wan2_2VaceFunPipeline, loaded once per worker.

    Mirrors VideoX-Fun's examples/wan2.2_vace_fun/predict_v2v_mask.py with ulysses_degree = the GPU
    count, fsdp_dit / fsdp_text_encoder on and GPU_memory_mode "model_full_load" -- and nothing that
    changes the numbers: no qfloat8, no cfg skipping, no torch.compile, TeaCache only on request.
    """

    def __init__(self, weights: Path, videox_root: Path, world: int, offload_vace_hints: bool):
        _check_worker_env(weights, videox_root, world)
        # Read once, when wan_transformer3d_vace is first imported, and any non-empty value is "on".
        if offload_vace_hints:
            os.environ["VIDEOX_OFFLOAD_VACE_LATENTS"] = "1"
        else:
            os.environ.pop("VIDEOX_OFFLOAD_VACE_LATENTS", None)
        if str(videox_root) not in sys.path:
            sys.path.insert(0, str(videox_root))

        from functools import partial

        import torch
        from omegaconf import OmegaConf
        from videox_fun.dist import set_multi_gpus_devices, shard_model
        from videox_fun.models import (AutoencoderKLWan, AutoTokenizer,
                                       VaceWanTransformer3DModel, WanT5EncoderModel)
        from videox_fun.pipeline import Wan2_2VaceFunPipeline
        from videox_fun.utils import apply_gpu_memory_mode

        self.torch = torch
        self.dtype = torch.bfloat16
        self.device = set_multi_gpus_devices(world, 1)          # ulysses_degree = world, ring_degree = 1
        self.config = OmegaConf.load(videox_root / VIDEOX_CONFIG)
        tkw = self.config["transformer_additional_kwargs"]
        self.boundary = float(tkw.get("boundary", 0.875))       # t >= boundary * 1000: high-noise expert
        shard = partial(shard_model, device_id=self.device, param_dtype=self.dtype) if world > 1 else None

        def expert(subpath_key: str):
            t0 = time.time()
            model = VaceWanTransformer3DModel.from_pretrained(
                os.path.join(weights, tkw[subpath_key]),
                transformer_additional_kwargs=OmegaConf.to_container(tkw),
                low_cpu_mem_usage=True,
                torch_dtype=self.dtype,
            )
            if shard is not None:
                # Sharded before the next expert is read, so a rank holds one expert in host RAM at a
                # time rather than both (the example script loads both, then shards).
                model.enable_multi_gpus_inference()
                model = shard(model)
            logger.info("loaded %s in %.0fs", tkw[subpath_key], time.time() - t0)
            return model

        transformer = expert("transformer_low_noise_model_subpath")
        transformer_2 = expert("transformer_high_noise_model_subpath")
        vae = AutoencoderKLWan.from_pretrained(
            os.path.join(weights, self.config["vae_kwargs"]["vae_subpath"]),
            additional_kwargs=OmegaConf.to_container(self.config["vae_kwargs"]),
        ).to(self.dtype)
        tekw = self.config["text_encoder_kwargs"]
        tokenizer = AutoTokenizer.from_pretrained(os.path.join(weights, tekw["tokenizer_subpath"]))
        text_encoder = WanT5EncoderModel.from_pretrained(
            os.path.join(weights, tekw["text_encoder_subpath"]),
            additional_kwargs=OmegaConf.to_container(tekw),
            low_cpu_mem_usage=True,
            torch_dtype=self.dtype,
        ).eval()
        if shard is not None:
            text_encoder = shard(text_encoder)

        self.pipeline = Wan2_2VaceFunPipeline(
            transformer=transformer, transformer_2=transformer_2, vae=vae,
            tokenizer=tokenizer, text_encoder=text_encoder, scheduler=self._scheduler("unipc", 5.0),
        )
        # 2+ GPUs: all resident, the experts already sharded. 1 GPU: 80 GB cannot hold both experts,
        # so each is moved onto the card only while it denoises.
        apply_gpu_memory_mode(
            self.pipeline, "model_full_load" if world > 1 else "model_cpu_offload", self.device, self.dtype,
        )
        self.pipeline.set_progress_bar_config(disable=_rank() != 0)

    def _scheduler(self, sampler: str, shift: float):
        from diffusers import FlowMatchEulerDiscreteScheduler
        from omegaconf import OmegaConf
        from videox_fun.utils import (FlowDPMSolverMultistepScheduler,
                                      FlowUniPCMultistepScheduler, filter_kwargs)

        cls = {
            "unipc": FlowUniPCMultistepScheduler,
            "dpm++": FlowDPMSolverMultistepScheduler,
            "euler": FlowMatchEulerDiscreteScheduler,
        }[sampler]
        kwargs = OmegaConf.to_container(self.config["scheduler_kwargs"])
        # UniPC / DPM++ receive the shift from the pipeline on every call, so their own stays 1 as in
        # VideoX-Fun's scripts; Euler has no such argument and carries it in its config instead.
        kwargs["shift"] = float(shift) if sampler == "euler" else 1.0
        return cls(**filter_kwargs(cls, kwargs))

    def _teacache(self, threshold: Optional[float], steps: int) -> None:
        low, high = self.pipeline.transformer, self.pipeline.transformer_2
        if threshold:
            from videox_fun.models.cache_utils import get_teacache_coefficients
            low.enable_teacache(
                get_teacache_coefficients(MODEL), steps, float(threshold), num_skip_start_steps=5, offload=False,
            )
            high.share_teacache(transformer=low)
        else:
            low.disable_teacache()
            high.disable_teacache()

    def run(self, job: Dict, on_step: Optional[Callable[[int, int], None]] = None) -> np.ndarray:
        torch = self.torch
        T, H, W = int(job["num_frames"]), int(job["height"]), int(job["width"])
        ctrl = read_rgb_video(job["ctrl"], T)
        mask = read_rgb_video(job["mask"], T)[..., 0] > 127
        if ctrl.shape[1:3] != (H, W) or mask.shape[1:3] != (H, W):
            raise ValueError(f"inputs are {ctrl.shape[2]}x{ctrl.shape[1]}, the job says {W}x{H}")
        ctrl, mask = VaceLocalInpainter.pin_keyframes(ctrl, mask, job.get("first_frame"), job.get("last_frame"))
        # What predict_v2v_mask.py hands the pipeline: [1,3,T,H,W] in [0,1] and [1,1,T,H,W] with
        # 1 = regenerate. The pipeline zeroes the masked pixels itself (0 in [-1,1] is grey 127.5).
        video = torch.from_numpy(ctrl).permute(3, 0, 1, 2).unsqueeze(0).float().div_(255.0)
        mask_video = torch.from_numpy(mask).unsqueeze(0).unsqueeze(0).float()
        refs = None
        if job.get("ref_images"):
            from videox_fun.utils import get_image_latent
            refs = torch.cat(
                [get_image_latent(p, sample_size=[H, W], padding=True) for p in job["ref_images"]], dim=2,
            )

        steps = int(job["num_inference_steps"])
        self.pipeline.scheduler = self._scheduler(job["sampler"], float(job["shift"]))
        self._teacache(job.get("teacache_threshold"), steps)

        def step_end(_pipe, i, _t, _kwargs):
            if on_step is not None:
                on_step(i + 1, steps)
            return {}

        # Same seed on every rank: each draws the full noise tensor and keeps its own slice of it.
        generator = torch.Generator(device=self.device).manual_seed(int(job["seed"]))
        with torch.no_grad():
            out = self.pipeline(
                job["prompt"],
                negative_prompt=job["negative_prompt"],
                num_frames=T, height=H, width=W,
                video=video, mask_video=mask_video, control_video=None, subject_ref_images=refs,
                generator=generator,
                guidance_scale=float(job["guidance_scale"]),
                num_inference_steps=steps,
                boundary=self.boundary,
                shift=float(job["shift"]),
                vace_context_scale=1.0,
                callback_on_step_end=step_end,
            ).videos                            # [1,3,T,H,W] float in [0,1], on the CPU
        # The clip's activations go back to the driver between clips: the client's own GPU work
        # (stage_transfer's Sapiens2) may share a card with this rank.
        torch.cuda.empty_cache()
        return (out[0].permute(1, 2, 3, 0).float().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)


class _DryEngine:
    """`serve --dry-run`: no model; the control video, stills pinned, comes back as the result, in seconds."""

    def run(self, job: Dict, on_step: Optional[Callable[[int, int], None]] = None) -> np.ndarray:
        T = int(job["num_frames"])
        frames = read_rgb_video(job["ctrl"], T)
        mask = read_rgb_video(job["mask"], T)[..., 0] > 127
        frames, _ = VaceLocalInpainter.pin_keyframes(frames, mask, job.get("first_frame"), job.get("last_frame"))
        steps = int(job["num_inference_steps"])
        for i in range(steps):
            if on_step is not None:
                on_step(i + 1, steps)
        return frames


class _Heartbeat:
    """Rank 0's file under <queue>/workers/: clients only use a worker while it keeps it fresh."""

    def __init__(self, queue: Path, info: Dict):
        self.path = queue / "workers" / f"{socket.gethostname()}-{os.getpid()}.json"
        self.info = {**info, "host": socket.gethostname(), "pid": os.getpid(), "started": time.time()}
        self.state = {"status": "loading", "job": None}
        self._lock = threading.Lock()
        self._halt = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self) -> None:
        self._write()
        self._thread.start()

    def set(self, status: str, job: Optional[str] = None) -> None:
        self.state = {"status": status, "job": job}
        self._write()

    def stop(self) -> None:
        self._halt.set()
        with self._lock:
            self.path.unlink(missing_ok=True)

    def _write(self) -> None:
        with self._lock:
            if not self._halt.is_set():
                write_json_atomic({**self.info, **self.state, "updated": time.time()}, self.path)

    def _loop(self) -> None:
        while not self._halt.wait(HEARTBEAT_EVERY):
            self._write()


def _pid_alive(pid: int) -> bool:
    if os.name != "posix":
        return True                             # os.kill(pid, 0) would terminate it on Windows
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _next_command(queue: Path, parent_pid: int):
    """Rank 0: "stop", the next claimed job, or None when idle."""
    if (queue / "STOP").exists():
        return "stop"
    if parent_pid and not _pid_alive(parent_pid):
        logger.info("the process that started this worker (pid %d) is gone", parent_pid)
        return "stop"
    for path in sorted((queue / "pending").glob("*.json")):     # job ids start with their timestamp
        claimed = queue / "running" / path.name
        try:
            os.rename(path, claimed)
        except FileNotFoundError:               # another worker took it first
            continue
        job = read_json(claimed)
        if job is not None:
            return job
    return None


def _broadcast(obj, group):
    if group is None:
        return obj
    import torch.distributed as dist
    box = [obj]
    dist.broadcast_object_list(box, src=0, group=group)
    return box[0]


def _gather(obj, group) -> List:
    if group is None:
        return [obj]
    import torch.distributed as dist
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj, group=group)
    return out


def _peak_gb(reset: bool = False) -> float:
    try:
        import torch
        if not torch.cuda.is_available():
            return 0.0
        # Each rank computes on cuda:<LOCAL_RANK> but never makes it the current device, so the
        # no-argument form would read cuda:0's counters on every rank.
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        if reset:
            torch.cuda.reset_peak_memory_stats(device)
        return torch.cuda.max_memory_reserved(device) / 2 ** 30
    except Exception:
        return 0.0


def _serve_job(engine, job: Dict, queue: Path, rank: int, group, beat: Optional[_Heartbeat]) -> None:
    jid = job["id"]
    running = queue / "running" / f"{jid}.json"
    progress = queue / "running" / f"{jid}.progress.json"
    done = queue / "done" / f"{jid}.json"
    if beat is not None:
        beat.set("busy", jid)
    _peak_gb(reset=True)
    t0 = time.time()
    stamps: List[float] = []

    def on_step(step: int, total: int) -> None:
        stamps.append(time.time())
        if rank == 0:
            # From the second step on: the first one also carries the text and VAE encoding.
            per = (stamps[-1] - stamps[0]) / (len(stamps) - 1) if len(stamps) > 1 else None
            write_json_atomic({"step": step, "total": total, "sec_per_step": per}, progress)

    logger.info(
        "[%s] %d frames %dx%d, %d steps, cfg %.1f, shift %.1f, %s, seed %d, from %s",
        jid, job["num_frames"], job["width"], job["height"], job["num_inference_steps"],
        job["guidance_scale"], job["shift"], job["sampler"], job["seed"], job.get("client"),
    )
    try:
        frames = engine.run(job, on_step)
    except BaseException:
        # Every rank says why: when one rank dies the others are stuck in a collective, and torchrun
        # then takes the whole worker down.
        text = traceback.format_exc()
        (queue / "done" / f"{jid}.rank{rank}.error.txt").write_text(f"rank {rank}:\n{text}")
        if rank == 0:
            write_json_atomic({"id": jid, "error": text}, done)
        raise
    peaks = _gather(_peak_gb(), group)

    if rank == 0:
        seconds = time.time() - t0
        per = (stamps[-1] - stamps[0]) / (len(stamps) - 1) if len(stamps) > 1 else None
        if not running.exists():
            logger.warning("[%s] the client gave up on it; result dropped", jid)
        else:
            npy = queue / "done" / f"{jid}.npy"
            tmp = npy.with_name(npy.name + ".tmp")
            with open(tmp, "wb") as f:
                np.save(f, frames)
            os.replace(tmp, npy)
            write_json_atomic({
                "id": jid, "shape": list(frames.shape), "seed": job["seed"],
                "seconds": seconds, "sec_per_step": per, "peak_gb": peaks,
                "worker": f"{socket.gethostname()}:{os.getpid()}",
            }, done)
        for p in (running, progress):
            p.unlink(missing_ok=True)
        logger.info(
            "[%s] done in %.1f min (%s s/step), peak %s GB per GPU", jid, seconds / 60.0,
            f"{per:.1f}" if per else "?", "/".join(f"{g:.0f}" for g in peaks),
        )
    if beat is not None:
        beat.set("ready")


def serve(args: argparse.Namespace) -> None:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = _rank()
    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format=f"%(asctime)s [vace r{rank}] %(levelname)s %(message)s",
    )
    queue = Path(args.queue).resolve()
    for sub in ("pending", "running", "done", "workers"):
        (queue / sub).mkdir(parents=True, exist_ok=True)
    if world == 1 and not args.dry_run:
        logger.warning("one GPU: the experts take turns on it via CPU offload; "
                       "launch under torchrun --nproc_per_node=2 to split them over two")

    if os.name == "posix":                              # torchrun's shutdown signal: run the cleanup below
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    beat = None
    if rank == 0:
        (queue / "STOP").unlink(missing_ok=True)       # left over from an earlier `stop`
        beat = _Heartbeat(queue, {
            "protocol": PROTOCOL,
            "world_size": world, "gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "weights": str(args.weights), "dry_run": bool(args.dry_run), "parent_pid": args.parent_pid,
        })
        beat.start()
    try:
        t0 = time.time()
        if args.dry_run:
            engine = _DryEngine()
            if world > 1:
                import torch.distributed as dist
                dist.init_process_group("gloo")
        else:
            engine = _Engine(Path(args.weights).resolve(), Path(args.videox_root).resolve(), world,
                             args.offload_vace_hints)
        group = None
        if world > 1:
            import torch.distributed as dist
            # Jobs are handed over on gloo (CPU): an idle worker waits in this broadcast between clips,
            # which must not count against NCCL's collective timeout.
            group = dist.new_group(backend="gloo", timeout=timedelta(hours=12))
        logger.info("ready after %.0fs on %d GPU(s); queue %s", time.time() - t0, world, queue)
        if beat is not None:
            beat.set("ready")

        while True:
            cmd = _broadcast(_next_command(queue, args.parent_pid) if rank == 0 else None, group)
            if cmd is None:
                time.sleep(args.poll)
                continue
            if cmd == "stop":
                logger.info("stopping")
                break
            _serve_job(engine, cmd, queue, rank, group, beat)
    finally:
        if beat is not None:
            beat.stop()


def _status(queue: Path) -> None:
    workers = _live_workers(queue)
    if not workers:
        print(f"no live worker on {queue}")
    for w in workers:
        print(f"{w.get('host')} pid {w.get('pid')}: {w.get('status')}"
              f"{' ' + w['job'] if w.get('job') else ''}, {w.get('world_size')} GPU(s) [{w.get('gpus')}]"
              f"{' (dry run)' if w.get('dry_run') else ''}, up {(time.time() - w.get('started', 0)) / 60:.0f} min")
    for sub in ("pending", "running"):
        jobs = [p.stem for p in (queue / sub).glob("*.json") if not p.name.endswith(".progress.json")]
        print(f"{sub}: {len(jobs)}{' -- ' + ', '.join(sorted(jobs)) if jobs else ''}")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Local Wan2.2-VACE-Fun-A14B worker for synth/demo.py.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="run the worker; under torchrun, one process per GPU")
    s.add_argument("--queue", default=str(default_queue()))
    s.add_argument("--weights", default=str(default_weights()))
    s.add_argument("--videox-root", default=str(default_videox_root()))
    s.add_argument("--offload-vace-hints", action="store_true",
                   help="keep VACE's hint tensors in host RAM between blocks (for OOM; same numbers)")
    s.add_argument("--parent-pid", type=int, default=0,
                   help="exit once this process is gone (set by the client that starts the worker)")
    s.add_argument("--poll", type=float, default=1.0, help="seconds between queue checks when idle")
    s.add_argument("--dry-run", action="store_true", help="no model: return the control video")
    for name, text in (("status", "show the workers and jobs on a queue"),
                       ("stop", "ask the workers on a queue to exit after their current clip")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--queue", default=str(default_queue()))
    args = ap.parse_args(argv)

    if args.cmd == "serve":
        serve(args)
    elif args.cmd == "status":
        _status(Path(args.queue).resolve())
    else:
        queue = Path(args.queue).resolve()
        queue.mkdir(parents=True, exist_ok=True)
        (queue / "STOP").touch()
        print(f"asked the worker(s) on {queue} to stop after the current clip")


if __name__ == "__main__":
    main()
