# Synthetic Data Pipeline for Video Editing Model Training

An early research preview of a synthetic-data pipeline for training lightweight video editing models.

The current prototype studies **portrait hairstyle editing** as a representative task. It builds paired
training examples through a sequence of image editing, temporally consistent video generation, mask
construction, and conservative compositing steps. The broader research goal is an open framework that
can adapt video generation models into lightweight video editing models.

> **Research status:** this repository is under active development. The full method, reproducibility
> instructions, and technical details will be released with the accompanying paper.

## Pipeline overview

At a high level, the pipeline:

1. prepares a source portrait clip and its frame-aligned masks;
2. constructs edited keyframes;
3. synthesizes an intermediate bald video;
4. transfers a target hairstyle through the video;
5. restores protected source regions and builds the final training pair.

Video generation currently uses
[`fal-ai/wan-22-vace-fun-a14b/inpainting`](https://fal.ai/models/fal-ai/wan-22-vace-fun-a14b/inpainting)
through the fal API. A local two-GPU VACE path is included for research comparison and small-scale
generation.

## Examples

Each preview is a four-panel audit view:

- top left: source video;
- top right: synthesized bald intermediate;
- bottom left: masked training input;
- bottom right: hairstyle-transferred target.

Click a preview to open the corresponding MP4.

<p align="center">
  <a href="examples/sample_01.mp4"><img src="examples/sample_01_preview.gif" width="32%" alt="Synthetic hairstyle-editing sample 1"></a>
  <a href="examples/sample_02.mp4"><img src="examples/sample_02_preview.gif" width="32%" alt="Synthetic hairstyle-editing sample 2"></a>
  <a href="examples/sample_03.mp4"><img src="examples/sample_03_preview.gif" width="32%" alt="Synthetic hairstyle-editing sample 3"></a>
  <a href="examples/sample_04.mp4"><img src="examples/sample_04_preview.gif" width="32%" alt="Synthetic hairstyle-editing sample 4"></a>
  <a href="examples/sample_05.mp4"><img src="examples/sample_05_preview.gif" width="32%" alt="Synthetic hairstyle-editing sample 5"></a>
  <a href="examples/sample_06.mp4"><img src="examples/sample_06_preview.gif" width="32%" alt="Synthetic hairstyle-editing sample 6"></a>
  <a href="examples/sample_07.mp4"><img src="examples/sample_07_preview.gif" width="32%" alt="Synthetic hairstyle-editing sample 7"></a>
  <a href="examples/sample_08.mp4"><img src="examples/sample_08_preview.gif" width="32%" alt="Synthetic hairstyle-editing sample 8"></a>
  <a href="examples/sample_09.mp4"><img src="examples/sample_09_preview.gif" width="32%" alt="Synthetic hairstyle-editing sample 9"></a>
  <a href="examples/sample_10.mp4"><img src="examples/sample_10_preview.gif" width="32%" alt="Synthetic hairstyle-editing sample 10"></a>
  <a href="examples/sample_11.mp4"><img src="examples/sample_11_preview.gif" width="32%" alt="Synthetic hairstyle-editing sample 11"></a>
  <a href="examples/sample_12.mp4"><img src="examples/sample_12_preview.gif" width="32%" alt="Synthetic hairstyle-editing sample 12"></a>
</p>

## Repository layout

```text
.
├── examples/       # compact visual examples and MP4 audit views
└── synth/          # current research pipeline implementation
```

The code is shared as a development snapshot, not yet as a turnkey package. Model weights, source
datasets, generated datasets, and API credentials are not included. Credentials are read from
environment variables and must never be committed.

## Open-source release plan

The synthetic-data pipeline is available here during active research. The lightweight video editing
framework, complete training and evaluation code, configuration files, and detailed documentation
will be released with the paper.

## Acknowledgments

The current video synthesis pipeline is powered in part by the fal API and the
`fal-ai/wan-22-vace-fun-a14b/inpainting` endpoint. We are grateful for the infrastructure that makes
large-scale generative-media research accessible. The paper and its project repository will include
the corresponding acknowledgment.

## License

Apache License 2.0. See [LICENSE](LICENSE).
