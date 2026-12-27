<div align="center">

# RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting

### ✨ ICLR 2027 ✨

[Injae Kim](https://k-nowing.github.io/)<sup>1</sup> &nbsp;
[Minseok Joo](https://zoomkinseok.github.io/)<sup>2</sup> &nbsp;
[Jihwan Park](https://jihwanp.github.io/)<sup>1</sup> &nbsp;
[Sehyung Kim](mailto:shkim129@korea.ac.kr)<sup>2</sup> &nbsp;
[Minseong Bae](https://kylebae1017.github.io/)<sup>1</sup> &nbsp;
[Hyunwoo J. Kim](https://scholar.google.com/citations?user=LfBoJt8AAAAJ)<sup>1*</sup>

<sup>1</sup>KAIST &nbsp;&nbsp; <sup>2</sup>Korea University &nbsp;&nbsp; <sup>*</sup>Corresponding author

<a href="https://mlvlab.github.io/RLSplat/"><img src="https://img.shields.io/badge/ICLR-2027-3f8600?style=for-the-badge" alt="ICLR 2027"></a>
<a href="https://mlvlab.github.io/RLSplat/"><img src="https://img.shields.io/badge/Project-Page-2b6cb0?style=for-the-badge&logo=github" alt="Project Page"></a>
<a href="https://arxiv.org/abs/2610.27712"><img src="https://img.shields.io/badge/arXiv-2610.27712-b31b1b?style=for-the-badge&logo=arxiv" alt="arXiv 2610.27712"></a>
<a href="https://huggingface.co/Knowing/RLSplat"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-ffb000?style=for-the-badge" alt="Weights on Hugging Face"></a>

<a href="https://mlvlab.github.io/RLSplat/"><img src="assets/teaser.webp" width="90%" alt="RLSplat teaser video: cost follows the Gaussian budget, and a policy decides where the budget goes"></a>

<sub>Click the video for interactive comparisons on the project page.</sub>

</div>

RLSplat reconstructs a 3D Gaussian scene from a few uncalibrated images, with **exactly the number of Gaussians you ask for**. Representation size, inference latency, and peak memory all decrease linearly with the budget: at low budgets, it runs up to **4.1× faster** with **9.6× less peak memory** than prior budget-controllable methods.

<p align="center">
  <img src="assets/method.png" width="100%" alt="Overview of RLSplat: a geometry backbone, the Gaussian allocation policy, and resource-linear Gaussian decoding">
</p>

- **Gaussian allocation policy.** A policy trained with reinforcement learning (GSPO) distributes the budget over local scene regions, instead of predicting dense Gaussians and pruning them.
- **Resource-linear Gaussian decoding.** Each Gaussian attends only to nearby Gaussians, found by a hierarchical neighbor search.

## 📰 News

- RLSplat is accepted to **ICLR 2027**! 🎉
- Training code and updated weights are available. The weights need this version of the code, see [Pre-trained Checkpoint](#-pre-trained-checkpoint).

## 📋 Contents

[Installation](#-installation) · [Checkpoint](#-pre-trained-checkpoint) · [Try your own images](#%EF%B8%8F-try-your-own-images) · [Data](#%EF%B8%8F-data) · [Training](#%EF%B8%8F-training) · [Evaluation](#-evaluation) · [Citation](#-citation)

## 🔧 Installation

The code is intended for Python 3.11 with CUDA and a compatible PyTorch installation. Install the PyTorch build that matches your CUDA toolkit, then install the remaining dependencies:

```bash
conda create -y -n rlsplat python=3.11
conda activate rlsplat

# Install the PyTorch and torchvision builds matching your CUDA version first.
pip install torch torchvision
pip install -r requirements.txt

# --no-deps keeps DVLT from replacing your PyTorch.
pip install --no-deps \
  git+https://github.com/nv-tlabs/dvlt.git@134b21f2af02d98039e79ab5dd48f36dc8123c97

# Build PyTorch3D against the PyTorch/CUDA environment above.
pip install --no-build-isolation \
  git+https://github.com/facebookresearch/pytorch3d.git
```

The first run downloads DVLT and LPIPS weights and may compile gsplat CUDA kernels. Set `TORCH_EXTENSIONS_DIR` to a writable directory if needed.

## 📦 Pre-trained Checkpoint

The released checkpoint is hosted on [Hugging Face](https://huggingface.co/Knowing/RLSplat).

| Checkpoint | Dataset | Training context views | Subfolder |
| --- | --- | ---: | --- |
| RLSplat | RE10K | Dynamic 2–24 (max 24) | `re10k-24view` |

Download the checkpoint:

```bash
huggingface-cli download Knowing/RLSplat \
  --repo-type model \
  --include "re10k-24view/*" \
  --local-dir checkpoints/rlsplat
```

The checkpoint requires this version of the code: earlier versions passed images to the DVLT backbone in the wrong value range.

The evaluation commands can also load it directly from the Hub with `hf://Knowing/RLSplat/re10k-24view/model.safetensors`.

## 🎞️ Try Your Own Images

Pass 2–4 images of the same scene to render a video along the predicted camera path between the first and last input views:

```bash
python scripts/render_images.py view1.jpg view2.jpg view3.jpg \
  --budget-per-image 2048 \
  --frames 36 \
  --fps 12 \
  --output novel_view.mp4
```

`--budget-per-image` controls the number of Gaussians allocated per input image (default: 4,096). For example, 3 images with a budget of 2,048 use a total budget of 6,144 Gaussians. Use overlapping images with a clear viewpoint change. The script center-crops inputs to square; `--input-size`, `--render-size`, `--frames`, `--fps`, and `--render-batch-size` can also be adjusted.

## 🗂️ Data

We use RE10K and ACID in the preprocessed, chunked `.torch` format of [pixelSplat](https://github.com/dcharatan/pixelsplat). Training needs only RE10K; ACID is used for zero-shot evaluation.

```
datasets/
├── re10k/
│   ├── train/   # index.json and 000000.torch, 000001.torch, ...
│   └── test/
└── acid/
    └── test/
```

To keep the data elsewhere, override `dataset.re10k.roots=[/path/to/re10k]`.

## 🏋️ Training

Training has two stages. Both use a dynamic number of context views (2–24, with 24 context views per GPU and step) and all visible GPUs. The paper uses 4 GPUs with gradient accumulation 2, which is what the recipes set.

**Stage 1: base training with random allocation** (40k steps). The backbone starts from the public DVLT weights, which are downloaded automatically.

```bash
python -m src.main +training=rlsplat_base \
  hydra.run.dir=outputs/rlsplat_base
```

**Stage 2: policy training with GSPO** (5k steps), starting from the last stage 1 checkpoint.

```bash
python -m src.main +training=rlsplat_gspo \
  model.encoder.pretrained_weights=/path/to/stage1.ckpt \
  hydra.run.dir=outputs/rlsplat_gspo
```

Checkpoints are written to `<run dir>/checkpoints`. The recipes are documented in `config/training/`. Some useful overrides:

| Purpose | Override |
| --- | --- |
| Log to Weights & Biases | `wandb.mode=online` |
| Resume a run (optimizer, step, and data stream) | `checkpointing.load=/path/to/last.ckpt` |
| Keep the effective batch size on 2 or 8 GPUs | `trainer.accumulate_grad_batches=4` or `=1`; scale `trainer.val_check_interval`, which counts batches, by the same factor |
| Reduce memory | lower `dataset.re10k.max_context_views_per_gpu` and `model.encoder.max_gaussian_budget_per_step` together |

Run the unit tests with `pip install pytest && python -m pytest tests`.

## 📊 Evaluation

Set `DATA_ROOT` to the dataset root containing `test/index.json` and its data chunks. Fixed evaluation selections for 2, 8, 16, and 24 context views are provided in `assets/`.

For example, evaluate the checkpoint on ACID with 8 context views and the listed Gaussian budgets per context view:

```bash
DATA_ROOT=/path/to/acid
OUTPUT_ROOT=analysis_outputs
CHECKPOINT=hf://Knowing/RLSplat/re10k-24view/model.safetensors
INDEX=assets/evaluation_index_acid_ctx_8.json

python -m src.main '+evaluation=acid' \
  "checkpointing.load=$CHECKPOINT" \
  "dataset.re10k.roots=[$DATA_ROOT]" \
  "dataset.re10k.view_sampler.index_path=$INDEX" \
  dataset.re10k.view_sampler.num_context_views=8 \
  "test.output_path=$OUTPUT_ROOT/acid_ctx8" \
  'test.gaussian_budget_per_view_list=[1024,2048,4096,8192,16384]' \
  wandb.name=acid_ctx8
```

For RE10K, use `'+evaluation=re10k'`, the RE10K dataset root, and `assets/evaluation_index_re10k_ctx_8.json`. The two-view indices are named `assets/evaluation_index_<dataset>.json`; other included indices use `assets/evaluation_index_<dataset>_ctx_<views>.json`. To evaluate your own training run, set `CHECKPOINT` to its Lightning `.ckpt` file. Set `test.align_pose=false` to disable pose alignment. Per-scene metrics and budget AUC are written under `test.output_path`. To summarize all runs under a folder, run:

```bash
python scripts/eval/aggregate.py analysis_outputs
```

## 📝 Citation

If you find our work useful, please cite:

```bibtex
@inproceedings{kim2027rlsplat,
  title     = {RLSplat: Resource-Linear Budget Control for Feed-forward 3D Gaussian Splatting},
  author    = {Kim, Injae and Joo, Minseok and Park, Jihwan and Kim, Sehyung and Bae, Minseong and Kim, Hyunwoo J.},
  booktitle = {ICLR},
  year      = {2027}
}
```

## 🙏 Acknowledgements

This project builds on [DVLT](https://github.com/nv-tlabs/dvlt), [pixelSplat](https://github.com/dcharatan/pixelsplat), and [NoPoSplat](https://github.com/cvg/NoPoSplat). We thank the authors and contributors of [gsplat](https://github.com/nerfstudio-project/gsplat) and [PyTorch3D](https://github.com/facebookresearch/pytorch3d) for their open-source work.

## 📄 License

The code is released under the [MIT License](LICENSE); parts adapted from other projects are listed in [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md). The checkpoint is fine-tuned from the [DVLT](https://huggingface.co/nvidia/dvlt) weights, which NVIDIA releases for non-commercial research and evaluation only; the same limitation applies to our checkpoint.
