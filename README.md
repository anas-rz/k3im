# K3IM: 38 published architectures for signals, images, volumes and video, ready to `.fit()` on any Keras backend

<p align="center">
  <img src="https://raw.githubusercontent.com/anas-rz/k3im/main/assets/Banner.png" alt="K3IM banner" width="100%">
</p>

<p align="center">
  <a href="https://pypi.org/project/k3im/"><img src="https://img.shields.io/pypi/v/k3im?color=blue" alt="PyPI"></a>
  <a href="https://pypi.org/project/k3im/"><img src="https://img.shields.io/pypi/pyversions/k3im" alt="Python versions"></a>
  <a href="https://github.com/anas-rz/k3im/actions/workflows/tests.yml"><img src="https://github.com/anas-rz/k3im/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://anas-rz.github.io/k3im/"><img src="https://img.shields.io/badge/docs-online-brightgreen" alt="Docs"></a>
  <a href="https://pepy.tech/project/k3im"><img src="https://static.pepy.tech/badge/k3im" alt="Downloads"></a>
  <a href="https://github.com/anas-rz/k3im/stargazers"><img src="https://img.shields.io/github/stars/anas-rz/k3im?style=social" alt="GitHub stars"></a>
  <a href="https://github.com/anas-rz/k3im/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="MIT license"></a>
</p>

**Getting from "this paper looks right for my data" to "it's training on my data" usually means a weekend of porting PyTorch code, fixing shapes and fighting a framework you don't use. K3IM cuts that to one import.**

Every model is a plain `keras.Model`. You pick an architecture, set a few sizes, and call `.fit()`. The same code runs on **JAX, PyTorch or TensorFlow**, and the same architecture family comes in **1D, 2D, 3D and video** versions, so moving from time series to images to video only changes the import.

```bash
pip install -U k3im
```

---

## Contents

- [Train a model in 60 seconds](#train-a-model-in-60-seconds)
- [What you get](#what-you-get)
- [Why you can rely on it](#why-you-can-rely-on-it)
- [The model catalog](#the-model-catalog)
- [Which model should I start with?](#which-model-should-i-start-with)
- [One API, four data shapes](#one-api-four-data-shapes)
- [More than classification](#more-than-classification)
- [Try it in Colab (no install)](#try-it-in-colab-no-install)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [Credits](#credits)

---

## Train a model in 60 seconds

Copy, paste, run. This trains a Vision Transformer end to end on CPU. Swap the random arrays for your own data and you're done.

```python
import os
os.environ["KERAS_BACKEND"] = "jax"  # or "torch" or "tensorflow": set it BEFORE importing keras

import numpy as np
import keras
from k3im.simple_vit import SimpleViT

# Stand-in data: 64 RGB images (32x32) across 10 classes. Replace with your own.
x = np.random.rand(64, 32, 32, 3).astype("float32")
y = np.random.randint(0, 10, size=(64,))

model = SimpleViT(
    image_size=32, patch_size=8, num_classes=10,
    dim=64, depth=2, heads=4, mlp_dim=128, channels=3,
)
model.compile(
    optimizer="adam",
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),  # models return logits
    metrics=["accuracy"],
)
model.fit(x, y, epochs=1, batch_size=16)
```

That's the whole API. Every other model in the library is built and trained the same way.

> [!IMPORTANT]
> Set `KERAS_BACKEND` before the first `import keras`, whether directly or through `k3im`. Keras reads it once, at import time.

---

## What you get

| | |
|---|---|
| **38 ready-to-train architectures** | ViT, Swin, CaiT, CCT, ConvMixer, CrossViT, DeepViT, EANet, FNet, FocalNet, gMLP, MLP-Mixer, TokenLearner, ViViT and more |
| **4 data shapes** | 1D signals & time series, 2D images, 3D volumes, video |
| **3 backends** | JAX, PyTorch, TensorFlow. Switch with one environment variable |
| **Pretrained weights** | `mixer_b16_224` and `mixer_l16_224` (ImageNet, 224×224) download on first use |
| **Backbones** | 2D models return feature tokens instead of logits when you pass `num_classes=None` |
| **Augmentation in the graph** | 2D models (except MLP-Mixer) accept an `aug=` layer, so augmentation runs inside the model on whichever backend you use |
| **Reusable layers** | Tokenizers, class tokens, external attention, focal modulation and more, for building your own models |
| **3 Colab notebooks** | 1D, 2D and 3D/video walkthroughs that run in your browser |
| **MIT license** | Use it at work, ship it in products, fork it |

**No lock-in.** A K3IM model is a standard `keras.Model`: `summary()`, callbacks, `fit`/`evaluate`/`predict` and weight saving all work as usual. Each architecture is one short, readable module whose only internal dependency is a small shared `commons.py`. If you outgrow the library, copy the two files into your project.

---

## Why you can rely on it

- **Tested in CI on every push.** 88 tests across 3 backends and 3 Python versions (9 configurations). Every model gets a *smoke test* (builds, runs a forward pass, returns the right shape and finite values) and a *training test* (compiles, computes a loss, back-propagates and actually updates its weights). [See the workflow →](https://github.com/anas-rz/k3im/blob/main/.github/workflows/tests.yml)
- **Every code example in this README and in the docs is executed by the test suite.** If an example breaks, CI fails. ([`tests/test_doc_examples.py`](https://github.com/anas-rz/k3im/blob/main/tests/test_doc_examples.py))
- **Faithful to the papers.** Each architecture links to its original publication below. Many are ports of well-reviewed reference code: Phil Wang's [`vit-pytorch`](https://github.com/lucidrains/vit-pytorch) and the official [Keras code examples](https://keras.io/examples/vision/).
- **Built on Keras 3**, the multi-backend Keras from the Keras team, not a wrapper around one framework.

---

## The model catalog

Each row is one architecture. The columns give the class to import for each data shape.

| Architecture | Paper | 1D (signals) | 2D (images) | 3D (volumes) | Video |
|---|---|---|---|---|---|
| Vision Transformer | [Dosovitskiy et al., 2020](https://arxiv.org/abs/2010.11929) | `ViT1DModel` | `ViT` | `ViT3DModel` | `ViViT` ([Arnab et al.](https://arxiv.org/abs/2103.15691)) |
| Simple ViT | [Beyer et al., 2022](https://arxiv.org/abs/2205.01580) | `SimpleViT1DModel` | `SimpleViT` | `SimpleViT3DModel` | |
| CaiT | [Touvron et al., 2021](https://arxiv.org/abs/2103.17239) | `CAiT_1DModel` | `CaiTModel` | `CAiT3DModel` | |
| Compact Convolutional Transformer | [Hassani et al., 2021](https://arxiv.org/abs/2104.05704) | `CCT_1DModel` | `CCT` | `CCT3DModel` | |
| ConvMixer | [Trockman & Kolter, 2022](https://arxiv.org/abs/2201.09792) | `ConvMixer1DModel` | `ConvMixer` | `ConvMixer3DModel` | |
| External Attention (EANet) | [Guo et al., 2021](https://arxiv.org/abs/2105.02358) | `EANet1DModel` | `EANet` | `EANet3DModel` | `VideoEANet` |
| FNet | [Lee-Thorp et al., 2021](https://arxiv.org/abs/2105.03824) | `FNet1DModel` | `FNetModel` | `FNet3DModel` | |
| gMLP | [Liu et al., 2021](https://arxiv.org/abs/2105.08050) | `gMLP1DModel` | `gMLPModel` | `gMLP3DModel` | |
| MLP-Mixer | [Tolstikhin et al., 2021](https://arxiv.org/abs/2105.01601) | `Mixer1DModel` | `MlpMixer` ★ | `MLPMixer3DModel` | `VideoMixerModel` |
| CrossViT | [Chen et al., 2021](https://arxiv.org/abs/2103.14899) | | `CrossViT` | | |
| DeepViT | [Zhou et al., 2021](https://arxiv.org/abs/2103.11886) | | `DeepViT` | | |
| FocalNet | [Yang et al., 2022](https://arxiv.org/abs/2203.11926) | | `FocalNetModel` + 16 presets | | |
| Swin Transformer | [Liu et al., 2021](https://arxiv.org/abs/2103.14030) | | `SwinTModel` | | |
| TokenLearner | [Ryoo et al., 2021](https://arxiv.org/abs/2106.11297) | | `ViTokenLearner` | | |
| ViT + Register Tokens | [Darcet et al., 2023](https://arxiv.org/abs/2309.16588) | | `SimpleViT_RT` | | |
| ViT + Patch Dropout | [Liu et al., 2022](https://arxiv.org/abs/2208.07220) | | `SimpleViTPD` | | |
| Simple ViT + FFT | | | `SimpleViTFFT` | | |

★ pretrained ImageNet weights available. Totals: 9 in 1D, 17 in 2D, 9 in 3D, 3 for video.

Each architecture has its own docs page with tested examples for every data shape and the full API reference: **[browse the model catalog →](https://anas-rz.github.io/k3im/models/)**

---

## Which model should I start with?

You don't have to read 17 papers first. These are reasonable starting points:

| Your situation | Start with | Why |
|---|---|---|
| You want a strong, simple baseline | `SimpleViT` (or its 1D/3D version) | Few knobs, well-understood, trains reliably |
| You have a small dataset and are training from scratch | `CCT` or `ConvMixer` | Convolutional tokenization brings in locality, which helps when data is scarce |
| You need ImageNet-pretrained features at 224×224 | `mixer_b16_224(pretrained=True)` | Downloads weights and you can fine-tune right away |
| Long sequences or many patches, where attention cost hurts | `EANet`, `FNet`, `gMLP`, `MLP-Mixer` | Linear-cost or attention-free mixing |
| High-resolution images with multi-scale structure | `SwinTModel` or a `focalnet_*` preset | Hierarchical, window-based or modulation-based context |
| Video | `ViViT`, or `VideoMixerModel` for a cheaper baseline | Factorized space-time processing |

If you're unsure, train two candidates for a few epochs on your data and keep the better one. Every model uses the same `compile`/`fit` workflow, so trying another costs a single line.

---

## One API, four data shapes

Moving to a different kind of data means changing the import and the size arguments. Nothing else changes.

**1D: time series, sensor signals, audio features.** Input: `(batch, seq_len, channels)`.

```python
from k3im.simple_vit_1d import SimpleViT1DModel

model = SimpleViT1DModel(
    seq_len=500, patch_size=20, num_classes=4,
    dim=64, depth=4, heads=4, mlp_dim=128, channels=1,
)
```

**3D: CT/MRI volumes, point grids.** Input: `(batch, depth, height, width, channels)`.

```python
from k3im.simple_vit_3d import SimpleViT3DModel

model = SimpleViT3DModel(
    image_size=28, image_patch_size=7, frames=28, frame_patch_size=7,
    num_classes=10, dim=64, depth=2, heads=4, mlp_dim=128, channels=1,
)
```

**Video: factorized space-time.** Input: `(batch, frames, height, width, channels)`.

```python
from k3im.vivit import ViViT

model = ViViT(
    image_size=64, image_patch_size=16, frames=16, frame_patch_size=2,
    num_classes=10, dim=128, spatial_depth=2, temporal_depth=2,
    heads=4, mlp_dim=256, channels=3,
)
```

---

## More than classification

**Fine-tune pretrained weights** (downloaded and cached on first use):

```python
import keras
from k3im.mlp_mixer import mixer_b16_224

model = mixer_b16_224(pretrained=True)  # doc-test: network
logits = model(keras.random.uniform((1, 224, 224, 3)))
```

**Use a model as a backbone.** Pass `num_classes=None` to any 2D model except MLP-Mixer to get feature tokens instead of logits, then add your own head:

```python
import keras
from k3im.vit import ViT

backbone = ViT(
    image_size=64, patch_size=8, num_classes=None,
    dim=64, depth=2, heads=4, mlp_dim=128, channels=3,
)
features = keras.layers.GlobalAveragePooling1D()(backbone.output)
outputs = keras.layers.Dense(1, activation="sigmoid")(features)  # e.g. a binary head
model = keras.Model(backbone.input, outputs)
```

**Put augmentation inside the model.** 2D models (except MLP-Mixer) accept `aug=`:

```python
import keras
from k3im.simple_vit import SimpleViT

aug = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),
    keras.layers.RandomRotation(0.1),
])
model = SimpleViT(
    image_size=32, patch_size=8, num_classes=10,
    dim=64, depth=2, heads=4, mlp_dim=128, aug=aug,
)
```

**Build your own architecture** from K3IM's layers: tokenizers, class and register tokens, external attention, focal modulation, sequence pooling and more. [Browse the layers →](https://anas-rz.github.io/k3im/reference/layers/) · [Worked example →](https://anas-rz.github.io/k3im/guides/custom-models/)

---

## Try it in Colab (no install)

Each notebook builds and trains several models in your browser.

| Data | Notebook |
|---|---|
| 1D signals | <a target="_blank" href="https://colab.research.google.com/github/anas-rz/k3im/blob/main/spinups/spin_up_the_simplest_1d.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> |
| 2D images | <a target="_blank" href="https://colab.research.google.com/github/anas-rz/k3im/blob/main/spinups/spin_up_the_simplest.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> |
| 3D & video | <a target="_blank" href="https://colab.research.google.com/github/anas-rz/k3im/blob/main/spinups/spin_up_the_simplest_3d_video.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a> |

---

## Documentation

**[anas-rz.github.io/k3im](https://anas-rz.github.io/k3im/)** has:

- **[Getting started](https://anas-rz.github.io/k3im/getting-started/installation/)**: installation and backends, a quickstart, and how to choose a model
- **Guides**: [pretrained weights & fine-tuning](https://anas-rz.github.io/k3im/guides/pretrained/), [backbones & custom heads](https://anas-rz.github.io/k3im/guides/backbones/), [augmentation](https://anas-rz.github.io/k3im/guides/augmentation/), [building your own model](https://anas-rz.github.io/k3im/guides/custom-models/)
- **[Model catalog](https://anas-rz.github.io/k3im/models/)**: one page per architecture, with examples for each data shape and the full API
- **[Layers reference](https://anas-rz.github.io/k3im/reference/layers/)** and runnable notebooks

Optional extras install a backend for you:

```bash
pip install "k3im[jax]"         # or k3im[torch], k3im[tensorflow]
```

---

## Contributing

Is a paper missing, or is an architecture only available in 2D when you need it in 1D or 3D? Contributions are welcome.

```bash
git clone https://github.com/anas-rz/k3im.git && cd k3im
pip install -e ".[dev]"
KERAS_BACKEND=jax pytest              # repeat with torch / tensorflow
```

A new model needs a smoke test and a training test (see [`tests/conftest.py`](https://github.com/anas-rz/k3im/blob/main/tests/conftest.py) for the two helpers) and an entry in the docs.

If K3IM saved you a weekend, **[star the repo](https://github.com/anas-rz/k3im)**. Stars are how other Keras users find it.

---

## Credits

K3IM stands on the work of the paper authors above and of the people who wrote the reference implementations it ports, especially [Phil Wang (lucidrains)](https://github.com/lucidrains/vit-pytorch), Sayak Paul and the other authors of the [Keras code examples](https://keras.io/examples/vision/), and [timm](https://github.com/huggingface/pytorch-image-models), the source of the MLP-Mixer checkpoints.

Released under the [MIT License](https://github.com/anas-rz/k3im/blob/main/LICENSE).
