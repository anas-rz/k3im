# K3IM: Keras 3 Image Models

![K3IM banner](assets/Banner.png)

**38 published architectures for signals, images, volumes and video. Each is a plain `keras.Model` that runs on JAX, PyTorch or TensorFlow.**

Getting from *"this paper looks right for my data"* to *"it's training on my data"* usually means a weekend of porting code and fixing shapes. With K3IM it's one import, a few size arguments, and `.fit()`.

```bash
pip install -U k3im
```

---

## Train a model in 60 seconds

```python
import os
os.environ["KERAS_BACKEND"] = "jax"  # or "torch" / "tensorflow", set BEFORE importing keras

import numpy as np
import keras
from k3im.simple_vit import SimpleViT

x = np.random.rand(64, 32, 32, 3).astype("float32")  # replace with your images
y = np.random.randint(0, 10, size=(64,))              # replace with your labels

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

Every model in the library works the same way.

!!! warning "Set the backend first"
    `KERAS_BACKEND` must be set before the first `import keras`, whether directly or through `k3im`. Keras reads it once, at import time.

---

## What you get

| | |
|---|---|
| **38 ready-to-train architectures** | ViT, Swin, CaiT, CCT, ConvMixer, CrossViT, DeepViT, EANet, FNet, FocalNet, gMLP, MLP-Mixer, TokenLearner, ViViT and more |
| **4 data shapes** | [1D signals](1d_models.md) · [2D images](2d_models.md) · [3D volumes](3d_models.md) · [video](space_time_models.md) |
| **3 backends** | JAX, PyTorch, TensorFlow. Switch with one environment variable |
| **Pretrained weights** | `mixer_b16_224` and `mixer_l16_224` (ImageNet, 224×224) |
| **Backbones** | 2D models return features instead of logits with `num_classes=None` (all except MLP-Mixer) |
| **Augmentation in the graph** | 2D models (except MLP-Mixer) accept an `aug=` layer |
| **Reusable layers** | [Tokenizers, class tokens, external attention, focal modulation…](layers.md) |
| **Runnable notebooks** | [1D](examples/spin_up_the_simplest_1d.ipynb) · [2D](examples/spin_up_the_simplest.ipynb) · [3D/video](examples/spin_up_the_simplest_3d_video.ipynb) |
| **MIT license** | Use it at work, ship it, fork it |

**No lock-in.** A K3IM model is a standard `keras.Model`, so `summary()`, callbacks, `fit`/`evaluate`/`predict` and weight saving work as usual. Each architecture is one short, readable module.

---

## Why you can rely on it

- **Tested on every push** across JAX, PyTorch and TensorFlow on Python 3.10–3.12. Each model must build, return the correct output shape with finite values, and then complete a training step that actually updates its weights.
- **The README examples are executed by the test suite**, so they stay correct.
- **Traceable to the papers.** Every page links each model to its original publication. Many models are ports of well-reviewed reference code from [`vit-pytorch`](https://github.com/lucidrains/vit-pytorch) and the official [Keras code examples](https://keras.io/examples/vision/).

---

## Which model should I start with?

| Your situation | Start with |
|---|---|
| A strong, simple baseline | `SimpleViT` / `SimpleViT1DModel` / `SimpleViT3DModel` |
| A small dataset, trained from scratch | `CCT` or `ConvMixer` (convolutional tokenization helps when data is scarce) |
| ImageNet-pretrained features | `mixer_b16_224(pretrained=True)` |
| Long sequences or many patches | `EANet`, `FNet`, `gMLP`, `MLP-Mixer` (linear-cost or attention-free) |
| High-resolution, multi-scale images | `SwinTModel` or a `focalnet_*` preset |
| Video | `ViViT`, or `VideoMixerModel` for a cheaper baseline |

Not sure? Train two candidates for a few epochs and keep the better one. Since they share the same API, switching costs one line.

---

## Where to next

- **[1D Models](1d_models.md)**: time series, sensor signals, audio features `(batch, seq_len, channels)`
- **[2D Models](2d_models.md)**: images `(batch, height, width, channels)`
- **[3D Models](3d_models.md)**: volumes `(batch, depth, height, width, channels)`
- **[Space-Time Models](space_time_models.md)**: video `(batch, frames, height, width, channels)`
- **[Layers & Blocks](layers.md)**: building blocks for your own architectures

Found K3IM useful? **[Star it on GitHub](https://github.com/anas-rz/k3im)** so other Keras users can find it. Missing a paper? [Open an issue or PR](https://github.com/anas-rz/k3im/issues).
