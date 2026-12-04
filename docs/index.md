---
hide:
  - navigation
  - toc
---

<div class="k3-hero" markdown>

# K3IM

<p class="k3-tagline">38 published architectures for signals, images, volumes and video.<br>Each one is a plain <code>keras.Model</code> that runs on JAX, PyTorch or TensorFlow.</p>

[Get started in 60 seconds](getting-started/quickstart.md){ .md-button .md-button--primary }
[Browse the models](models/index.md){ .md-button }

</div>

```bash
pip install -U k3im
```

Getting from *"this paper looks right for my data"* to *"it's training on my data"* usually means a weekend of porting code and fixing shapes. With K3IM it's one import, a few size arguments, and `.fit()`.

```python
from k3im.simple_vit import SimpleViT

model = SimpleViT(image_size=32, patch_size=8, num_classes=10,
                  dim=64, depth=2, heads=4, mlp_dim=128)
model.compile(optimizer="adam",
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True))
model.fit(x_train, y_train)
```

<div class="grid cards k3-grid-4" markdown>

-   :material-sine-wave:{ .lg .middle } **1D signals**

    ---

    Time series, sensor streams, audio features. 9 models.

    [:octicons-arrow-right-24: Catalog](models/index.md)

-   :material-image-outline:{ .lg .middle } **2D images**

    ---

    17 models, including ImageNet-pretrained MLP-Mixers.

    [:octicons-arrow-right-24: Catalog](models/index.md)

-   :material-cube-outline:{ .lg .middle } **3D volumes**

    ---

    CT, MRI and other voxel grids. 9 models.

    [:octicons-arrow-right-24: Catalog](models/index.md)

-   :material-filmstrip:{ .lg .middle } **Video**

    ---

    Factorized space-time models: ViViT, VideoEANet, VideoMixer.

    [:octicons-arrow-right-24: Catalog](models/index.md)

</div>

## Why K3IM

<div class="grid cards k3-grid" markdown>

-   :material-swap-horizontal:{ .lg .middle } **One code path, three backends**

    ---

    Set `KERAS_BACKEND` to `jax`, `torch` or `tensorflow`. The model code doesn't change.

-   :material-lock-open-variant-outline:{ .lg .middle } **No lock-in**

    ---

    Every model is a standard `keras.Model`, so `fit`, callbacks and weight saving work as usual. Each architecture is one short module you can copy.

-   :material-check-decagram-outline:{ .lg .middle } **Tested on every push**

    ---

    Every model is built, run and trained for a step on all three backends and Python 3.10–3.12 in CI. Every code example in these docs is executed too.

-   :material-book-open-page-variant-outline:{ .lg .middle } **Traceable to the papers**

    ---

    Each model page links its original publication. Many models are ports of [`vit-pytorch`](https://github.com/lucidrains/vit-pytorch) and the official [Keras examples](https://keras.io/examples/vision/).

</div>

## Where to next

- **New here?** [Installation](getting-started/installation.md) → [Quickstart](getting-started/quickstart.md) → [Choosing a model](getting-started/choosing-a-model.md)
- **Have a task in mind?** [Pretrained weights](guides/pretrained.md) · [Backbones & custom heads](guides/backbones.md) · [Augmentation](guides/augmentation.md) · [Building your own model](guides/custom-models.md)
- **Prefer notebooks?** Open the [1D](examples/spin_up_the_simplest_1d.ipynb), [2D](examples/spin_up_the_simplest.ipynb) or [3D/video](examples/spin_up_the_simplest_3d_video.ipynb) walkthroughs, which also run in Colab.

Found K3IM useful? [Star it on GitHub](https://github.com/anas-rz/k3im) so other Keras users can find it.
