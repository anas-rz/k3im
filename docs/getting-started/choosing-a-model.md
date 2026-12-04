# Choosing a model

You don't have to read 17 papers first. Start from your situation:

| Your situation | Start with | Why |
|---|---|---|
| You want a strong, simple baseline | [Simple ViT](../models/simple-vit.md) | Few knobs, well understood, trains reliably. Available in 1D, 2D and 3D |
| You have a small dataset and are training from scratch | [CCT](../models/cct.md) or [ConvMixer](../models/convmixer.md) | Convolutional tokenization brings in locality, which helps when data is scarce |
| You need ImageNet-pretrained features at 224×224 | [MLP-Mixer](../models/mlp-mixer.md), `mixer_b16_224(pretrained=True)` | Weights download automatically. See [Pretrained weights](../guides/pretrained.md) |
| Long sequences or many patches, where attention cost hurts | [EANet](../models/eanet.md), [FNet](../models/fnet.md), [gMLP](../models/gmlp.md), [MLP-Mixer](../models/mlp-mixer.md) | Linear-cost or attention-free mixing |
| High-resolution images with multi-scale structure | [Swin](../models/swin.md) or a [FocalNet](../models/focalnet.md) preset | Hierarchical, window-based or modulation-based context |
| Very deep transformers | [CaiT](../models/cait.md) or [DeepViT](../models/deep-vit.md) | Designed to stay stable as depth grows |
| Video | [ViViT](../models/vit.md), or [VideoMixer](../models/mlp-mixer.md) for a cheaper baseline | Factorized space-time processing |

## By data shape

=== "1D signals"

    **9 models.** Start with `SimpleViT1DModel`. Try `ConvMixer1DModel` or `CCT_1DModel` if the dataset is small, and `FNet1DModel` or `EANet1DModel` for long sequences.

=== "2D images"

    **17 models.** Start with `SimpleViT`, or with a pretrained `mixer_b16_224` if your images are natural photos. For small datasets, try `CCT` or `ConvMixer`.

=== "3D volumes"

    **9 models.** Start with `SimpleViT3DModel`. Try `ConvMixer3DModel` or `CCT3DModel` for small datasets.

=== "Video"

    **3 factorized space-time models:** `ViViT`, `VideoEANet` and `VideoMixerModel`. The 3D models also accept video if you treat frames as depth.

## Compare cheaply

Every model shares the same `compile`/`fit` workflow, so trying another one costs a single line. Train two or three candidates for a few epochs on a subset of your data and keep the best one:

```python
import numpy as np
import keras
from k3im.simple_vit import SimpleViT
from k3im.convmixer import ConvMixer

x = np.random.rand(64, 32, 32, 3).astype("float32")
y = np.random.randint(0, 10, size=(64,))

candidates = {
    "simple_vit": lambda: SimpleViT(image_size=32, patch_size=4, num_classes=10,
                                    dim=64, depth=2, heads=4, mlp_dim=128),
    "convmixer": lambda: ConvMixer(image_size=32, filters=64, depth=4, kernel_size=5,
                                   patch_size=2, num_classes=10, num_channels=3),
}
for name, build in candidates.items():
    model = build()
    model.compile("adam", keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=["accuracy"])
    hist = model.fit(x, y, epochs=1, validation_split=0.25, verbose=0)
    print(name, model.count_params(), hist.history["val_accuracy"][-1])
```

Browse everything in the [model catalog](../models/index.md).
