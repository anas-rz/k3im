# Pretrained weights

Two MLP-Mixer presets come with ImageNet-pretrained weights for 224×224 RGB input:

| Builder | Size | Pretrained |
|---|---|---|
| `mixer_b16_224` | Base, 16×16 patches | :material-check: |
| `mixer_l16_224` | Large, 16×16 patches | :material-check: |
| `mixer_s16_224`, `mixer_s32_224`, `mixer_b32_224` | Small/Base presets | architecture only |

The weights are downloaded on first use and cached by Keras (in `~/.keras/` by default). They come from [timm](https://github.com/huggingface/pytorch-image-models) checkpoints converted to Keras.

## Load and run

```python
import keras
from k3im.mlp_mixer import mixer_b16_224

model = mixer_b16_224(pretrained=True)  # doc-test: network
logits = model(keras.random.uniform((1, 224, 224, 3)))  # (1, 1000)
```

## Fine-tune on your own classes

Build the same preset with your number of classes, then copy over every pretrained layer except the 1000-class head:

```python
import keras
from k3im.mlp_mixer import mixer_b16_224

pretrained = mixer_b16_224(pretrained=True)  # doc-test: network
model = mixer_b16_224(num_classes=5)

for src, dst in zip(pretrained.layers[:-1], model.layers[:-1]):
    dst.set_weights(src.get_weights())

# Optional: train only the new head first
for layer in model.layers[:-1]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
```

After the head has converged, set `trainable = True` on all layers and continue at a lower learning rate (for example `1e-5`).

!!! info "Want weights for another model?"
    Only these two presets have pretrained weights so far. Contributions are welcome. See [Contributing](../contributing.md).
