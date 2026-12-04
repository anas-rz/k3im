# Backbones & custom heads

By default every model ends in a `Dense(num_classes)` layer that outputs logits. To use a model as a feature extractor for regression, multi-label, metric learning or anything else, drop that head.

## `num_classes=None`

Every **2D** model except MLP-Mixer accepts `num_classes=None` and returns its features before the classification head:

```python
import keras
from k3im.vit import ViT

backbone = ViT(
    image_size=64, patch_size=8, num_classes=None,
    dim=64, depth=2, heads=4, mlp_dim=128, channels=3,
)
print(backbone.output.shape)  # (None, 65, 64): 64 patch tokens + 1 class token
```

What the backbone outputs depends on the architecture: transformer models return a token sequence, and convolutional models return a feature map. Check `backbone.output.shape` and pool accordingly.

## Add your own head

The backbone is a functional model, so you can attach a head to `backbone.output`:

=== "Multi-label"

    ```python
    import keras
    from k3im.vit import ViT

    backbone = ViT(image_size=64, patch_size=8, num_classes=None,
                   dim=64, depth=2, heads=4, mlp_dim=128)
    x = keras.layers.GlobalAveragePooling1D()(backbone.output)
    outputs = keras.layers.Dense(20, activation="sigmoid")(x)
    model = keras.Model(backbone.input, outputs)
    model.compile("adam", "binary_crossentropy")
    ```

=== "Regression"

    ```python
    import keras
    from k3im.simple_vit import SimpleViT

    backbone = SimpleViT(image_size=64, patch_size=8, num_classes=None,
                         dim=64, depth=2, heads=4, mlp_dim=128)
    x = backbone.output
    if len(x.shape) == 3:  # token sequence: pool it
        x = keras.layers.GlobalAveragePooling1D()(x)
    outputs = keras.layers.Dense(1)(x)
    model = keras.Model(backbone.input, outputs)
    model.compile("adam", "mse")
    ```

=== "Embeddings"

    ```python
    import keras
    from k3im.convmixer import ConvMixer

    backbone = ConvMixer(image_size=64, filters=64, depth=4, kernel_size=5,
                         patch_size=4, num_classes=None, num_channels=3)
    x = backbone.output
    if len(x.shape) == 4:  # feature map: pool it
        x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(128)(x)
    embeddings = keras.layers.UnitNormalization()(x)
    model = keras.Model(backbone.input, embeddings)
    ```

## 1D, 3D and video models

These models don't take `num_classes=None` yet. To get features, build the model normally and cut it at the layer before the head:

```python
import keras
from k3im.simple_vit_1d import SimpleViT1DModel

model = SimpleViT1DModel(seq_len=500, patch_size=20, num_classes=4,
                         dim=64, depth=2, heads=4, mlp_dim=128, channels=1)
features = keras.Model(model.input, model.layers[-2].output)
print(features.output.shape)  # (None, 64)
```
