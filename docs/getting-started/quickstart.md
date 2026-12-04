# Quickstart

This page trains a model end to end, then shows how the same workflow carries over to every other model and data shape.

## Train a model in 60 seconds

Copy, paste and run. This runs on CPU. Replace the random arrays with your own data.

```python
import os
os.environ["KERAS_BACKEND"] = "jax"  # or "torch" / "tensorflow"

import numpy as np
import keras
from k3im.simple_vit import SimpleViT

# Stand-in data: 64 RGB images (32x32), 10 classes
x = np.random.rand(64, 32, 32, 3).astype("float32")
y = np.random.randint(0, 10, size=(64,))

model = SimpleViT(
    image_size=32, patch_size=8, num_classes=10,
    dim=64, depth=2, heads=4, mlp_dim=128, channels=3,
)
model.compile(
    optimizer="adam",
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"],
)
model.fit(x, y, epochs=1, batch_size=16)
```

## What just happened

1. **`SimpleViT(...)` returned a `keras.Model`.** Every K3IM model is a function like this. You pass the input size and the architecture sizes, and you get back an ordinary functional Keras model.
2. **The model outputs logits.** There's no softmax at the end, so use `from_logits=True` in your loss. Apply `keras.ops.softmax` yourself when you need probabilities.
3. **Everything after that is plain Keras.** `fit`, `evaluate`, `predict`, callbacks, `model.summary()` and `model.save_weights()` all work as usual.

## Predict and save

```python
import keras
from k3im.simple_vit import SimpleViT

model = SimpleViT(image_size=32, patch_size=8, num_classes=10,
                  dim=64, depth=2, heads=4, mlp_dim=128)

logits = model.predict(keras.random.uniform((4, 32, 32, 3)), verbose=0)
probs = keras.ops.softmax(logits)

model.save_weights("simple_vit.weights.h5")
model.load_weights("simple_vit.weights.h5")
```

## Same workflow, different data

To switch data shape, change the import and the size arguments. Inputs are channels-last.

=== "1D signals"

    Input `(batch, seq_len, channels)`, for example 500 time steps of a 1-channel sensor.

    ```python
    from k3im.simple_vit_1d import SimpleViT1DModel

    model = SimpleViT1DModel(
        seq_len=500, patch_size=20, num_classes=4,
        dim=64, depth=4, heads=4, mlp_dim=128, channels=1,
    )
    ```

=== "2D images"

    Input `(batch, height, width, channels)`.

    ```python
    from k3im.simple_vit import SimpleViT

    model = SimpleViT(
        image_size=224, patch_size=16, num_classes=1000,
        dim=384, depth=6, heads=6, mlp_dim=1536, channels=3,
    )
    ```

=== "3D volumes"

    Input `(batch, depth, height, width, channels)`, for example a 28×28×28 single-channel scan.

    ```python
    from k3im.simple_vit_3d import SimpleViT3DModel

    model = SimpleViT3DModel(
        image_size=28, image_patch_size=7, frames=28, frame_patch_size=7,
        num_classes=10, dim=64, depth=2, heads=4, mlp_dim=128, channels=1,
    )
    ```

=== "Video"

    Input `(batch, frames, height, width, channels)`.

    ```python
    from k3im.vivit import ViViT

    model = ViViT(
        image_size=64, image_patch_size=16, frames=16, frame_patch_size=2,
        num_classes=10, dim=128, spatial_depth=2, temporal_depth=2,
        heads=4, mlp_dim=256, channels=3,
    )
    ```

!!! note "Sizes must divide evenly"
    Patch-based models need `image_size` divisible by `patch_size`, `seq_len` divisible by `patch_size`, and so on. If they don't divide, the model fails at construction with a clear assertion.

Next: [Choosing a model →](choosing-a-model.md)
