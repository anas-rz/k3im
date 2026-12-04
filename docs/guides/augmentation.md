# Augmentation

2D models (except MLP-Mixer) take an `aug=` argument: any Keras layer or `Sequential` to apply to the input inside the model.

Because the augmentation is part of the model graph:

- it runs on whichever backend you use, so you don't need a backend-specific data pipeline;
- it's active during `fit()` and automatically turned off for `predict()` and `evaluate()`, because Keras' random preprocessing layers only act when `training=True`;
- the model stays self-contained when you share it.

```python
import keras
from k3im.simple_vit import SimpleViT

aug = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),
    keras.layers.RandomRotation(0.1),
    keras.layers.RandomZoom(0.1),
])

model = SimpleViT(
    image_size=32, patch_size=8, num_classes=10,
    dim=64, depth=2, heads=4, mlp_dim=128, aug=aug,
)
```

## Resizing and rescaling

`aug=` runs before patching, so it's also a convenient place for preprocessing that should happen every time, in training and inference alike:

```python
import keras
from k3im.vit import ViT

preprocess = keras.Sequential([
    keras.layers.Rescaling(1.0 / 255),
    keras.layers.RandomFlip("horizontal"),
])
model = ViT(image_size=64, patch_size=8, num_classes=10,
            dim=64, depth=2, heads=4, mlp_dim=128, aug=preprocess)
```

!!! note
    The model's input shape is still `image_size`. A `Resizing` layer inside `aug` won't let you feed images of another size. Resize in your data pipeline instead.

## Other data shapes

1D, 3D and video models don't take `aug=`. Wrap them instead:

```python
import keras
from k3im.simple_vit_1d import SimpleViT1DModel

base = SimpleViT1DModel(seq_len=500, patch_size=20, num_classes=4,
                        dim=64, depth=2, heads=4, mlp_dim=128, channels=1)
inputs = keras.Input((500, 1))
x = keras.layers.GaussianNoise(0.05)(inputs)  # only active in training
model = keras.Model(inputs, base(x))
```
